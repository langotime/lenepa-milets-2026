"""First-class, Hydra-free 12-lead PTB-XL ECG loader, causal decimation & 3-state labels.

Designed for reproducible SSL benchmarking (`LeJEPA` and causal `LeNEPA`) with
zero `hydra`, `omegaconf`, `wandb`, or external `wfdb` dependencies:
  - Pure-NumPy WFDB format-16 reader returning physical millivolts in canonical 12-lead order
    (validating units, scientific gains, and rejecting `-32768` invalid-sample sentinels).
  - Strictly causal anti-aliasing decimation (`sosfilt`, zero future-sample lookahead).
  - Strict 1-record-per-patient manifests across patient-disjoint folds (`1-8` train,
    `9` val, `10` locked test) checked BEFORE deduplication with SHA-256 provenance digests.
  - 3-state `scp_codes` parsing preserving `v == 0` ungraded positives (critical for rhythm
    codes where >97% of annotations carry likelihood 0), outputting binary multi-hot `y` plus
    explicit `ambiguous_mask` (`0 < v < threshold`) and train-fold-only class selection.
  - Train-fold-only per-lead scaling (zero hard clipping) plus FFT and voltage-only controls.
"""
from __future__ import annotations

import ast
import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from scipy import signal

PTBXL_LEADS: tuple[str, ...] = (
  'I', 'II', 'III', 'AVR', 'AVL', 'AVF',
  'V1', 'V2', 'V3', 'V4', 'V5', 'V6',
)

PTBXLTask = Literal['superdiagnostic', 'diagnostic', 'subdiagnostic', 'form', 'rhythm', 'all']
VALID_TASKS: tuple[PTBXLTask, ...] = (
  'superdiagnostic', 'diagnostic', 'subdiagnostic', 'form', 'rhythm', 'all',
)

_GAIN_SPEC_RE = re.compile(
  r'^([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)(?:\(([+-]?\d+)\))?(?:/(\S+))?$'
)
_UNIT_TO_MV: dict[str, float] = {
  'mv': 1.0,
  'v': 1000.0,
  'uv': 1e-3,
  'µv': 1e-3,
  'μv': 1e-3,
}
_WFDB_INVALID_INT16 = -32768


@dataclass(frozen=True)
class PTBXLManifest:
  """Deterministic patient-disjoint PTB-XL cohort manifest."""

  df: pd.DataFrame
  train_mask: np.ndarray
  val_mask: np.ndarray
  test_mask: np.ndarray
  deduplicate_patients: bool
  human_validated_only: bool
  split_sha256: dict[str, str]


@dataclass(frozen=True)
class PTBXLLabelSet:
  """Binary multi-hot PTB-XL label matrix bound to a shared manifest order.

  Built via the 3-state `scp_codes` rule (`absent -> 0`, `v == 0 -> ungraded positive 1`,
  `v > 0 -> 1 iff v >= likelihood_threshold`). Codes with `0 < v < likelihood_threshold`
  are flagged in `ambiguous_mask` so downstream evaluations can separate hedged negatives
  from absent codes (or set `likelihood_threshold=0.0` for conventional any-key-present).
  """

  task: PTBXLTask
  class_names: tuple[str, ...]
  y: np.ndarray  # [N, K] uint8 binary multi-hot
  ambiguous_mask: np.ndarray  # [N, K] bool where 0 < v < likelihood_threshold
  has_any_label: np.ndarray  # [N] bool
  train_pos_counts: dict[str, int]
  val_pos_counts: dict[str, int]
  test_pos_counts: dict[str, int]
  likelihood_threshold: float
  label_sha256: str


def _sha256_json(obj: object) -> str:
  raw = json.dumps(obj, sort_keys=True, separators=(',', ':')).encode('utf-8')
  return hashlib.sha256(raw).hexdigest()


def _resolve_hea_path(record_base: str | Path) -> Path:
  """Resolve `.hea` path safely even when the record basename contains dots."""
  p = Path(record_base)
  if p.suffix.lower() in ('.hea', '.dat'):
    return p.with_suffix('.hea')
  return Path(f'{p}.hea')


def read_wfdb_record_16(record_base: str | Path) -> tuple[np.ndarray, list[str], int]:
  """Read a standard WFDB format-16 12-lead ECG (`.hea` + `.dat`) in pure NumPy.

  Validates strict format `16` (rejecting unsupported byte offsets, skew, or multi-sample
  packing), parses scientific-notation gains and physical units (`/mV`, `/V`, `/uV` -> mV),
  and rejects `-32768` WFDB invalid-sample sentinels.
  Returns `(signals_mv, lead_names, fs_hz)` where `signals_mv` has shape `(T, C)` float32 mV.
  """
  hea_path = _resolve_hea_path(record_base)
  lines = [
    ln.strip()
    for ln in hea_path.read_text(encoding='utf-8').splitlines()
    if ln.strip() and not ln.strip().startswith('#')
  ]
  if not lines:
    raise ValueError(f'Empty WFDB header: {hea_path}')
  header_parts = lines[0].split()
  if len(header_parts) < 4:
    raise ValueError(f'Malformed WFDB header line in {hea_path}: {lines[0]!r}')
  n_sig = int(header_parts[1])
  fs_hz = round(float(header_parts[2].split('/')[0]))
  n_samples = int(header_parts[3])
  if len(lines) < 1 + n_sig:
    raise ValueError(f'Expected {n_sig} signal lines in {hea_path}, found {len(lines) - 1}')

  dat_name: str | None = None
  gains = np.ones(n_sig, dtype=np.float64)
  unit_scales = np.ones(n_sig, dtype=np.float64)
  baselines = np.zeros(n_sig, dtype=np.float64)
  lead_names: list[str] = []

  for ch in range(n_sig):
    parts = lines[1 + ch].split()
    if len(parts) < 3:
      raise ValueError(f'Malformed WFDB signal row {ch} in {hea_path}: {lines[1 + ch]!r}')
    if dat_name is None:
      dat_name = parts[0]
    elif parts[0] != dat_name:
      raise ValueError(f'Multi-file WFDB records are not supported ({hea_path})')
    if parts[1] != '16':
      raise ValueError(
        f'Unsupported WFDB format spec {parts[1]!r} in {hea_path}; '
        'expected plain format "16" without byte offset/skew/packing modifiers'
      )
    match = _GAIN_SPEC_RE.match(parts[2])
    if not match:
      raise ValueError(f'Could not parse WFDB gain spec {parts[2]!r} in {hea_path}')
    gain_val = float(match.group(1))
    gains[ch] = gain_val if gain_val != 0.0 else 200.0
    if match.group(2) is not None:
      baselines[ch] = float(match.group(2))
    elif len(parts) > 4:
      baselines[ch] = float(parts[4])
    unit_str = match.group(3)
    if unit_str is not None:
      unit_key = unit_str.lower()
      if unit_key not in _UNIT_TO_MV:
        raise ValueError(f'Unsupported WFDB physical unit {unit_str!r} in {hea_path}')
      unit_scales[ch] = _UNIT_TO_MV[unit_key]
    if len(parts) < 9:
      raise ValueError(f'Missing WFDB lead description (field 9) in {hea_path}: {lines[1 + ch]!r}')
    lead_names.append(' '.join(parts[8:]).upper())

  if dat_name is None:
    raise ValueError(f'No signal rows found in {hea_path}')
  dat_path = hea_path.parent / dat_name
  raw = np.fromfile(dat_path, dtype='<i2')
  expected = n_samples * n_sig
  if raw.size != expected:
    raise ValueError(
      f'WFDB .dat length mismatch in {dat_path}: got {raw.size} int16 values, expected {expected}')
  if np.any(raw == _WFDB_INVALID_INT16):
    raise ValueError(f'WFDB invalid-sample sentinel (-32768) encountered in {dat_path}')
  arr = raw.reshape(n_samples, n_sig).astype(np.float64)
  signals_mv = (((arr - baselines[None, :]) / gains[None, :]) * unit_scales[None, :]).astype(
    np.float32
  )
  if not np.isfinite(signals_mv).all():
    raise ValueError(f'Non-finite waveform samples encountered in {dat_path}')
  return signals_mv, lead_names, fs_hz


def reorder_leads(
    signals_tc: np.ndarray,
    lead_names: list[str] | tuple[str, ...],
    target_leads: tuple[str, ...] = PTBXL_LEADS,
) -> np.ndarray:
  """Reorder `(T, C)` waveform into canonical `(C, T)` lead order."""
  if signals_tc.ndim != 2:
    raise ValueError(f'Expected 2D (T, C) waveform, got shape {tuple(signals_tc.shape)}')
  index_map = {name.upper(): idx for idx, name in enumerate(lead_names)}
  missing = [lead for lead in target_leads if lead.upper() not in index_map]
  if missing:
    raise ValueError(f'Missing required leads {missing} in {lead_names}')
  order = [index_map[lead.upper()] for lead in target_leads]
  return np.ascontiguousarray(signals_tc[:, order].T, dtype=np.float32)


def decimate_ecg_causal(
    signals_cl: np.ndarray,
    *,
    src_fs: int = 500,
    dst_fs: int = 125,
    target_len: int | None = None,
    filter_order: int = 8,
) -> np.ndarray:
  """Strictly causal anti-aliasing decimation for `(C, L)` or `(N, C, L)` ECG arrays.

  Uses forward-only Butterworth `sosfilt` (never zero-phase `sosfiltfilt` and never
  whole-record FFT `resample`) so future samples can never leak into earlier patches
  for causal `LeNEPA` training. For the standard PTB-XL 500 Hz -> 125 Hz 10 s preset
  (`raw_len` in `[4992, 5000]`), trims to `4,992` samples (`9.984 s`) -> `1,248` samples
  (`78` patches of `16`). All other rates truncate cleanly to an exact multiple of `factor`.
  """
  if signals_cl.ndim not in (2, 3):
    raise ValueError(f'Expected (C, L) or (N, C, L), got shape {tuple(signals_cl.shape)}')
  if src_fs <= 0 or dst_fs <= 0 or src_fs % dst_fs != 0:
    raise ValueError(f'src_fs={src_fs} must be a positive integer multiple of dst_fs={dst_fs}')
  factor = src_fs // dst_fs
  raw_len = signals_cl.shape[-1]

  if target_len is None:
    if src_fs == 500 and dst_fs == 125 and 4992 <= raw_len <= 5000:
      src_len = 4992
    else:
      src_len = (raw_len // factor) * factor
    out_len = src_len // factor
  else:
    out_len = int(target_len)
    if out_len < 1:
      raise ValueError(f'target_len must be >= 1, got {out_len}')
    src_len = out_len * factor
    if src_len > raw_len:
      raise ValueError(
        f'Cannot decimate target_len={out_len} (needs {src_len} src samples) from raw_len={raw_len}')

  if out_len < 1 or src_len < factor:
    raise ValueError(f'Input length {raw_len} is too short for factor={factor} decimation')

  x = np.asarray(signals_cl[..., :src_len], dtype=np.float64)
  if factor == 1:
    return np.ascontiguousarray(x, dtype=np.float32)

  # Anti-aliasing cutoff at 0.8 * dst_nyquist = 0.8 / factor of src_nyquist.
  wn = 0.8 / float(factor)
  sos = signal.butter(filter_order, wn, btype='low', output='sos')
  # Initialize filter state from sample 0 only (strictly causal) to avoid t=0 step ringing.
  zi_unit = signal.sosfilt_zi(sos)  # [n_sections, 2]
  x0 = x[..., :1]  # [..., 1]
  zi = np.einsum('ij,...k->i...j', zi_unit, x0)
  filtered, _ = signal.sosfilt(sos, x, axis=-1, zi=zi)
  decimated = filtered[..., ::factor]
  if decimated.shape[-1] != out_len:
    raise ValueError(
      f'Decimated length mismatch: got {decimated.shape[-1]}, expected {out_len}')
  return np.ascontiguousarray(decimated, dtype=np.float32)


def _parse_scp_codes(raw: object) -> dict[str, float]:
  if isinstance(raw, dict):
    return {str(k): float(v) for k, v in raw.items()}
  parsed = ast.literal_eval(str(raw))
  if not isinstance(parsed, dict):
    raise TypeError(f'Expected dict for scp_codes, got {type(parsed).__name__}')
  return {str(k): float(v) for k, v in parsed.items()}


def _parse_strict_bool_series(series: pd.Series, col_name: str) -> np.ndarray:
  """Parse a boolean metadata column strictly (rejecting NaN or ambiguous strings)."""
  out = np.empty(len(series), dtype=bool)
  for idx, val in enumerate(series.tolist()):
    if pd.isna(val):
      raise ValueError(f'Missing/NaN value in {col_name!r} at row {idx}')
    if isinstance(val, (bool, np.bool_)):
      out[idx] = bool(val)
    elif isinstance(val, (int, np.integer)) and int(val) in (0, 1):
      out[idx] = bool(int(val))
    elif isinstance(val, str) and val.strip().lower() in ('true', '1'):
      out[idx] = True
    elif isinstance(val, str) and val.strip().lower() in ('false', '0'):
      out[idx] = False
    else:
      raise ValueError(f'Invalid boolean value {val!r} in {col_name!r} at row {idx}')
  return out


def build_ptbxl_manifest(
    ptbxl_dir: str | Path,
    *,
    deduplicate_patients: bool = True,
    human_validated_only: bool = False,
) -> PTBXLManifest:
  """Load `ptbxl_database.csv` and build verified patient-disjoint folds 1-8 / 9 / 10.

  Validates that every fold lies in `1..10`, applies eligibility (`human_validated_only`)
  with strict boolean parsing, checks cross-fold patient disjointness BEFORE
  deduplication, and deduplicates deterministically by lowest `ecg_id` per `patient_id`.
  """
  root = Path(ptbxl_dir)
  db_path = root / 'ptbxl_database.csv'
  df = pd.read_csv(db_path)
  required = {'ecg_id', 'patient_id', 'strat_fold', 'filename_hr', 'scp_codes'}
  missing = required - set(df.columns)
  if missing:
    raise ValueError(f'Missing required columns {sorted(missing)} in {db_path}')

  df = df.copy()
  df['ecg_id'] = df['ecg_id'].astype(np.int64)
  df['patient_id'] = df['patient_id'].astype(np.int64)
  df['strat_fold'] = df['strat_fold'].astype(np.int64)

  bad_folds = df.loc[~df['strat_fold'].between(1, 10), 'strat_fold'].unique().tolist()
  if bad_folds:
    raise ValueError(f'Invalid strat_fold values {bad_folds} in {db_path}; expected 1..10')

  if human_validated_only:
    if 'validated_by_human' not in df.columns:
      raise ValueError(f'validated_by_human column missing in {db_path}')
    hv_mask = _parse_strict_bool_series(df['validated_by_human'], 'validated_by_human')
    df = df.loc[hv_mask].copy()

  # Check cross-fold patient disjointness BEFORE deduplication so source corruption cannot hide.
  pre_train = set(df.loc[df['strat_fold'].between(1, 8), 'patient_id'].tolist())
  pre_val = set(df.loc[df['strat_fold'] == 9, 'patient_id'].tolist())
  pre_test = set(df.loc[df['strat_fold'] == 10, 'patient_id'].tolist())
  if (pre_train & pre_val) or (pre_train & pre_test) or (pre_val & pre_test):
    raise ValueError(
      f'Patient leakage across folds: train&val={len(pre_train & pre_val)}, '
      f'train&test={len(pre_train & pre_test)}, val&test={len(pre_val & pre_test)}'
    )

  df = df.sort_values('ecg_id', kind='mergesort')
  if deduplicate_patients:
    df = df.drop_duplicates(subset=['patient_id'], keep='first').copy()

  df = df.reset_index(drop=True)
  df['scp_codes_parsed'] = df['scp_codes'].map(_parse_scp_codes)

  train_mask = df['strat_fold'].between(1, 8).to_numpy(dtype=bool, copy=True)
  val_mask = (df['strat_fold'] == 9).to_numpy(dtype=bool, copy=True)
  test_mask = (df['strat_fold'] == 10).to_numpy(dtype=bool, copy=True)
  if not np.all((train_mask.astype(int) + val_mask.astype(int) + test_mask.astype(int)) == 1):
    raise ValueError('Every manifest row must belong to exactly one split (train, val, or test)')

  split_sha = {}
  for name, mask in (('train', train_mask), ('val', val_mask), ('test', test_mask)):
    sub = df.loc[mask, ['ecg_id', 'patient_id', 'strat_fold']]
    split_sha[name] = _sha256_json(sub.values.tolist())

  return PTBXLManifest(
    df=df,
    train_mask=train_mask,
    val_mask=val_mask,
    test_mask=test_mask,
    deduplicate_patients=deduplicate_patients,
    human_validated_only=human_validated_only,
    split_sha256=split_sha,
  )


def _is_positive_3state(likelihood: float, threshold: float) -> bool:
  """3-state PTB-XL rule: `v == 0` is an ungraded positive; `v > 0` requires `v >= threshold`."""
  if likelihood == 0.0:
    return True
  return likelihood >= threshold


def build_ptbxl_labels(
    manifest: PTBXLManifest,
    ptbxl_dir: str | Path,
    *,
    task: PTBXLTask,
    likelihood_threshold: float = 50.0,
    min_train_positives: int = 1,
) -> PTBXLLabelSet:
  """Build train-fold-selected multi-hot labels with exact 3-state `scp_codes` semantics.

  Preserves the exact row order of `manifest.df` across every task (never drops zero-label
  rows) and determines the eligible class list strictly on `manifest.train_mask` (Folds 1-8).
  """
  if task not in VALID_TASKS:
    raise ValueError(f'Unknown PTB-XL task {task!r}; expected one of {VALID_TASKS}')
  if likelihood_threshold < 0.0 or likelihood_threshold > 100.0:
    raise ValueError(f'likelihood_threshold must be in [0, 100], got {likelihood_threshold}')

  scp_df = pd.read_csv(Path(ptbxl_dir) / 'scp_statements.csv', index_col=0)
  diag_df = scp_df[scp_df['diagnostic'] == 1.0]
  form_codes = set(scp_df[scp_df['form'] == 1.0].index.astype(str))
  rhythm_codes = set(scp_df[scp_df['rhythm'] == 1.0].index.astype(str))
  diag_codes = set(diag_df.index.astype(str))
  diag_to_super = {
    str(k): str(v)
    for k, v in diag_df['diagnostic_class'].dropna().items()
    if str(v) != 'nan'
  }
  diag_to_sub = {
    str(k): str(v)
    for k, v in diag_df['diagnostic_subclass'].dropna().items()
    if str(v) != 'nan'
  }

  def _map_codes(raw_codes: list[str]) -> set[str]:
    if task == 'superdiagnostic':
      return {diag_to_super[c] for c in raw_codes if c in diag_to_super}
    if task == 'subdiagnostic':
      return {diag_to_sub[c] for c in raw_codes if c in diag_to_sub}
    if task == 'diagnostic':
      return {c for c in raw_codes if c in diag_codes}
    if task == 'form':
      return {c for c in raw_codes if c in form_codes}
    if task == 'rhythm':
      return {c for c in raw_codes if c in rhythm_codes}
    return set(raw_codes)

  row_pos_codes: list[set[str]] = []
  row_amb_codes: list[set[str]] = []
  for scp_dict in manifest.df['scp_codes_parsed']:
    pos_raw = [
      code for code, val in scp_dict.items()
      if _is_positive_3state(float(val), likelihood_threshold)
    ]
    amb_raw = [
      code for code, val in scp_dict.items()
      if 0.0 < float(val) < likelihood_threshold
    ]
    pos_mapped = _map_codes(pos_raw)
    amb_mapped = _map_codes(amb_raw) - pos_mapped
    row_pos_codes.append(pos_mapped)
    row_amb_codes.append(amb_mapped)

  # Select eligible classes strictly from training folds (1-8) — zero val/test leakage.
  train_counts_all: dict[str, int] = {}
  for idx, is_train in enumerate(manifest.train_mask):
    if is_train:
      for code in row_pos_codes[idx]:
        train_counts_all[code] = train_counts_all.get(code, 0) + 1

  class_names = tuple(
    sorted(code for code, cnt in train_counts_all.items() if cnt >= min_train_positives)
  )
  code_to_col = {c: i for i, c in enumerate(class_names)}

  y = np.zeros((len(row_pos_codes), len(class_names)), dtype=np.uint8)
  ambiguous = np.zeros((len(row_pos_codes), len(class_names)), dtype=bool)
  for row_i, (p_codes, a_codes) in enumerate(zip(row_pos_codes, row_amb_codes, strict=True)):
    for c in p_codes:
      col = code_to_col.get(c)
      if col is not None:
        y[row_i, col] = 1
    for c in a_codes:
      col = code_to_col.get(c)
      if col is not None:
        ambiguous[row_i, col] = True

  has_any = y.sum(axis=1) > 0
  train_pos = {c: int(y[manifest.train_mask, i].sum()) for i, c in enumerate(class_names)}
  val_pos = {c: int(y[manifest.val_mask, i].sum()) for i, c in enumerate(class_names)}
  test_pos = {c: int(y[manifest.test_mask, i].sum()) for i, c in enumerate(class_names)}

  label_sha = _sha256_json({
    'task': task,
    'likelihood_threshold': float(likelihood_threshold),
    'class_names': list(class_names),
    'ecg_ids': manifest.df['ecg_id'].tolist(),
    'y_sha256': hashlib.sha256(y.tobytes()).hexdigest(),
  })

  return PTBXLLabelSet(
    task=task,
    class_names=class_names,
    y=y,
    ambiguous_mask=ambiguous,
    has_any_label=has_any,
    train_pos_counts=train_pos,
    val_pos_counts=val_pos,
    test_pos_counts=test_pos,
    likelihood_threshold=float(likelihood_threshold),
    label_sha256=label_sha,
  )


def fit_train_lead_stats(x_train: np.ndarray, *, eps: float = 1e-8) -> tuple[np.ndarray, np.ndarray]:
  """Fit per-lead `(mean, std)` in float64 strictly on training folds `[N_train, C, L]`."""
  if x_train.ndim != 3:
    raise ValueError(f'Expected 3D [N, C, L] array, got shape {tuple(x_train.shape)}')
  x64 = np.asarray(x_train, dtype=np.float64)
  mean = x64.mean(axis=(0, 2))
  std = np.maximum(x64.std(axis=(0, 2)), eps)
  return mean.astype(np.float64), std.astype(np.float64)


def apply_train_fold_scale(
    x: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
) -> np.ndarray:
  """Apply train-fitted per-lead `(x - mean) / std` without clipping (causal-safe)."""
  if x.ndim not in (2, 3):
    raise ValueError(f'Expected (C, L) or (N, C, L), got shape {tuple(x.shape)}')
  if x.ndim == 2:
    out = (x.astype(np.float64) - mean[:, None]) / std[:, None]
  else:
    out = (x.astype(np.float64) - mean[None, :, None]) / std[None, :, None]
  return np.ascontiguousarray(out, dtype=np.float32)


def load_ptbxl_waveforms(
    manifest: PTBXLManifest,
    ptbxl_dir: str | Path,
    *,
    dst_fs: int = 125,
    target_len: int | None = None,
    filter_order: int = 8,
) -> np.ndarray:
  """Load and causally decimate all waveforms in `manifest.df` into `[N, 12, L]` float32 mV."""
  root = Path(ptbxl_dir)
  records: list[np.ndarray] = []
  for rel in manifest.df['filename_hr'].tolist():
    sig_tc, leads, src_fs = read_wfdb_record_16(root / str(rel))
    sig_cl = reorder_leads(sig_tc, leads, PTBXL_LEADS)
    dec = decimate_ecg_causal(
      sig_cl,
      src_fs=src_fs,
      dst_fs=dst_fs,
      target_len=target_len,
      filter_order=filter_order,
    )
    records.append(dec)
  return np.stack(records, axis=0).astype(np.float32, copy=False)


def extract_fft_features(
    x: np.ndarray,
    *,
    fs_hz: int = 125,
    f_min: float = 0.5,
    f_max: float = 45.0,
    n_bins: int = 64,
    eps: float = 1e-8,
) -> np.ndarray:
  """Band-pooled log-magnitude FFT baseline `[N, C * n_bins]` on `[N, C, L]` waveforms."""
  if x.ndim != 3:
    raise ValueError(f'Expected 3D [N, C, L] array, got shape {tuple(x.shape)}')
  N, C, L = x.shape
  freqs = np.fft.rfftfreq(L, d=1.0 / float(fs_hz))
  mag = np.abs(np.fft.rfft(x.astype(np.float64), axis=-1))  # [N, C, F]
  edges = np.linspace(f_min, min(f_max, fs_hz / 2.0), n_bins + 1)
  feats = np.zeros((N, C, n_bins), dtype=np.float32)
  for b in range(n_bins):
    lo, hi = edges[b], edges[b + 1]
    mask = (freqs >= lo) & (freqs <= hi if b == n_bins - 1 else freqs < hi)
    if np.any(mask):
      feats[:, :, b] = np.log(mag[:, :, mask].mean(axis=-1) + eps).astype(np.float32)
    else:
      nearest = int(np.argmin(np.abs(freqs - 0.5 * (lo + hi))))
      feats[:, :, b] = np.log(mag[:, :, nearest] + eps).astype(np.float32)
  return feats.reshape(N, C * n_bins)


def extract_voltage_features(x_mv: np.ndarray) -> np.ndarray:
  """Mandatory voltage-only baseline `[N, C * 6]` (mean, std, rms, ptp, p05, p95 per lead)."""
  if x_mv.ndim != 3:
    raise ValueError(f'Expected 3D [N, C, L] physical mV array, got shape {tuple(x_mv.shape)}')
  x64 = np.asarray(x_mv, dtype=np.float64)
  mean = x64.mean(axis=-1)
  std = x64.std(axis=-1)
  rms = np.sqrt(np.mean(x64 ** 2, axis=-1))
  ptp = np.ptp(x64, axis=-1)
  p05 = np.percentile(x64, 5.0, axis=-1)
  p95 = np.percentile(x64, 95.0, axis=-1)
  stacked = np.stack([mean, std, rms, ptp, p05, p95], axis=-1)  # [N, C, 6]
  return np.ascontiguousarray(stacked.reshape(x64.shape[0], -1), dtype=np.float32)

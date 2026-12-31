"""Pure data-layer unit tests for first-class PTB-XL ECG loading (zero optional SSL deps)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from data.ptbxl import (
  PTBXL_LEADS,
  apply_train_fold_scale,
  build_ptbxl_labels,
  build_ptbxl_manifest,
  decimate_ecg_causal,
  extract_fft_features,
  extract_voltage_features,
  fit_train_lead_stats,
  load_ptbxl_waveforms,
  read_wfdb_record_16,
  reorder_leads,
)


def _write_synthetic_wfdb16(
    base: Path,
    signals_mv: np.ndarray,
    leads: list[str],
    *,
    fs_hz: int = 500,
    gain_field: str = '1000(12)/mV',
    gain_val: float = 1000.0,
    baseline: int = 12,
    adc_zero: int = 0,
    fmt_field: str = '16',
    unit_scale: float = 1.0,
    raw_int16_override: np.ndarray | None = None,
) -> None:
  """Write a WFDB format-16 .hea + .dat pair from float32 (T, C) millivolts."""
  base.parent.mkdir(parents=True, exist_ok=True)
  T, C = signals_mv.shape
  dat_path = Path(f'{base}.dat')
  hea_path = Path(f'{base}.hea')
  dat_name = dat_path.name
  if raw_int16_override is not None:
    int16_arr = raw_int16_override.astype('<i2')
  else:
    raw_units = signals_mv.astype(np.float64) / unit_scale
    int16_arr = np.round(raw_units * gain_val + baseline).astype('<i2')
  int16_arr.tofile(dat_path)
  lines = [f'{base.name} {C} {fs_hz} {T}']
  for ch, lead in enumerate(leads):
    lines.append(
      f'{dat_name} {fmt_field} {gain_field} 16 {adc_zero} {int(int16_arr[0, ch])} 0 0 {lead}'
    )
  hea_path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def test_wfdb16_reader_roundtrip_dotted_name_units_and_guards(tmp_path: Path):
  rng = np.random.default_rng(17)
  sig_mv = (rng.standard_normal((200, 12)) * 0.4).astype(np.float32)

  # 1. Dotted basename + scientific gain + microvolts (/uV -> mV) + adc_zero fallback
  dotted_base = tmp_path / 'rec.v1'
  _write_synthetic_wfdb16(
    dotted_base,
    sig_mv,
    list(PTBXL_LEADS),
    gain_field='1e1/uV',
    gain_val=10.0,
    baseline=5,
    adc_zero=5,
    unit_scale=1e-3,
  )
  read_tc, leads, fs = read_wfdb_record_16(dotted_base)
  assert fs == 500 and leads == list(PTBXL_LEADS)
  np.testing.assert_allclose(read_tc, sig_mv, atol=2e-3)

  # 2. Volts unit (/V -> mV) with explicit baseline (1e6 ADC/V = 1000 ADC/mV)
  volts_base = tmp_path / 'rec_volts'
  _write_synthetic_wfdb16(
    volts_base,
    sig_mv,
    list(PTBXL_LEADS),
    gain_field='1e6(-7)/V',
    gain_val=1e6,
    baseline=-7,
    unit_scale=1e3,
  )
  read_v, _, _ = read_wfdb_record_16(volts_base)
  np.testing.assert_allclose(read_v, sig_mv, atol=2e-3)

  # 3. Reject -32768 invalid-sample sentinel
  bad_sentinel = np.zeros((10, 12), dtype='<i2')
  bad_sentinel[3, 4] = -32768
  sentinel_base = tmp_path / 'rec_sentinel'
  _write_synthetic_wfdb16(
    sentinel_base, np.zeros((10, 12), dtype=np.float32), list(PTBXL_LEADS),
    raw_int16_override=bad_sentinel,
  )
  with pytest.raises(ValueError, match='-32768'):
    read_wfdb_record_16(sentinel_base)

  # 4. Reject format modifiers (+offset, :skew, xN)
  for bad_fmt in ('16+24', '16:1', '16x2'):
    mod_base = tmp_path / f'rec_{bad_fmt.replace(":", "_")}'
    _write_synthetic_wfdb16(
      mod_base, sig_mv[:10], list(PTBXL_LEADS), fmt_field=bad_fmt,
    )
    with pytest.raises(ValueError, match='Unsupported WFDB format'):
      read_wfdb_record_16(mod_base)

  # 5. Reject unknown unit
  unit_base = tmp_path / 'rec_bad_unit'
  _write_synthetic_wfdb16(unit_base, sig_mv[:10], list(PTBXL_LEADS), gain_field='1000/kV')
  with pytest.raises(ValueError, match='Unsupported WFDB physical unit'):
    read_wfdb_record_16(unit_base)

  # 6. Reject missing field-9 lead name
  hea_missing_lead = tmp_path / 'rec_nolead.hea'
  np.zeros((10, 2), dtype='<i2').tofile(tmp_path / 'rec_nolead.dat')
  hea_missing_lead.write_text(
    'rec_nolead 2 500 10\nrec_nolead.dat 16 1000/mV 16 0 0 0 0\nrec_nolead.dat 16 1000/mV 16 0 0 0 0\n',
    encoding='utf-8',
  )
  with pytest.raises(ValueError, match='Missing WFDB lead description'):
    read_wfdb_record_16(tmp_path / 'rec_nolead')


def test_decimate_ecg_causal_rates_lengths_and_causality():
  rng = np.random.default_rng(42)
  raw_500 = rng.standard_normal((2, 12, 5000)).astype(np.float32)
  raw_mut = raw_500.copy()
  raw_mut[:, :, 640:] += 50.0

  dec1 = decimate_ecg_causal(raw_500, src_fs=500, dst_fs=125)
  dec2 = decimate_ecg_causal(raw_mut, src_fs=500, dst_fs=125)
  assert dec1.shape == (2, 12, 1248)
  np.testing.assert_array_equal(dec1[:, :, :160], dec2[:, :, :160])

  # 500 -> 100 Hz and 500 -> 50 Hz must work without failing on 4992 divisibility
  dec100 = decimate_ecg_causal(raw_500[0], src_fs=500, dst_fs=100)
  dec50 = decimate_ecg_causal(raw_500[0], src_fs=500, dst_fs=50)
  assert dec100.shape == (12, 1000)
  assert dec50.shape == (12, 500)

  # 30-second recordings (15,000 samples) must NOT be truncated to 4,992
  long_sig = rng.standard_normal((12, 15000)).astype(np.float32)
  assert decimate_ecg_causal(long_sig, src_fs=500, dst_fs=500).shape == (12, 15000)
  assert decimate_ecg_causal(long_sig, src_fs=500, dst_fs=125).shape == (12, 3750)

  # Too-short signal raises ValueError cleanly
  with pytest.raises(ValueError, match='too short'):
    decimate_ecg_causal(np.zeros((12, 2), dtype=np.float32), src_fs=500, dst_fs=125)


def test_ptbxl_manifest_3state_labels_controls_and_leakage_guards(tmp_path: Path):
  """End-to-end test of WFDB-16, patient dedup, 3-state scp_codes, ambiguity mask, and guards."""
  scp_rows = [
    {'code': 'NORM', 'diagnostic': 1.0, 'form': 0.0, 'rhythm': 0.0, 'diagnostic_class': 'NORM', 'diagnostic_subclass': 'NORM'},
    {'code': 'LVH', 'diagnostic': 1.0, 'form': 0.0, 'rhythm': 0.0, 'diagnostic_class': 'HYP', 'diagnostic_subclass': 'LVH'},
    {'code': 'IMI', 'diagnostic': 1.0, 'form': 0.0, 'rhythm': 0.0, 'diagnostic_class': 'MI', 'diagnostic_subclass': 'IMI'},
    {'code': 'AFIB', 'diagnostic': 0.0, 'form': 0.0, 'rhythm': 1.0, 'diagnostic_class': np.nan, 'diagnostic_subclass': np.nan},
    {'code': 'SR', 'diagnostic': 0.0, 'form': 0.0, 'rhythm': 1.0, 'diagnostic_class': np.nan, 'diagnostic_subclass': np.nan},
    {'code': 'RARE_TEST_ONLY', 'diagnostic': 1.0, 'form': 0.0, 'rhythm': 0.0, 'diagnostic_class': 'CD', 'diagnostic_subclass': 'RARE'},
  ]
  pd.DataFrame(scp_rows).set_index('code').to_csv(tmp_path / 'scp_statements.csv')

  shuffled_leads = list(reversed(PTBXL_LEADS))
  rng = np.random.default_rng(10)
  meta_rows = [
    {'ecg_id': 2, 'patient_id': 100, 'strat_fold': 1, 'validated_by_human': 'False',
     'filename_hr': 'rec/r002', 'scp_codes': "{'NORM': 100.0, 'AFIB': 0.0}"},
    {'ecg_id': 5, 'patient_id': 100, 'strat_fold': 1, 'validated_by_human': 'True',
     'filename_hr': 'rec/r005', 'scp_codes': "{'LVH': 80.0, 'SR': 0.0}"},
    {'ecg_id': 3, 'patient_id': 101, 'strat_fold': 2, 'validated_by_human': True,
     'filename_hr': 'rec/r003', 'scp_codes': "{'LVH': 35.0, 'IMI': 100.0, 'SR': 0.0}"},
    {'ecg_id': 4, 'patient_id': 102, 'strat_fold': 9, 'validated_by_human': True,
     'filename_hr': 'rec/r004', 'scp_codes': "{'NORM': 100.0}"},
    {'ecg_id': 6, 'patient_id': 103, 'strat_fold': 10, 'validated_by_human': True,
     'filename_hr': 'rec/r006', 'scp_codes': "{'RARE_TEST_ONLY': 100.0, 'AFIB': 0.0}"},
  ]
  pd.DataFrame(meta_rows).to_csv(tmp_path / 'ptbxl_database.csv', index=False)

  ref_mv: dict[int, np.ndarray] = {}
  for row in meta_rows:
    sig_tc = (rng.standard_normal((5000, 12)) * 0.5).astype(np.float32)
    ref_mv[row['ecg_id']] = sig_tc
    _write_synthetic_wfdb16(tmp_path / row['filename_hr'], sig_tc, shuffled_leads)

  # 1. WFDB-16 reader + lead reordering accuracy
  read_tc, leads, fs = read_wfdb_record_16(tmp_path / 'rec/r002')
  assert fs == 500 and leads == shuffled_leads
  np.testing.assert_allclose(read_tc, ref_mv[2], atol=1e-3)
  reordered = reorder_leads(read_tc, leads, PTBXL_LEADS)
  assert reordered.shape == (12, 5000)
  np.testing.assert_allclose(reordered[0], read_tc[:, -1], atol=0.0)

  # 2. Manifest eligibility BEFORE dedup + strict string 'False' parsing
  m_all = build_ptbxl_manifest(tmp_path, deduplicate_patients=True, human_validated_only=False)
  assert m_all.df['ecg_id'].tolist() == [2, 3, 4, 6]
  assert m_all.train_mask.sum() == 2 and m_all.val_mask.sum() == 1 and m_all.test_mask.sum() == 1

  m_hv = build_ptbxl_manifest(tmp_path, deduplicate_patients=True, human_validated_only=True)
  assert m_hv.df['ecg_id'].tolist() == [3, 4, 5, 6]  # 'False' excluded -> patient 100 keeps ecg_id=5

  # 3. 3-state rhythm labels preserve v==0 AFIB, keep row 4 with has_any_label=False
  rhy = build_ptbxl_labels(m_all, tmp_path, task='rhythm', likelihood_threshold=50.0)
  assert rhy.class_names == ('AFIB', 'SR')
  assert rhy.y.shape == (4, 2)
  assert rhy.train_pos_counts == {'AFIB': 1, 'SR': 1}
  assert rhy.test_pos_counts == {'AFIB': 1, 'SR': 0}
  assert rhy.has_any_label.tolist() == [True, True, False, True]
  assert not rhy.ambiguous_mask.any()

  # 4. Diagnostic labels exclude Fold-10-only RARE_TEST_ONLY and track ambiguous_mask
  diag50 = build_ptbxl_labels(m_hv, tmp_path, task='diagnostic', likelihood_threshold=50.0)
  assert 'RARE_TEST_ONLY' not in diag50.class_names
  assert 'LVH' in diag50.class_names  # ecg_id=5 has LVH=80 in m_hv
  lvh_col = diag50.class_names.index('LVH')
  # Row 0 is ecg_id=3 (LVH=35 -> ambiguous at threshold 50, y=0); row 2 is ecg_id=5 (LVH=80 -> y=1)
  assert diag50.y[0, lvh_col] == 0 and bool(diag50.ambiguous_mask[0, lvh_col]) is True
  assert diag50.y[2, lvh_col] == 1 and bool(diag50.ambiguous_mask[2, lvh_col]) is False

  diag0 = build_ptbxl_labels(m_hv, tmp_path, task='diagnostic', likelihood_threshold=0.0)
  assert diag0.y[0, diag0.class_names.index('LVH')] == 1
  assert not diag0.ambiguous_mask.any()

  # 5. Waveforms + train-fold scale (zero clipping!) + FFT + voltage-only controls
  x_mv = load_ptbxl_waveforms(m_all, tmp_path, dst_fs=125)
  assert x_mv.shape == (4, 12, 1248)
  x_mv_peak = x_mv.copy()
  x_mv_peak[0, 0, 10] = 20.0  # extreme peak must NOT be clipped to +/-5
  mean, std = fit_train_lead_stats(x_mv[m_all.train_mask])
  x_scaled = apply_train_fold_scale(x_mv_peak, mean, std)
  assert x_scaled.shape == (4, 12, 1248) and np.isfinite(x_scaled).all()
  assert x_scaled[0, 0, 10] > 10.0
  fft_f = extract_fft_features(x_scaled, fs_hz=125, n_bins=64)
  volt_f = extract_voltage_features(x_mv)
  assert fft_f.shape == (4, 768) and volt_f.shape == (4, 72)
  assert np.isfinite(fft_f).all() and np.isfinite(volt_f).all()

  # 6. Cross-fold patient leakage raises EVEN WHEN deduplicate_patients=True
  bad_leak = pd.DataFrame(meta_rows + [{
    'ecg_id': 99, 'patient_id': 100, 'strat_fold': 10, 'validated_by_human': True,
    'filename_hr': 'rec/r002', 'scp_codes': "{'NORM': 100.0}",
  }])
  bad_leak.to_csv(tmp_path / 'ptbxl_database.csv', index=False)
  with pytest.raises(ValueError, match='Patient leakage'):
    build_ptbxl_manifest(tmp_path, deduplicate_patients=True)

  # 7. NaN in validated_by_human raises ValueError when human_validated_only=True
  bad_bool = pd.DataFrame(meta_rows)
  bad_bool.loc[0, 'validated_by_human'] = np.nan
  bad_bool.to_csv(tmp_path / 'ptbxl_database.csv', index=False)
  with pytest.raises(ValueError, match='NaN'):
    build_ptbxl_manifest(tmp_path, human_validated_only=True)

  # 8. Invalid strat_fold raises ValueError
  bad_fold = pd.DataFrame(meta_rows)
  bad_fold.loc[0, 'strat_fold'] = 11
  bad_fold.to_csv(tmp_path / 'ptbxl_database.csv', index=False)
  with pytest.raises(ValueError, match='strat_fold'):
    build_ptbxl_manifest(tmp_path)

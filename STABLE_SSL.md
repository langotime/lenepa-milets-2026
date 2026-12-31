# Using stable-ssl-losses with LeJEPA and LeNEPA

> [Tested] See the [native LeJEPA study](lenepa_pilot/p0/README.md) for all ten complete registry objectives and the new data quotas. The original pilot commands below retain their historical settings.

[Adapted] [Extrapolated] This optional example uses the existing model classes
and the [stable-ssl-losses](https://github.com/langotime/stable-ssl-losses)
registry. The paper reproduction commands keep their original losses.

Run from this checkout in a clean environment with Python 3.12. The example
only needs PyTorch, NumPy, PyYAML and the external loss library.

```bash
uv run --no-project --with numpy --with pyyaml \
  --with 'stable-ssl-losses @ git+https://github.com/langotime/stable-ssl-losses.git@538066465844945725571117a2e4ec2187ffac38' \
  python -m models.stable_ssl
```

The [adapter](models/stable_ssl.py) builds a new model for each comparison.
For example, a step on a batch of 16 univariate windows uses

```python
import torch
from models.stable_ssl import build_model

model = build_model("lenepa", "visreg", batch_size=16)
optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4)
x = torch.randn(16, 1, 512)
optimizer.zero_grad(set_to_none=True)
loss = model(x)["loss"]
loss.backward()
optimizer.step()
```

* **LeJEPA** accepts any registered multi-view `view_loss` from `stable-ssl-losses`
  (core objectives `sigreg`, `visreg`, `mmse_lw`, `shared_gaussianization`,
  `spherical_log_sigreg`, `spherical_log_swd`, and any newer registered objectives such
  as projector-free / `d1`-free losses when installed from the corresponding `stable-ssl-losses`
  revision; note the pinned MiLeTS pilot revision `53806646...` above predates the
  projector-free branch and `center_views=True`).
  Clean multi-channel views are gathered via `model.visible_views(...)` with explicit
  original `rope_positions` (zero RoPE timestamp compression and zero hidden-patch
  leakage for `projector="identity"` and `"ln_mlp"`; training-mode `"bn_mlp"` shares
  batch statistics across `[V*B, D]`). Note: `LeJEPA._get_view_embeddings` now also
  preserves original RoPE timestamps on `remove` masking; use tag `milets-2026-paper`
  to reproduce historical pre-fix runs.
* **LeNEPA** accepts a spread-only `temporal_loss` (`sigreg`, `visreg`,
  `spherical_log_sigreg`, `spherical_log_swd`) in its existing time slot. The model
  still predicts the next patch causally with gradients through both sides (`projector="bn_mlp"`
  is rejected for causal `LeNEPA` to prevent cross-time leakage).

### First-class 12-lead ECG (`PTB-XL`) usage

`build_ecg_model` and `data.ptbxl` work without `hydra`, `omegaconf`, `wandb`, or `wfdb`:

```python
import numpy as np
import torch
from models.JEPA import sample_contiguous_positions
from models.stable_ssl import build_ecg_model

model = build_ecg_model("lejepa", "mmse_lw", projector="identity")
x = torch.randn(16, 12, 1248)  # 125 Hz, 9.984 s = 78 patches of 16
rng = np.random.default_rng(42)
pos = sample_contiguous_positions(16, 4, 78, 32, 48, rng=rng)
out = model(x, positions=pos, norm_mode="none")  # train_fold_scale primary
out["loss"].backward()
```

Use `data.ptbxl` for pure-NumPy WFDB-16 reading, strictly causal 4× anti-aliasing
decimation (`decimate_ecg_causal`), patient-disjoint 1-record-per-patient manifests
(`Folds 1–8` train / `Fold 9` val / locked `Fold 10` test), 3-state `scp_codes` labels
(preserving `v == 0` ungraded rhythm positives), train-fold per-lead scaling, and
`FFT` / `voltage-only` controls.

The example uses dense fixed patches and a projector with hidden LayerNorm and
an unnormalized linear output. Keep whole-window statistics out of causal
prediction. Compare losses within one recipe using identical training windows.
The benchmark CLI in stable-ssl-losses supports local arrays and generated data.

**Import migration.** The private package moved from `losses` to
`models.legacy_losses` to avoid shadowing the registry. Change direct imports
such as `from losses.sigreg import SIGReg` to `from models.legacy_losses.sigreg import SIGReg`.
Existing parameter state dictionaries keep their keys. For old pickled module
objects, export state dictionaries in the original environment first.


## Paired LeNEPA objectives

[Adapted] [Extrapolated] For either `spherical_log_sigreg` or `spherical_log_swd`,
choose `prediction="mse"` (the default) or `prediction="spherical"`.
Both use the same model, input and final layers, shared sketch directions
and temporal weight. The regularizer has no same-position agreement term.

```python
from models.stable_ssl import build_model

model = build_model("lenepa", "spherical_log_sigreg", prediction="spherical")
```

For each series and layer, the library computes one spread statistic over
the full time axis of projected patch embeddings. It normalizes each token
and scales by the square root of the embedding width before projection.
SIGReg clamps the off-diagonal Epps–Pulley statistic at zero. SWD uses the
squared sliced Wasserstein distance. The log is inside the group average.

```text
reg = 0.5 * mean_{series,layer} log(R_time + 0.01)
mse = mean((pred[:, :-1] - target[:, 1:]) ** 2)
I   = (1 + mean_{series,time} cosine(pred[:, :-1], target[:, 1:])) / 2
loss = mse + reg    or    -log(clamp(I, 1e-8, 1)) + reg
```

The original SIGReg and VISReg arms retain MSE and their multiplier of 2.5.
The spherical arms include the weight inside `reg` and apply no further scaling.
Compare matched steps and seeds within each pair. Comparing against the
original baselines changes the regularization recipe, including its scale.
Raw MSE can decrease as norms shrink. Check `term_history` for the first
training batch and every 500 updates, and `last_terms` for the final batch.
Read prediction and target norms, mean cosine, spread and prediction terms
alongside the frozen probes and centered rank.
Sequential tokens can be correlated. The off-diagonal correction alone gives
no guarantee of unbiasedness on time series.

## Training and diagnostics

The optional [pilot](lenepa_pilot/train_and_eval.py) needs scikit-learn in
addition to the example dependencies. Run from this repository with the
library installed, or use the preset launcher in stable-ssl-losses.

```python
from lenepa_pilot.train_and_eval import run_timeseries_benchmark

result = run_timeseries_benchmark(
    recipe="lenepa", loss_name="spherical_log_swd", prediction="mse", smoke=True
)
print(result["last_terms"])
```

The default encoder has 8 blocks, width 256, 512 samples, patches of 8 and
a 64-dimensional projector. CPU smoke uses two steps on length 64, width 32
and two blocks. The training timer excludes setup and diagnostics. Checkpoints
contain the model and optimizer states and the random stream for projections.
The step and seed determine masks and data. Use a new checkpoint directory
after migration. Resume rejects previous source fingerprints.

## Launcher inputs

* `--source synthetic` samples sine waves, square waves, steps and pulses with
  independent Gaussian, uniform or Student-t (4 degrees of freedom) noise.
* `--source local --windows train.npy` reads a memory-mapped numeric array
  shaped (rows, samples). Supply at least 256 train-only rows with at least
  512 samples each. Each step samples distinct rows and a random contiguous
  window per row. Only sampled windows are checked for finite values.
* `--source mixed --windows train.npy` draws half a batch from each source.
  Local rows can contain measurements or offline generator outputs.

Split by original recording or process and deduplicate **before** windowing.
For example, use disjoint training queries from [BOOM](https://huggingface.co/datasets/Datadog/BOOM).
Keep different realizations of a latent process together. Choose a consistent
sampling interval and handle gaps upstream. Use training-only scale constants
or causal preprocessing. Whole-window normalization leaks future samples.
No labels or text are passed to the encoders.

The synthetic diagnostic fits a ridge classifier to independent examples of
the same four families and scores a separate half. Read each layer alongside
initialization, raw samples and Fourier magnitudes. A local-only run measures
transfer to synthetic signals. These are development diagnostics. No real-data
generalization, best layer, or loss ranking is established by smoke tests.

## Three training regimes on the same ten variants

The matrix reads the existing YAML list from stable-ssl-losses. LeNEPA owns
data, training and evaluation. Run from the repository root. Put the library
checkout at revision `fdc516dc1e16a6d011aa9f397f676f6681dd5195` and an
[Aionoscope checkout](https://github.com/langotime/aionoscope/tree/9d879a4863207f540894deb2c4ab5bd715f885ed)
on `PYTHONPATH`. Use the dependencies above plus PyArrow, SciPy, pandas,
scikit-learn, psutil, tqdm and hydra-core. Generation uses the same backend
as the paper on a 512-point grid with two active components.

```bash
export PYTHONPATH="$SSL_ROOT:$AIONO_ROOT"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m lenepa_pilot.prepare --cache "$CACHE" --out "$POOLS"
python -m lenepa_pilot.matrix --mode smoke --pools "$POOLS" \
  --preset "$SSL_ROOT/benchmarks/configs/presets.yaml" --output "$RUN"
python -m lenepa_pilot.matrix --mode timing --pools "$POOLS" \
  --preset "$SSL_ROOT/benchmarks/configs/presets.yaml" --output "$RUN"
```

Preparation downloads the pinned [CauKer2M](https://huggingface.co/datasets/paris-noah/CauKer2M)
parquet (about 5.7 GB) and a seeded subset of [BOOM](https://huggingface.co/datasets/Datadog/BOOM).
Give each writer a fresh output directory. Keep generated pools and checkpoints
outside git. The manifest records hashes, row counts, query membership and
filter counts. Sampling is uniform over retained windows within a source,
without replacement within a batch. Rows may repeat between steps.

| Training source | CauKer2M | Aionoscope | BOOM |
| --- | ---: | ---: | ---: |
| Synthetic | 128 | 128 | 0 |
| Real | 0 | 0 | 256 |
| Mixed | 64 | 64 | 128 |

The default preparation retains 65,536 windows per synthetic source. It shuffles
CauKer row groups, then reads sequentially. For BOOM it selects 384 queries and
reserves 48 each for probe fitting and testing before extracting any windows.
All channels of one query stay together. Sample at most 128 channels per query
and 128 candidate windows per channel. Training stride is 128. Retain up to 512
windows per training query and 32 non-overlapping examples per probe query.
Frequencies vary. Drop short, nonfinite and near-constant contexts and remove
exact series and normalized context repeats across splits. Some queries can
contribute zero windows. Related metrics can still occur across queries.
These checkpoints are unsuitable for independent evaluation on official BOOM.

The encoder sees 8-point tokens standardized with statistics up to the end of
that token. The real diagnostic uses 512 observed points and predicts the mean
of the next 64 in observed-context units, transformed as
`sign(y) * log1p(abs(y))`. Fit a fixed ridge regression (alpha 10) on each
frozen layer after mean pooling, with feature scaling fitted on the probe fit
split. Report mean absolute error averaged equally across test queries.
Compare with initialization, raw, Fourier, persistence and context mean.
The synthetic classifier remains a separate diagnostic on fresh processes.

Timing measures 30 warmup and 150 synchronized training steps in five blocks.
Include the cost of the first 30 steps, setup and probes once per cell, then
extrapolate remaining updates and one checkpoint every 500 steps. Timing
discards probe scores. After budgeting, run the same command with
`--mode train --steps N --seconds S` for a fresh, common step count.
The limit S is cumulative training time per cell. Increase it to resume an
interrupted cell at the limit. Repeat the same command and output path to skip
completed cells and resume checkpoints. A single seed is exploratory.

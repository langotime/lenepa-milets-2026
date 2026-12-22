# Using stable-ssl-losses with LeJEPA and LeNEPA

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

* **LeJEPA** accepts a complete `view_loss`. The adapter sends the global
  embedding first, followed by two masked views, and sets `n_global=1`.
  Try `sigreg`, `visreg`, `spherical_log_sigreg` or `spherical_log_swd`.
* **LeNEPA** accepts a `temporal_loss` in its existing time slot. The model
  still predicts the next patch with gradients through both sides. The original
  `sigreg` and `visreg` variants expose the spread-only setting used here. The adapter
  sets `lamb=1`, shares random directions, averages over layers and series,
  and cancels the registry's sample count factor for SIGReg alone.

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

# Using stable-ssl-losses with LeJEPA and LeNEPA

[Adapted] [Extrapolated] This optional example uses the existing model classes
and the [stable-ssl-losses](https://github.com/langotime/stable-ssl-losses)
registry. The paper reproduction commands keep their original losses.

Run from this checkout in a clean environment with Python 3.12. The example
only needs PyTorch, NumPy, PyYAML and the external loss library.

```bash
uv run --no-project --with numpy --with pyyaml \
  --with 'stable-ssl-losses @ git+https://github.com/langotime/stable-ssl-losses.git@76f7781d58fd6e57f191d4df79509d23501bf26a' \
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
  still predicts the next patch with gradients through both sides. Only
  `sigreg` and `visreg` expose the spread-only setting used here. The adapter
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

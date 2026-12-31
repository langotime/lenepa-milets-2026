"""First-class integration with https://github.com/langotime/stable-ssl-losses.

Supports both single-channel 1D time-series (`build_model` defaults) and multi-channel
12-lead ECG (`build_model(..., channels=PTBXL_CHANNELS, ...)` / `build_ecg_model`)
for multi-view `LeJEPA` (any registered multi-view loss in `LOSS_REGISTRY`) and
causal `LeNEPA` (spread-only temporal regularizers).
"""
from __future__ import annotations

import inspect
from typing import Any

import torch
from torch import nn

from configs.pretrain import Config
from data.ptbxl import PTBXL_LEADS
from models import NEPA, LeJEPA
from models.modules import ProjectorMLP

try:
  from losses import LOSS_REGISTRY, build_loss
except ImportError as exc:
  raise ImportError(
    "Install stable-ssl-losses and remove any stale top-level losses package"
  ) from exc


SPHERICAL = ('spherical_log_sigreg', 'spherical_log_swd')
SPREAD_ONLY_TEMPORAL = ('sigreg', 'visreg', *SPHERICAL)
PTBXL_CHANNELS: tuple[str, ...] = PTBXL_LEADS


class TemporalSpread(nn.Module):
  """[Adapted] Regularize each series over time, without aligning layers or series.

  Group the input and output layers as two slots per series. With lamb=1 the
  registry's view agreement term vanishes. Share sketch directions across series
  as in native SIGReg. Spherical variants call only the single-group spread
  kernel to avoid same-position agreement. Prediction stays in NEPA.forward.
  """

  def __init__(self, name: str, num_slices: int = 256):
    super().__init__()
    self.name = name.strip().lower()
    if self.name in SPHERICAL:
      self.criterion = build_loss(self.name, p=0.5, log_eps=0.01, num_slices=num_slices)
      if not hasattr(self.criterion, 'spread'):
        raise ImportError('Update stable-ssl-losses to a revision with spread() support')
    elif self.name in ('sigreg', 'visreg'):
      self.criterion = build_loss(self.name, lamb=1.0, num_slices=num_slices)
    else:
      raise ValueError('Temporal spread requires sigreg or visreg, Euclidean or spherical')

  def forward(self, tokens: torch.Tensor) -> torch.Tensor:
    if tokens.ndim != 3 or tokens.size(0) % 2 or tokens.size(0) < 2:
      raise ValueError('Expected two stacked layers [2*B,T,D]')
    if self.name in SPHERICAL:
      # Each row is a single layer of a single recording. Reduce time first.
      with torch.amp.autocast(device_type=tokens.device.type, enabled=False):
        r = torch.vmap(self.criterion.spread, randomness='same')(tokens.float())
        return self.criterion.p * (r + self.criterion.log_eps).log().mean()
    by_series = tokens.unflatten(0, (2, -1)).transpose(0, 1)
    reg = torch.vmap(self.criterion, randomness='same')(by_series).mean()
    # Stable SIGReg multiplies the discrepancy by its sample count, here T.
    return reg / tokens.size(1) if self.name == 'sigreg' else reg


def _build_registered_view_loss(
    loss_name: str,
    *,
    n_global: int,
    num_slices: int,
    loss_kwargs: dict[str, Any] | None = None,
) -> nn.Module:
  """Instantiate any registered multi-view loss, forwarding only accepted kwargs."""
  key = loss_name.strip().lower()
  if key not in LOSS_REGISTRY:
    valid = ', '.join(sorted(LOSS_REGISTRY))
    raise ValueError(f'Unknown stable-ssl-losses objective {loss_name!r}. Valid: {valid}')
  entry = LOSS_REGISTRY[key]
  params = inspect.signature(entry).parameters
  kwargs: dict[str, Any] = dict(loss_kwargs or {})
  if 'n_global' in params and 'n_global' not in kwargs:
    kwargs['n_global'] = int(n_global)
  if 'num_slices' in params and 'num_slices' not in kwargs:
    kwargs['num_slices'] = int(num_slices)
  return build_loss(key, **kwargs)


def _build_head(projector: str, *, dim: int, hidden_dim: int, out_dim: int, causal: bool) -> nn.Module:
  """Build projector head (`ln_mlp`, `bn_mlp`, or `identity`), guarding causal LeNEPA."""
  if projector == 'identity':
    return nn.Identity()
  if projector == 'ln_mlp':
    return ProjectorMLP(dim, [hidden_dim, out_dim], norm_layer=nn.LayerNorm)
  if projector == 'bn_mlp':
    if causal:
      raise ValueError(
        'projector="bn_mlp" is forbidden for causal LeNEPA because BatchNorm over '
        '[B*T, D] mixes future and past patches; use "ln_mlp" or "identity".'
      )
    return ProjectorMLP(dim, [hidden_dim, out_dim], norm_layer=nn.BatchNorm1d)
  raise ValueError(f'projector must be "ln_mlp", "bn_mlp", or "identity", got {projector!r}')


def build_model(
    recipe: str,
    loss_name: str,
    *,
    length: int = 512,
    dim: int = 256,
    depth: int = 8,
    batch_size: int = 256,
    steps: int = 5000,
    temporal_weight: float | None = None,
    num_slices: int = 256,
    prediction: str = 'mse',
    channels: tuple[str, ...] = ('x',),
    patch_size: int = 8,
    sampling_frequency: int = 1,
    num_heads: int = 4,
    num_views: int = 2,
    num_views_global: int = 1,
    projector: str = 'ln_mlp',
    proj_dim: int = 64,
    proj_hidden_dim: int | None = None,
    learning_rate: float = 2e-4,
    final_learning_rate: float = 2e-4,
    learning_rate_warmup_steps: int = 0,
    weight_decay: float = 0.01,
    loss_kwargs: dict[str, Any] | None = None,
) -> LeJEPA | NEPA:
  """Build a fresh single- or multi-channel `LeJEPA` / `LeNEPA` model with `stable-ssl-losses`.

  Default arguments preserve exact P0 single-channel parity (`channels=('x',)`, `length=512`,
  `patch_size=8`, `dim=256`, `depth=8`, `projector='ln_mlp'`).
  """
  if recipe not in ('lejepa', 'lenepa'):
    raise ValueError('Expected lejepa or lenepa')
  loss_key = loss_name.strip().lower()
  if not channels or len(channels) < 1:
    raise ValueError('channels must be a non-empty tuple of channel names')
  if patch_size < 1 or length < 2 * patch_size or length % patch_size != 0:
    raise ValueError(
      f'Need length >= 2 * patch_size divisible by patch_size; '
      f'got length={length}, patch_size={patch_size}')
  if batch_size < 2 or num_slices < 1:
    raise ValueError('Need batch_size >= 2 and positive num_slices')
  if dim % num_heads != 0:
    raise ValueError(f'dim={dim} must be divisible by num_heads={num_heads}')

  causal = recipe == 'lenepa'
  if causal and loss_kwargs:
    raise ValueError(
      'loss_kwargs is not supported for causal LeNEPA TemporalSpread; '
      'configure temporal_weight, num_slices, and prediction directly.'
    )
  spherical_time = causal and loss_key in SPHERICAL
  if prediction != 'mse' and (prediction != 'spherical' or not spherical_time):
    raise ValueError('Spherical prediction requires LeNEPA with spherical spread')
  if spherical_time and temporal_weight not in (None, 1.0):
    raise ValueError('Spherical spread already includes p, keep temporal_weight=1')
  if temporal_weight is None:
    temporal_weight = 1.0 if spherical_time else 2.5

  eff_num_views_global = int(
    loss_kwargs['n_global']
    if (not causal and loss_kwargs and 'n_global' in loss_kwargs)
    else num_views_global
  )
  hidden_dim = int(proj_hidden_dim) if proj_hidden_dim is not None else dim * 2
  use_proj = projector != 'identity'
  cfg = Config(
    sampling_frequency=sampling_frequency, channels=tuple(channels), channel_size=length,
    patch_size=patch_size, min_block_size=2, min_keep_ratio=0.3, max_keep_ratio=0.6,
    min_keep_ratio_global=0.7, max_keep_ratio_global=0.9, datasets={},
    dim=dim, depth=depth, num_heads=num_heads, pred_dim=dim, pred_depth=0, pred_num_heads=num_heads,
    mlp_ratio=4., qkv_bias=True, dropout=0., attn_dropout=0., num_registers=0,
    bias=True, norm_eps=1e-6, layer_scale_eps=0., use_rope=True, rope_base=10000,
    use_swiglu=True, use_qk_norm=True, qk_norm_eps=1e-6, pos_embed_type='none',
    steps=steps, batch_size=batch_size, encoder_momentum=0., final_encoder_momentum=0.,
    learning_rate=learning_rate, final_learning_rate=final_learning_rate,
    learning_rate_warmup_steps=learning_rate_warmup_steps,
    weight_decay=weight_decay, final_weight_decay=weight_decay,
    opt_betas=(0.9, 0.99), opt_eps=1e-6,
    gradient_clip=1., gradient_accumulation_steps=1, checkpoint_interval=500,
    use_nepa=causal, use_lejepa=not causal, ema_encoder=False, use_mean_pooling=True,
    num_views=num_views, num_views_global=eff_num_views_global,
    loss_scale_inv=0., loss_scale_sigreg=0.,
    nepa_stability='sigreg' if causal else None, nepa_loss_type=prediction,
    nepa_target_uses_pos_embed=False, nepa_sigreg_scale=None,
    nepa_sigreg_scale_time=temporal_weight if causal else None,
    nepa_sigreg_time_layers=(0, depth) if causal else None,
    use_projector=use_proj, proj_dim=proj_dim if use_proj else dim,
    proj_hidden_dim=hidden_dim, proj_num_layers=1)

  if causal:
    model: LeJEPA | NEPA = NEPA(cfg, temporal_loss=TemporalSpread(loss_key, num_slices))
  else:
    criterion = _build_registered_view_loss(
      loss_key,
      n_global=cfg.num_views_global,
      num_slices=num_slices,
      loss_kwargs=loss_kwargs,
    )
    model = LeJEPA(cfg, view_loss=criterion)

  model.proj = _build_head(
    projector, dim=dim, hidden_dim=hidden_dim, out_dim=proj_dim, causal=causal)
  return model


def build_ecg_model(
    recipe: str,
    loss_name: str,
    *,
    length: int = 1248,
    patch_size: int = 16,
    sampling_frequency: int = 125,
    dim: int = 384,
    depth: int = 8,
    num_heads: int = 6,
    batch_size: int = 256,
    steps: int = 5000,
    num_views: int = 4,
    num_views_global: int = 4,
    projector: str = 'identity',
    proj_dim: int = 64,
    proj_hidden_dim: int | None = None,
    learning_rate: float = 3e-4,
    final_learning_rate: float = 1e-6,
    learning_rate_warmup_steps: int = 250,
    weight_decay: float = 0.01,
    temporal_weight: float | None = None,
    num_slices: int = 256,
    prediction: str = 'mse',
    loss_kwargs: dict[str, Any] | None = None,
) -> LeJEPA | NEPA:
  """Convenience preset for 12-lead ECG (`PTB-XL`, 125 Hz, 9.984 s = 1,248 samples, 78 patches)."""
  return build_model(
    recipe,
    loss_name,
    length=length,
    dim=dim,
    depth=depth,
    batch_size=batch_size,
    steps=steps,
    temporal_weight=temporal_weight,
    num_slices=num_slices,
    prediction=prediction,
    channels=PTBXL_CHANNELS,
    patch_size=patch_size,
    sampling_frequency=sampling_frequency,
    num_heads=num_heads,
    num_views=num_views,
    num_views_global=num_views_global,
    projector=projector,
    proj_dim=proj_dim,
    proj_hidden_dim=proj_hidden_dim,
    learning_rate=learning_rate,
    final_learning_rate=final_learning_rate,
    learning_rate_warmup_steps=learning_rate_warmup_steps,
    weight_decay=weight_decay,
    loss_kwargs=loss_kwargs,
  )


@torch.no_grad()
def extract_pre_ln_patch_spikes(
    model: LeJEPA | NEPA,
    x: torch.Tensor,
    *,
    layers: tuple[int, ...] | None = None,
    threshold: float = 3.0,
) -> dict[str, dict[str, float | int]]:
  """Measure pre-LayerNorm patch-norm outlier ratios (`mean/p99/max` of `max/p50`, `>threshold`)."""
  depth = int(model.config.depth)
  target_layers = tuple(layers) if layers is not None else tuple(
    k for k in (2, 4, 6, depth) if 1 <= k <= depth
  )
  was_training = model.training
  model.eval()
  try:
    if isinstance(model, LeJEPA):
      vit_layers, _ = model.encoder.forward_vit_layers(x)
    elif isinstance(model, NEPA):
      vit_layers, _ = model.encoder(x)
    else:
      raise TypeError(f'Expected LeJEPA or NEPA, got {type(model).__name__}')

    stats: dict[str, dict[str, float | int]] = {}
    for layer_idx in target_layers:
      # Explicitly disable final/intermediate output norm to measure true pre-LN token norms.
      tokens = vit_layers.patch_tokens(layer_idx, apply_norm=False).float()  # [B, N, D]
      norms = tokens.norm(dim=-1)  # [B, N]
      p50 = norms.median(dim=-1).values.clamp_min(1e-12)
      ratios = norms.max(dim=-1).values / p50
      stats[f'L{layer_idx}'] = {
        'mean_max_over_p50': float(ratios.mean().item()),
        'p99_max_over_p50': float(torch.quantile(ratios, 0.99).item()),
        'max_max_over_p50': float(ratios.max().item()),
        'gt_threshold_count': int((ratios > threshold).sum().item()),
        'gt_threshold_frac': float((ratios > threshold).float().mean().item()),
      }
    return stats
  finally:
    if was_training:
      model.train()


if __name__ == '__main__':
  for recipe in ('lenepa', 'lejepa'):
    model = build_model(recipe, 'sigreg', length=64, dim=32, depth=2, batch_size=8)
    loss = model(torch.randn(8, 1, 64))['loss']
    loss.backward()
    print(recipe, float(loss.detach()))

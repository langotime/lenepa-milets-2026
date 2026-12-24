"""Optional [Adapted] example using https://github.com/langotime/stable-ssl-losses.

Only this module imports the external registry. The paper entry point is independent.
"""
import torch
from torch import nn

from configs.pretrain import Config
from models import NEPA, LeJEPA
from models.modules import ProjectorMLP

try:
  from losses import build_loss
except ImportError as exc:
  raise ImportError("Install stable-ssl-losses and remove any stale top-level losses package") from exc


SPHERICAL = ('spherical_log_sigreg', 'spherical_log_swd')


class TemporalSpread(nn.Module):
  """[Adapted] Regularize each series over time, without aligning layers or series.

  Group the input and output layers as two slots per series. With lamb=1 the
  registry's view agreement term vanishes. Share sketch directions across series
  as in native SIGReg. Spherical variants call only the single-group spread
  kernel to avoid same-position agreement. Prediction stays in NEPA.forward.
  """

  def __init__(self, name: str, num_slices: int = 256):
    super().__init__()
    self.name = name
    if name in SPHERICAL:
      self.criterion = build_loss(name, p=0.5, log_eps=0.01, num_slices=num_slices)
      if not hasattr(self.criterion, 'spread'):
        raise ImportError('Update stable-ssl-losses to a revision with spread() support')
    elif name in ('sigreg', 'visreg'):
      self.criterion = build_loss(name, lamb=1.0, num_slices=num_slices)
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


def build_model(recipe: str, loss_name: str, *, length: int = 512, dim: int = 256,
                depth: int = 8, batch_size: int = 256, steps: int = 5000,
                temporal_weight: float | None = None, num_slices: int = 256,
                prediction: str = 'mse') -> LeJEPA | NEPA:
  """Build a fresh single-channel model with a token-local hidden LayerNorm."""
  if recipe not in ('lejepa', 'lenepa'):
    raise ValueError('Expected lejepa or lenepa')
  if length < 64 or length % 8 or batch_size < 2 or num_slices < 1:
    raise ValueError('Need length >=64 divisible by 8, batch >=2 and positive slice count')
  causal = recipe == 'lenepa'
  spherical_time = causal and loss_name in SPHERICAL
  if prediction != 'mse' and (prediction != 'spherical' or not spherical_time):
    raise ValueError('Spherical prediction requires LeNEPA with spherical spread')
  if spherical_time and temporal_weight not in (None, 1.0):
    raise ValueError('Spherical spread already includes p, keep temporal_weight=1')
  if temporal_weight is None:
    temporal_weight = 1.0 if spherical_time else 2.5
  cfg = Config(
    sampling_frequency=1, channels=('x',), channel_size=length, patch_size=8,
    min_block_size=2, min_keep_ratio=0.3, max_keep_ratio=0.6,
    min_keep_ratio_global=0.7, max_keep_ratio_global=0.9, datasets={},
    dim=dim, depth=depth, num_heads=4, pred_dim=dim, pred_depth=0, pred_num_heads=4,
    mlp_ratio=4., qkv_bias=True, dropout=0., attn_dropout=0., num_registers=0,
    bias=True, norm_eps=1e-6, layer_scale_eps=0., use_rope=True, rope_base=10000,
    use_swiglu=True, use_qk_norm=True, qk_norm_eps=1e-6, pos_embed_type='none',
    steps=steps, batch_size=batch_size, encoder_momentum=0., final_encoder_momentum=0.,
    learning_rate=2e-4, final_learning_rate=2e-4, learning_rate_warmup_steps=0,
    weight_decay=0.01, final_weight_decay=0.01, opt_betas=(0.9, 0.99), opt_eps=1e-6,
    gradient_clip=1., gradient_accumulation_steps=1, checkpoint_interval=500,
    use_nepa=causal, use_lejepa=not causal, ema_encoder=False, use_mean_pooling=True,
    num_views=2, num_views_global=1, loss_scale_inv=0., loss_scale_sigreg=0.,
    nepa_stability='sigreg' if causal else None, nepa_loss_type=prediction,
    nepa_target_uses_pos_embed=False, nepa_sigreg_scale=None,
    nepa_sigreg_scale_time=temporal_weight if causal else None,
    nepa_sigreg_time_layers=(0, depth) if causal else None,
    use_projector=True, proj_dim=64, proj_hidden_dim=dim*2, proj_num_layers=1)
  if causal:
    model = NEPA(cfg, temporal_loss=TemporalSpread(loss_name, num_slices))
  else:
    # Only objectives supporting a global-only center can reuse this view contract.
    if loss_name not in ('sigreg', 'visreg', 'spherical_log_sigreg', 'spherical_log_swd'):
      raise ValueError('Unsupported global/local view loss')
    criterion = build_loss(loss_name, n_global=cfg.num_views_global, num_slices=num_slices)
    model = LeJEPA(cfg, view_loss=criterion)
  model.proj = ProjectorMLP(dim, [cfg.proj_hidden_dim, cfg.proj_dim], norm_layer=nn.LayerNorm)
  return model


if __name__ == '__main__':
  for recipe in ('lenepa', 'lejepa'):
    model = build_model(recipe, 'sigreg', length=64, dim=32, depth=2, batch_size=8)
    loss = model(torch.randn(8, 1, 64))['loss']
    loss.backward()
    print(recipe, float(loss.detach()))

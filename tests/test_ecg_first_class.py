"""Model-layer CPU unit, RoPE-timing, causality, and stable-ssl-losses ECG tests."""
from __future__ import annotations

import inspect

import numpy as np
import pytest
import torch

from data.ptbxl import decimate_ecg_causal
from models.JEPA import sample_contiguous_positions, sample_multiscale_positions

losses_pkg = pytest.importorskip('losses')
from models.stable_ssl import (
  build_ecg_model,
  build_model,
  extract_pre_ln_patch_spikes,
)


def test_rope_preserves_original_patch_timestamps():
  """Contiguous vs spread patches with literally identical values must differ under RoPE."""
  torch.manual_seed(0)
  model = build_ecg_model(
    'lejepa', 'mmse_lw', length=1248, patch_size=16, dim=32, depth=2, num_heads=4,
    batch_size=4, projector='identity',
  )
  model.eval()
  torch.manual_seed(7)
  pattern = torch.randn(2, 12, 10, 16)
  contig_idx = torch.arange(10, dtype=torch.long)
  spread_idx = torch.tensor([0, 6, 12, 18, 24, 30, 36, 42, 48, 54], dtype=torch.long)

  # Build two independent waveforms so gathered visible patches are bit-for-bit equal.
  x_c = torch.zeros(2, 12, 1248)
  x_s = torch.zeros(2, 12, 1248)
  x_c.view(2, 12, 78, 16)[:, :, contig_idx, :] = pattern
  x_s.view(2, 12, 78, 16)[:, :, spread_idx, :] = pattern

  pos_c = contig_idx.view(1, 1, 10).expand(1, 2, 10)
  pos_s = spread_idx.view(1, 1, 10).expand(1, 2, 10)
  g_c = model.gather_visible(x_c, pos_c[0], patch_size=16)
  g_s = model.gather_visible(x_s, pos_s[0], patch_size=16)
  assert torch.equal(g_c, g_s)

  with torch.no_grad():
    h_c, _ = model.visible_views(x_c, pos_c, norm_mode='none')
    h_s, _ = model.visible_views(x_s, pos_s, norm_mode='none')
    # Also verify legacy _get_view_embeddings preserves RoPE timestamps.
    emb_c = model._get_view_embeddings(x_c, pos_c[0], 1, False)[0]
    emb_s = model._get_view_embeddings(x_s, pos_s[0], 1, False)[0]
  assert not torch.allclose(h_c, h_s, atol=1e-4), 'RoPE timestamps were collapsed in visible_views!'
  assert not torch.allclose(emb_c, emb_s, atol=1e-4), 'RoPE timestamps were collapsed in _get_view_embeddings!'


@pytest.mark.parametrize('norm_mode', ['none', 'visible_shape_only'])
def test_hidden_patches_have_zero_leakage_into_visible_views(norm_mode: str):
  """Perturbing hidden patches by +1e4 must cause exact 0.0 change in visible embeddings."""
  torch.manual_seed(1)
  model = build_ecg_model(
    'lejepa', 'mmse_lw', length=256, patch_size=16, dim=32, depth=2, num_heads=4,
    batch_size=4, projector='ln_mlp',
  )
  model.eval()
  x = torch.randn(4, 12, 256)
  pos = torch.tensor([[[0, 1, 2, 3], [2, 3, 4, 5], [4, 5, 6, 7], [10, 11, 12, 13]]], dtype=torch.long)
  x_mut = x.clone()
  patches_mut = x_mut.view(4, 12, 16, 16)
  for b in range(4):
    kept = set(pos[0, b].tolist())
    for p in range(16):
      if p not in kept:
        patches_mut[b, :, p, :] += 1e4

  with torch.no_grad():
    h1, z1 = model.visible_views(x, pos, norm_mode=norm_mode)
    h2, z2 = model.visible_views(x_mut, pos, norm_mode=norm_mode)
  torch.testing.assert_close(h1, h2, rtol=0.0, atol=0.0)
  torch.testing.assert_close(z1, z2, rtol=0.0, atol=0.0)


def test_contiguous_and_multiscale_samplers_are_deterministic_and_contiguous():
  rng1 = np.random.default_rng(123)
  rng2 = np.random.default_rng(123)
  p1 = sample_contiguous_positions(8, 4, 78, 32, 48, rng=rng1)
  p2 = sample_contiguous_positions(8, 4, 78, 32, 48, rng=rng2)
  assert torch.equal(p1, p2)
  assert p1.shape[:2] == (4, 8) and 32 <= p1.shape[2] <= 48
  assert torch.all(p1[:, :, 1:] - p1[:, :, :-1] == 1)

  g_pos, l_pos = sample_multiscale_positions(8, 78, n_global=2, n_local=4, rng=rng1)
  assert g_pos.shape[:2] == (2, 8) and l_pos.shape[:2] == (4, 8)
  assert torch.all(g_pos[:, :, 1:] - g_pos[:, :, :-1] == 1)
  assert torch.all(l_pos[:, :, 1:] - l_pos[:, :, :-1] == 1)


@pytest.mark.parametrize(
  'loss_name,loss_kwargs,projector',
  [
    ('mmse_lw', {'shrink': True}, 'ln_mlp'),
    ('mmse_lw', {'shrink': True}, 'identity'),
    ('sigreg', {'lamb': 0.02, 'num_slices': 16}, 'ln_mlp'),
    ('sigreg', {'lamb': 0.02, 'num_slices': 16}, 'identity'),
    ('visreg', {'num_slices': 16}, 'bn_mlp'),
    ('shared_gaussianization', {'center_views': True, 'num_slices': 16}, 'ln_mlp'),
    ('split_camr', {'split_ratio': 0.5, 'diversity': 'jamr'}, 'identity'),
    ('split_camr', {'split_ratio': 1.0, 'diversity': 'jamr'}, 'identity'),
    ('split_camr', {'split_ratio': 0.5, 'diversity': 'xview_cos'}, 'identity'),
    ('xfit_reliability', {'weighting': 'sg'}, 'identity'),
    ('xfit_reliability', {'weighting': 'rank'}, 'identity'),
    ('dual_spectral_camr', {}, 'identity'),
    ('split_soft_nsr', {'split_ratio': 0.25, 'rank_normalize': True}, 'identity'),
    ('split_ai_camr', {'split_ratio': 0.5, 'pair_radii': True, 'rank_normalize': True}, 'identity'),
  ],
)
def test_ecg_lejepa_all_registered_losses_and_fp32_proj(loss_name, loss_kwargs, projector):
  if loss_name not in losses_pkg.LOSS_REGISTRY:
    pytest.skip(f'{loss_name} not in installed stable-ssl-losses')
  entry = losses_pkg.LOSS_REGISTRY[loss_name]
  sig = inspect.signature(entry).parameters
  filtered_kwargs = {k: v for k, v in loss_kwargs.items() if k in sig}

  torch.manual_seed(42)
  model = build_ecg_model(
    'lejepa',
    loss_name,
    length=256,
    patch_size=16,
    dim=32,
    depth=2,
    num_heads=4,
    batch_size=8,
    num_views=4,
    num_views_global=4,
    projector=projector,
    proj_dim=16,
    num_slices=16,
    loss_kwargs=filtered_kwargs,
  )
  x = torch.randn(8, 12, 256)
  rng = np.random.default_rng(7)
  pos = sample_contiguous_positions(8, 4, 16, 6, 10, rng=rng)
  with torch.amp.autocast(device_type='cpu', dtype=torch.bfloat16):
    h, z = model.visible_views(x, pos, norm_mode='none')
    assert h.dtype == torch.float32 and z.dtype == torch.float32
    out = model(x, positions=pos, norm_mode='none', return_metrics=True)
  assert torch.isfinite(out['loss'])
  out['loss'].backward()
  assert torch.isfinite(model.encoder.patch_embed.proj.weight.grad).all()


def test_ecg_lejepa_multiscale_rlm_lead_mask_and_nglobal_guard():
  torch.manual_seed(5)
  model = build_ecg_model(
    'lejepa', 'sigreg', length=256, patch_size=16, dim=32, depth=2, num_heads=4,
    batch_size=6, num_views=4, num_views_global=2, projector='identity', num_slices=16,
  )
  x = torch.randn(6, 12, 256)
  rng = np.random.default_rng(9)
  g_pos, l_pos = sample_multiscale_positions(6, 16, n_global=2, n_local=4, rng=rng)
  lead_mask = torch.ones(6, 6, 12, dtype=torch.bool)
  lead_mask[2:, :, :3] = False  # drop first 3 leads on local views
  h, z = model.visible_views(x, l_pos, global_positions=g_pos, norm_mode='none', lead_mask=lead_mask)
  assert h.shape == (6, 6, 32) and z.shape == (6, 6, 32)
  out = model(x, positions=l_pos, global_positions=g_pos, norm_mode='none', lead_mask=lead_mask)
  assert torch.isfinite(out['loss'])

  # Mismatched global_positions count vs view_loss.n_global must raise ValueError
  g_bad, _ = sample_multiscale_positions(6, 16, n_global=3, n_local=4, rng=rng)
  with pytest.raises(ValueError, match='global_positions'):
    model(x, positions=l_pos, global_positions=g_bad, norm_mode='none')

  bad_mask = lead_mask.clone()
  bad_mask[0, 0, :] = False
  with pytest.raises(ValueError, match='at least one channel'):
    model.visible_views(x, l_pos, global_positions=g_pos, norm_mode='none', lead_mask=bad_mask)


def test_return_representation_encodes_full_unmasked_window():
  torch.manual_seed(19)
  model = build_ecg_model(
    'lejepa', 'mmse_lw', length=256, patch_size=16, dim=32, depth=2, num_heads=4,
    batch_size=4, projector='identity',
  )
  model.eval()
  x = torch.randn(4, 12, 256)
  rng = np.random.default_rng(11)
  pos = sample_contiguous_positions(4, 4, 16, 4, 6, rng=rng)
  out, rep = model(x, positions=pos, norm_mode='none', return_representation=True)
  assert torch.isfinite(out['loss'])
  with torch.no_grad():
    full_rep = model.encoder(x)[:, 1:].float().mean(dim=1)
    h, _ = model.visible_views(x, pos, norm_mode='none')
  torch.testing.assert_close(rep, full_rep, rtol=1e-5, atol=1e-5)
  assert not torch.allclose(rep, h[0], atol=1e-3)


def test_legacy_p0_bf16_parity_and_homogeneous_multiview_isolation():
  torch.manual_seed(11)
  p0_model = build_model('lejepa', 'sigreg', length=512, dim=32, depth=2, num_slices=16)
  x = torch.randn(4, 1, 512)
  pos = torch.randint(0, 64, (2, 4, 20))
  with torch.amp.autocast(device_type='cpu', dtype=torch.bfloat16):
    h, z = p0_model.visible_views(x, pos)
  assert h.shape == (3, 4, 32) and z.shape == (3, 4, 64)
  assert z.dtype == torch.bfloat16  # legacy P0 autocast parity preserved

  # Homogeneous 2-view single-channel with num_views_global=2 must NOT hit legacy P0 shortcut
  homog_model = build_model(
    'lejepa', 'mmse_lw', length=512, dim=32, depth=2, num_views=2, num_views_global=2,
  )
  with torch.amp.autocast(device_type='cpu', dtype=torch.bfloat16):
    h2, z2 = homog_model.visible_views(x, pos)
  assert h2.shape == (2, 4, 32) and z2.shape == (2, 4, 64)
  assert z2.dtype == torch.float32


def test_implicit_forward_and_builder_validation_guards():
  model = build_ecg_model(
    'lejepa', 'mmse_lw', length=256, patch_size=16, dim=32, depth=2, num_heads=4,
    batch_size=4, projector='identity',
  )
  x = torch.randn(4, 12, 256)
  with pytest.raises(ValueError, match='require explicit positions'):
    model(x, return_metrics=True)
  with pytest.raises(ValueError, match='require explicit positions'):
    model(x, lead_mask=torch.ones(4, 4, 12, dtype=torch.bool))
  with pytest.raises(ValueError, match='require explicit positions'):
    model(x, norm_mode='none')

  with pytest.raises(ValueError, match=r'length >= 2 \* patch_size'):
    build_ecg_model('lejepa', 'mmse_lw', length=16, patch_size=16, dim=32, depth=2, num_heads=4)
  with pytest.raises(ValueError, match='forbidden for causal LeNEPA'):
    build_ecg_model('lenepa', 'sigreg', projector='bn_mlp', dim=32, depth=2, num_heads=4)
  with pytest.raises(ValueError, match='not supported for causal LeNEPA'):
    build_ecg_model('lenepa', 'sigreg', loss_kwargs={'lamb': 0.5}, dim=32, depth=2, num_heads=4)

  synced = build_ecg_model(
    'lejepa', 'sigreg', length=256, patch_size=16, dim=32, depth=2, num_heads=4,
    num_views=4, num_views_global=4, loss_kwargs={'n_global': 2, 'num_slices': 16},
  )
  assert synced.config.num_views_global == 2


@pytest.mark.parametrize('loss_name', ['sigreg', 'spherical_log_swd'])
def test_ecg_causal_lenepa_and_decimation_have_zero_future_leakage(loss_name: str):
  """Mutating future 500 Hz samples on any lead causes 0.0 drift in past decimated & LeNEPA tokens."""
  rng = np.random.default_rng(42)
  raw_500 = rng.standard_normal((2, 12, 5000)).astype(np.float32)
  raw_mut = raw_500.copy()
  raw_mut[:, :, 640:] += 50.0

  dec1 = decimate_ecg_causal(raw_500, src_fs=500, dst_fs=125)
  dec2 = decimate_ecg_causal(raw_mut, src_fs=500, dst_fs=125)
  assert dec1.shape == (2, 12, 1248)
  np.testing.assert_array_equal(dec1[:, :, :160], dec2[:, :, :160])

  torch.manual_seed(3)
  model = build_ecg_model(
    'lenepa', loss_name, length=1248, patch_size=16, dim=32, depth=2, num_heads=4,
    batch_size=2, projector='ln_mlp', proj_dim=16, num_slices=16,
  )
  model.eval()
  with torch.no_grad():
    t1 = model.encoder(torch.from_numpy(dec1))[0].patch_tokens(2)
    t2 = model.encoder(torch.from_numpy(dec2))[0].patch_tokens(2)
  torch.testing.assert_close(t1[:, :10], t2[:, :10], rtol=0.0, atol=0.0)

  model.train()
  out = model(torch.from_numpy(dec1))
  assert torch.isfinite(out['loss'])
  out['loss'].backward()
  assert torch.isfinite(model.encoder.patch_embed.proj.weight.grad).all()


@pytest.mark.parametrize('recipe', ['lejepa', 'lenepa'])
def test_extract_pre_ln_patch_spikes_reads_pre_ln_and_detects_100x_spike(recipe: str):
  """Verify pre-LN spike diagnostic uses apply_norm=False and catches a 100x patch spike at L=depth."""
  torch.manual_seed(21)
  model = build_ecg_model(
    recipe, 'sigreg', length=256, patch_size=16, dim=32, depth=2, num_heads=4,
    batch_size=4, projector='identity', num_slices=16,
  )
  model.eval()
  x = torch.randn(4, 12, 256)
  # Inject a 100x residual spike on the LAST patch token into the final block output (before final LN).
  # Using index -1 targets a patch token for both LeJEPA (which prepends CLS at 0) and LeNEPA (no CLS).
  def _inject_spike(_module, _inp, out):
    out = out.clone()
    out[:, -1, :] *= 100.0
    return out

  handle = model.encoder.blocks[-1].register_forward_hook(_inject_spike)
  try:
    stats = extract_pre_ln_patch_spikes(model, x, layers=(1, 2))
    with torch.no_grad():
      vit_layers, _ = (
        model.encoder.forward_vit_layers(x) if recipe == 'lejepa' else model.encoder(x)
      )
      pre_ln_l2 = vit_layers.patch_tokens(2, apply_norm=False).float()
      post_ln_l2 = vit_layers.patch_tokens(2, apply_norm=True).float()
  finally:
    handle.remove()

  assert set(stats.keys()) == {'L1', 'L2'}
  pre_norms = pre_ln_l2.norm(dim=-1)
  expected_ratio = float((pre_norms.max(dim=-1).values / pre_norms.median(dim=-1).values).mean().item())
  post_norms = post_ln_l2.norm(dim=-1)
  post_ratio = float((post_norms.max(dim=-1).values / post_norms.median(dim=-1).values).mean().item())

  # Post-LN flattens norms to ~1.0 while pre-LN catches the 100x spike!
  assert post_ratio < 2.0
  assert stats['L2']['mean_max_over_p50'] > 10.0
  assert stats['L2']['gt_threshold_count'] == 4
  assert abs(stats['L2']['mean_max_over_p50'] - expected_ratio) < 1e-5

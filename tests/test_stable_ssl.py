"""Optional integration checks. Run with stable-ssl-losses installed."""
import numpy as np
import pytest
import torch

pytest.importorskip("losses")
from models import SIGReg
from models.stable_ssl import TemporalSpread, build_model


def test_temporal_sigreg_native_value_and_gradient():
  x = torch.randn(8, 13, 7, requires_grad=True)
  torch.manual_seed(12)
  expected = SIGReg()(x)
  torch.manual_seed(12)
  actual = TemporalSpread('sigreg')(x)
  torch.testing.assert_close(actual, expected)
  torch.testing.assert_close(torch.autograd.grad(actual, x)[0], torch.autograd.grad(expected, x)[0])


@pytest.mark.parametrize('name', ['sigreg', 'visreg'])
def test_lenepa_causal_and_additive(name):
  model = build_model('lenepa', name, length=64, dim=32, depth=2, num_slices=16)
  x = torch.randn(4, 1, 64)
  y = x.clone()
  y[:, :, 32:] += 10
  def encode(z):
    return model.proj(model.encoder(z)[0].patch_tokens(2))
  torch.testing.assert_close(encode(x)[:, :4], encode(y)[:, :4])
  loss = model(x)
  torch.testing.assert_close(loss['loss'], loss['loss_nepa'] + 2.5 * loss['loss_temporal'])
  loss['loss'].backward()
  assert torch.isfinite(model.encoder.patch_embed.proj.weight.grad).all()


@pytest.mark.parametrize('name', ['sigreg', 'visreg', 'spherical_log_sigreg', 'spherical_log_swd'])
def test_global_first_and_no_extra_loss(name):
  model = build_model('lejepa', name, length=64, dim=32, depth=2, num_slices=16)
  x = torch.randn(4, 1, 64)
  expected = model.proj(model.encoder(x)[:, 1:].mean(1))
  seen = []
  model.view_loss.register_forward_pre_hook(lambda _, args: seen.append(args[0]))
  np.random.seed(42)
  torch.manual_seed(10)
  actual = model(x)['loss']
  torch.testing.assert_close(seen[0][0], expected)
  assert seen[0].shape == (3, 4, 64)
  torch.manual_seed(10)
  torch.testing.assert_close(actual, model.view_loss(seen[0]))
  actual.backward()
  assert torch.isfinite(model.encoder.patch_embed.proj.weight.grad).all()


def test_reject_multiview_objective_in_temporal_slot():
  with pytest.raises(ValueError, match='requires sigreg or visreg'):
    TemporalSpread('mmse_lw')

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


@pytest.mark.parametrize('name', ['spherical_log_sigreg', 'spherical_log_swd'])
def test_temporal_log_before_average_per_series_and_layer(name):
  rows = torch.randn(6, 12, 8, requires_grad=True)
  with torch.no_grad():
    rows[0] = rows[0, 0].clone()
  spread = TemporalSpread(name, num_slices=32)
  torch.manual_seed(9)
  actual = spread(rows)
  # Reuse directions and calculate each row independently, with no layer agreement.
  values = torch.stack([spread.criterion.spread(row, generator=torch.Generator().manual_seed(9))
                        for row in rows])
  expected = 0.5 * (values + 0.01).log().mean()
  torch.testing.assert_close(actual, expected)
  assert not torch.isclose(actual, 0.5 * (values.mean() + 0.01).log())
  torch.testing.assert_close(torch.autograd.grad(actual, rows)[0], torch.autograd.grad(expected, rows)[0])


@pytest.mark.parametrize('name', ['spherical_log_sigreg', 'spherical_log_swd'])
def test_matched_predictions(name):
  x = torch.randn(4, 1, 64)
  results = []
  for prediction in ('mse', 'spherical'):
    torch.manual_seed(13)
    model = build_model('lenepa', name, prediction=prediction, length=64, dim=32,
                        depth=2, num_slices=32)
    pairs = []
    model.temporal_loss.register_forward_pre_hook(lambda _, args, captured=pairs: captured.append(args[0]))
    result = model(x)
    target, pred = pairs[0].chunk(2)
    pred, target = pred[:, :-1], target[:, 1:]
    if prediction == 'mse':
      expected = (pred-target).square().mean()
    else:
      cosine = torch.nn.functional.cosine_similarity(pred, target, dim=-1)
      expected = -((1 + cosine.mean()) / 2).log()
    torch.testing.assert_close(result['loss_nepa'], expected)
    torch.testing.assert_close(result['loss'], expected + result['loss_temporal'])
    result['loss'].backward()
    assert torch.isfinite(model.encoder.patch_embed.proj.weight.grad).all()
    results.append((pairs[0], result['loss_temporal']))
  torch.testing.assert_close(results[0], results[1], rtol=0, atol=0)


def test_spherical_prediction_shift_aggregate_gradients_and_extremes():
  from models.NEPA import nepa_loss
  pred = torch.tensor([[[1., 0.], [1., 0.], [0., 1.]]], requires_grad=True)
  target = torch.tensor([[[0., 1.], [1., 0.], [0., 1.]]], requires_grad=True)
  loss, patches = nepa_loss(target, pred, loss_type='spherical', return_patch_loss=True)
  torch.testing.assert_close(loss, -torch.tensor(0.75).log())
  assert not torch.isclose(loss, patches.mean())
  loss.backward()
  assert pred.grad[:, -1].count_nonzero() == target.grad[:, 0].count_nonzero() == 0
  assert pred.grad.norm() > 0 and target.grad.norm() > 0
  for sign in (0., -1.):
    p = torch.ones(2, 4, 8, requires_grad=True)
    z = torch.full_like(p, sign, requires_grad=True)
    value, _ = nepa_loss(z, p, loss_type='spherical')
    value.backward()
    assert torch.isfinite(value) and torch.isfinite(p.grad).all() and torch.isfinite(z.grad).all()

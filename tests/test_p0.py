"""Integration contracts for the optional registry benchmark."""

import numpy as np
import pytest
import torch

pytest.importorskip("losses")
from lenepa_pilot.p0.protocol import Streams, create, frozen, masks


def test_visible_and_frozen():
    m = create(
        {"name": "sigreg", "kwargs": {"n_global": 1, "num_slices": 16}, "seed": 42},
        "cpu",
        True,
    )
    x = torch.randn(8, 1, 512, dtype=torch.float64)
    pos = masks(np.random.default_rng(23), 8)
    x[:1] = 3 + 1e-9 * x[:1]
    slots = torch.zeros(8, 64, dtype=torch.bool).scatter_(1, pos[0], True)
    hidden = ~slots.repeat_interleave(8, 1)[:, None]
    a = m.normalize_visible(x, pos[0])
    for value in [1e30, float("nan")]:
        b = m.normalize_visible(x.masked_fill(hidden, value), pos[0])
        torch.testing.assert_close(a, b, rtol=0, atol=0)
        torch.testing.assert_close(
            m.encoder(a, rope_positions=pos[0]),
            m.encoder(b, rope_positions=pos[0]),
            rtol=0,
            atol=0,
        )
    assert not torch.allclose(m.encoder(a, rope_positions=pos[0]), m.encoder(a))
    out, h = m(x, positions=pos, return_representation=True)
    torch.testing.assert_close(h, frozen(m.eval(), x)["L2"])
    back, proj = m.visible_views(x, pos)
    for i in range(2):
        local = m.normalize_visible(x, pos[i])
        t = m.encoder(local, rope_positions=pos[i])
        torch.testing.assert_close(back[i + 1], t[:, 1:].mean(1))
    torch.testing.assert_close(m.proj(back), proj)
    assert proj.shape == (3, 8, 64)
    out["loss"].backward()
    assert m.encoder.patch_embed.proj.weight.grad.norm() > 0


def test_matched_exposure():
    def take(c, steps):
        s = Streams({"seed": 42, "counts": c}, [273, 514, 287])
        return [
            np.concatenate(seq) for seq in zip(*(s.batch(i)[0] for i in range(steps)))
        ]

    mix = take([80, 48, 128], 10)
    syn = take([160, 96, 0], 5)
    real = take([0, 0, 256], 5)
    for x, y in zip(mix, [syn[0], syn[1], real[2]]):
        np.testing.assert_array_equal(x, y)


def test_patch_rotation_matches_full_grid():
    from models.modules import RotaryEmbedding

    layer = RotaryEmbedding(16)
    q = torch.randn(8, 4, 65, 16)
    pos = masks(np.random.default_rng(71), 8)[0]

    def select(x):
        idx = torch.cat([torch.zeros(8, 1, dtype=torch.long), pos + 1], dim=1)
        return x.gather(2, idx[:, None, :, None].expand(-1, 4, -1, 16))

    full, _ = layer.apply(q, q, prefix_len=1)
    local, _ = layer.apply(select(q), select(q), prefix_len=1, positions=pos)
    torch.testing.assert_close(local, select(full))
    torch.testing.assert_close(local[:, :, 0], q[:, :, 0])

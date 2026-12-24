"""Fixed development diagnostics. No random draws from the loss stream."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from models.JEPA import LeJEPA

from lenepa_pilot.p0.protocol import frozen, masks


def geometry(v: torch.Tensor) -> dict:
    h = v[0].float()
    c = h - h.mean(0)

    def spectrum(t):
        a = torch.linalg.svdvals(t)
        p = a / a.sum().clamp_min(1e-20)
        return a, float(
            (-(p * p.clamp_min(1e-20).log()).sum()).exp()
        ) if a.sum() > 0 else 0.0

    a, r = spectrum(c)
    power = a.square()
    w = power / power.sum().clamp_min(1e-20)

    def similarity(x, y):
        return float(F.cosine_similarity(x.float(), y.float()).mean())

    return {
        "rank": r,
        "uncentered": spectrum(h)[1],
        "pr": float(1 / w.square().sum()) if w.sum() > 0 else 0.0,
        "top": float(w[0]),
        "var": float(c.square().mean()),
        "std_below_1e-5": float((c.std(0) < 1e-5).float().mean()),
        "norm": float(h.norm(dim=1).mean()),
        "global_local": similarity(v[0].repeat(2, 1), v[1:].flatten(0, 1)),
        "global_shuffle": similarity(v[0], v[1].roll(1, 0)),
        "local_local": similarity(v[1], v[2]),
        "local_shuffle": similarity(v[1], v[2].roll(1, 0)),
    }


@torch.no_grad()
def diagnostic(model: LeJEPA, dev: tuple) -> dict:
    was = model.training
    model.eval()
    x, y, n = dev
    pos = masks(np.random.default_rng(6007), len(x)).to(x.device)
    h, v = model.visible_views(x, pos)
    layers, _ = model.encoder.forward_vit_layers(model.normalize_visible(x))
    t = layers.patch_tokens(model.config.depth, apply_norm=False).float()
    norms = t.norm(dim=2)
    out = {
        "backbone": geometry(h),
        "projector": geometry(v),
        "token_var": float(t.var(1).mean()),
        "max_median": float(norms.max() / norms.median().clamp_min(1e-12)),
    }
    for name, features in [("backbone", h[0]), ("projector", v[0])]:
        f = F.normalize(features.float(), dim=1)
        pred = y[:n][(f[n:] @ f[:n].T).argmax(1)]
        out[name]["dev_nn"] = float((pred == y[n:]).float().mean())
    model.train(was)
    return out


@torch.no_grad()
def view_check(
    model: LeJEPA, x: torch.Tensor, idx: torch.Tensor | None, blocks: int = 15
) -> dict:
    """Report spike visibility and spectra under zero filling at original timestamps."""
    b = len(x)
    rng = np.random.default_rng(678 + blocks)
    pos = masks(rng, b, blocks).to(x.device)
    keep = torch.zeros(2, b, 64, device=x.device, dtype=torch.bool).scatter_(
        2, pos, True
    )
    h, v = model.visible_views(x, pos)
    torch.testing.assert_close(h[0], frozen(model, x)[f"L{model.config.depth}"])
    y = model.normalize_visible(x)[:, 0]
    spectrum = abs(torch.fft.rfft(y))[:, 1:]
    visible = model.normalize_visible(x.repeat(2, 1, 1), pos.flatten(0, 1)).view(
        2, b, -1, 8
    )
    restored = (
        torch.zeros(2, b, 64, 8, device=x.device)
        .scatter_(2, pos.unsqueeze(-1).expand_as(visible), visible)
        .flatten(2)
    )
    event = {}
    if idx is not None:
        hit = keep.gather(2, (idx // 8)[None, :, None].expand(2, -1, 1))
        event = {
            "spike_visible": float(hit.float().mean()),
            "either": float(hit.any(0).float().mean()),
            "both": float(hit.all(0).float().mean()),
        }
    spec = abs(torch.fft.rfft(restored))[:, :, 1:]
    return {
        "keep": float(keep.float().mean()),
        "intersection": float((keep[0] & keep[1]).float().mean()),
        "jaccard": float((keep[0] & keep[1]).sum() / (keep[0] | keep[1]).sum()),
        **event,
        "signal_cosine": float(F.cosine_similarity(restored, y[None], dim=2).mean()),
        "spectrum_cosine": float(
            F.cosine_similarity(spec, spectrum[None], dim=2).mean()
        ),
        "peak_shift_bins": float(
            (spec.argmax(2) - spectrum.argmax(1)).abs().float().mean()
        ),
        "backbone": geometry(h),
        "projector": geometry(v),
    }

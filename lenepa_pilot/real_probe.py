"""BOOM internal diagnostic. Never use these checkpoints for official BOOM scores."""

from __future__ import annotations

import numpy as np
import torch
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from lenepa_pilot.data import CorpusWindows
from lenepa_pilot.prepare import prefix_scale


@torch.no_grad()
def boom_probe(
    model: torch.nn.Module, recipe: str, device: str, data: CorpusWindows
) -> dict:
    """Predict signed log of the next 64-point mean in observed context units."""
    fit, test = data.pools["fit"], data.pools["test"]
    rows = np.concatenate([fit, test])
    x = rows[:, :512].copy()
    y = rows[:, 512].astype(np.float64)
    groups = test[:, 513].astype(int)
    keys = np.unique(groups)
    n = len(fit)

    def score(pred: np.ndarray) -> dict:
        errors = abs(pred - y[n:])
        by_query = [float(errors[groups == k].mean()) for k in keys]
        return {"macro_mae": float(np.mean(by_query)), "by_query": by_query}

    def ridge(a: np.ndarray) -> dict:
        probe = make_pipeline(StandardScaler(), Ridge(alpha=10.0))
        probe.fit(a[:n].astype(np.float64), y[:n])
        return score(probe.predict(a[n:].astype(np.float64)))

    model.eval()
    features = [[] for _ in range(model.config.depth + 1)]
    encoded = prefix_scale(x.astype(np.float64))
    for batch in torch.from_numpy(encoded[:, None]).split(64):
        batch = batch.to(device)
        layers, _ = (
            model.encoder(batch)
            if recipe == "lenepa"
            else model.encoder.forward_vit_layers(batch)
        )
        for i, part in enumerate(features):
            part.append(layers.patch_tokens(i).float().mean(1).cpu())
    last = x[n:, -1]
    return {
        "query_ids": keys.tolist(),
        "fit_n": n,
        "test_n": len(test),
        "layers": [ridge(torch.cat(part).numpy()) for part in features],
        "raw": ridge(x),
        "fft": ridge(abs(np.fft.rfft(x))),
        "persistence": score(np.sign(last) * np.log1p(abs(last))),
        "context_mean": score(np.zeros_like(last)),
    }

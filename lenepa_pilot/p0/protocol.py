"""Paired LeJEPA streams, explicit registry recipes and canonical frozen readouts."""

from __future__ import annotations

import hashlib
import inspect
import json
from pathlib import Path

import numpy as np
import torch
from losses import LOSS_REGISTRY, build_loss
from models.JEPA import LeJEPA
from models.stable_ssl import build_model

from lenepa_pilot.p0.pools import SOURCES, sha


def matrix(path: Path) -> list[dict]:
    spec = json.loads(path.read_text())
    assert set(spec["losses"]) == set(LOSS_REGISTRY)
    c = spec["cauker_per_128"]
    assert 0 < c < 128 and c % 2 == 0
    regimes = {
        "mixed": [c, 128 - c, 128],
        "synthetic": [2 * c, 256 - 2 * c, 0],
        "real": [0, 0, 256],
    }
    runs = []
    for seed in spec["seeds"]:
        for name, kwargs in spec["losses"].items():
            params = inspect.signature(LOSS_REGISTRY[name]).bind(**kwargs)
            params.apply_defaults()
            assert ("n_global" in params.arguments) == ("n_global" in kwargs)
            for regime, counts in regimes.items():
                for anchor in (
                    [1, 3]
                    if "n_global" in kwargs and regime == "mixed"
                    else [kwargs.get("n_global")]
                ):
                    args = dict(params.arguments)
                    if anchor:
                        args["n_global"] = anchor
                    runs.append(
                        {
                            "id": f"{seed}-{name}-{regime}"
                            + ("-all" if anchor == 3 else ""),
                            "seed": seed,
                            "name": name,
                            "kwargs": args,
                            "regime": regime,
                            "counts": counts,
                            "steps": spec["steps"],
                            "snapshots": spec["snapshots"],
                            "spec": sha(path),
                        }
                    )
    assert len({c["id"] for c in runs}) == len(runs) == 72 and spec["batch"] == 256
    return runs


def create(cfg: dict, device: str, small: bool = False) -> LeJEPA:
    torch.manual_seed(cfg["seed"])
    model = build_model(
        "lejepa", "sigreg", dim=32 if small else 256, depth=2 if small else 8
    )
    model.view_loss = build_loss(cfg["name"], **cfg["kwargs"])
    torch.manual_seed(10000 + cfg["seed"])
    return model.to(device)


def masks(rng: np.random.Generator, b: int, blocks: int | None = None) -> torch.Tensor:
    """Select 10–19 two-patch blocks per view independently, original positions sorted."""
    k = int(rng.integers(10, 20)) if blocks is None else blocks
    blocks = rng.random((2, b, 32)).argsort(2)[:, :, :k]
    blocks.sort(axis=2)
    return torch.from_numpy((2 * blocks[..., None] + np.arange(2)).reshape(2, b, 2 * k))


class Streams:
    """Source-specific shuffled epochs. Counters reproduce any step including after resume."""

    def __init__(self, cfg: dict, sizes: list[int]):
        self.seed = cfg["seed"]
        self.counts = cfg["counts"]
        self.sizes = sizes
        assert sizes[1] % 2 == 0
        self.cache = {}

    def _rows(self, s: int, n: int, start: int, size: int) -> np.ndarray:
        out = []
        while n:
            epoch, offset = divmod(start, size)
            if s not in self.cache or self.cache[s][0] != epoch:
                self.cache[s] = (
                    epoch,
                    np.random.default_rng([self.seed, 20000, s, epoch]).permutation(
                        size
                    ),
                )
            take = min(n, size - offset)
            out.append(self.cache[s][1][offset : offset + take])
            start += take
            n -= take
        return np.concatenate(out) if out else np.empty(0, dtype=np.int64)

    def batch(self, step: int) -> tuple[list[np.ndarray], torch.Tensor]:
        c, a, b = self.counts
        n = self.sizes[1] // 2
        ids = [
            self._rows(0, c, c * step, self.sizes[0]),
            np.column_stack(
                [
                    self._rows(1, a // 2, a // 2 * step, n),
                    n + self._rows(2, a // 2, a // 2 * step, n),
                ]
            ).ravel(),
            self._rows(3, b, b * step, self.sizes[2]),
        ]
        return ids, masks(
            np.random.default_rng([self.seed, 30000, step]), sum(self.counts)
        )


def fingerprint(*arrays: np.ndarray) -> str:
    h = hashlib.sha256()
    for x in arrays:
        h.update(str(x.shape).encode())
        h.update(x.tobytes())
    return h.hexdigest()


def load_train(root: Path, device: str) -> list[torch.Tensor]:
    manifest = json.loads((root / "train.json").read_text())
    pools = []
    for s in SOURCES:
        path = root / (s + ".npy")
        assert sha(path) == manifest["files"][path.name]
        x = np.load(path)
        assert x.shape[1:] == (512,) and len(x) >= 256 and np.isfinite(x).all()
        pools.append(torch.as_tensor(x[:, None], device=device, dtype=torch.float64))
    return pools


def frozen(model: LeJEPA, x: torch.Tensor) -> dict[str, torch.Tensor]:
    """Use native pre-norm L0 to L7 and canonical post-LN L8."""
    layers, _ = model.encoder.forward_vit_layers(model.normalize_visible(x))
    out = {
        f"L{i}": layers.patch_tokens(i, apply_norm=(i == model.config.depth))
        .float()
        .mean(1)
        for i in range(model.config.depth + 1)
    }
    t = layers.patch_tokens(model.config.depth, apply_norm=True).float()
    out.update(
        last=t[:, -1],
        recent=t[:, -8:].mean(1),
        event=(t - t.mean(1, keepdim=True)).abs().amax(1),
        projection=model.proj(t.mean(1)).float(),
    )
    return out

"""Independent windows for training and frozen synthetic diagnostics."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import torch


def synthetic(
    rng: np.random.Generator, n: int, length: int
) -> tuple[np.ndarray, np.ndarray]:
    """Sample a fresh latent process per row. Labels never enter SSL training."""
    t = np.arange(length) / length
    freq = rng.uniform(1, 7, (n, 1))
    phase = rng.uniform(0, 1, (n, 1))
    angle = 2 * np.pi * (freq * t + phase)
    change = rng.uniform(0.2, 0.8, (n, 1))
    family = rng.integers(4, size=n)
    signal = np.choose(
        family[:, None],
        [
            np.sin(angle),
            np.sign(np.sin(angle)),
            np.sign(t - change),
            np.exp(-0.5 * ((t - change) / 0.035) ** 2),
        ],
    )
    shape = (n, length)
    law = rng.integers(3, size=n)
    noise = np.choose(
        law[:, None],
        [
            rng.standard_normal(shape),
            rng.uniform(-np.sqrt(3), np.sqrt(3), shape),
            rng.standard_t(4, shape) / np.sqrt(2),
        ],
    )
    x = rng.uniform(0.5, 2, (n, 1)) * signal + rng.uniform(0.05, 0.4, (n, 1)) * noise
    return x.astype(np.float32), family


class TrainingWindows:
    """Memory-map optional train-only rows. Draw one contiguous window per sampled row."""

    def __init__(
        self, source: str, path: Path | None, length: int, batch: int, seed: int
    ):
        if source not in ("synthetic", "local", "mixed"):
            raise ValueError("Choose synthetic, local or mixed")
        if (source == "synthetic") != (path is None):
            raise ValueError("Supply --windows exactly for local or mixed training")
        self.length, self.batch, self.seed = length, batch, seed
        self.local_count = {"synthetic": 0, "local": batch, "mixed": batch // 2}[source]
        self.sha256 = None
        if path is not None:
            self.rows = np.load(path, mmap_mode="r", allow_pickle=False)
            if (
                not isinstance(self.rows, np.ndarray)
                or self.rows.ndim != 2
                or self.rows.shape[1] < length
                or len(self.rows) < self.local_count
                or self.rows.dtype.kind not in "fiu"
            ):
                raise ValueError(
                    "Expected numeric training .npy [rows >= local batch, samples >= length]"
                )
            with path.open("rb") as f:
                digest = hashlib.sha256()
                for chunk in iter(lambda: f.read(1 << 20), b""):
                    digest.update(chunk)
                self.sha256 = digest.hexdigest()

    def batch_at(self, step: int) -> torch.Tensor:
        rng = np.random.default_rng([self.seed, step, 1])
        n = self.local_count
        x = np.empty((self.batch, self.length), dtype=np.float32)
        if n:
            ids = rng.choice(len(self.rows), n, replace=False)
            starts = rng.integers(self.rows.shape[1] - self.length + 1, size=(n, 1))
            x[:n] = self.rows[ids[:, None], starts + np.arange(self.length)]
        if n < self.batch:
            x[n:], _ = synthetic(rng, self.batch - n, self.length)
        if not np.isfinite(x).all():
            raise ValueError("Training windows must be finite in float32")
        rng.shuffle(x)
        return torch.from_numpy(x[:, None])

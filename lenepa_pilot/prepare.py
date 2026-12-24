"""Prepare a bounded, reproducible training pool and disjoint BOOM probe groups."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from http.client import HTTPException
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import torch
import yaml

CAUKER = "paris-noah/CauKer2M/resolve/5e9dc9e5949c083d7096508b563b79f384ab2d52"
CAUKER_SHA = "76d2290adc8fce12fe52467dc0f3c2c859b04e4754c69021da9388155d20c744"
BOOM = "Datadog/BOOM/resolve/69325b544c45ff0d6c43c7a99c49a6601a01725b"
LENGTH = 512
HORIZON = 64


def sha(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fetch(remote: str, dest: Path) -> Path:
    """Cache complete files only, including across interrupted preparation jobs."""
    if dest.is_file():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".partial")
    for attempt in range(8):
        try:
            with urlopen("https://huggingface.co/datasets/" + remote, timeout=120) as r:
                with tmp.open("wb") as f:
                    shutil.copyfileobj(r, f, 1 << 20)
                if r.headers.get("Content-Length") and tmp.stat().st_size != int(
                    r.headers["Content-Length"]
                ):
                    raise OSError("Incomplete download")
            tmp.replace(dest)
            return dest
        except (OSError, HTTPException) as exc:
            if attempt == 7 or getattr(exc, "errno", None) == 28:
                raise
            time.sleep(60 if getattr(exc, "code", None) == 429 else 2**attempt)


def aiono_batches(seed: int):
    """Use the paper backend with two active components on a 512-sample grid."""
    import aiono
    from omegaconf import OmegaConf

    from data.backend_aiono import build_aiono_backend
    from models.stable_ssl import build_model

    root = Path(__file__).resolve().parents[1]
    cfg = yaml.safe_load(
        (
            root / "configs/pretrain/dataset/aiono_basic_components_balanced.yaml"
        ).read_text()
    )
    params = cfg["aiono"]
    params.update(train_seed=seed, dense_probe={"enabled": False})
    params["basic_components"]["num_enabled"] = 2
    base = build_model("lenepa", "sigreg", length=LENGTH, dim=32, depth=2).config
    config = replace(
        base,
        sampling_frequency=500,
        datasets={"aiono": 1.0},
        data_backend="aiono",
        probe_source="aiono",
        aiono=params,
    )
    bundle = build_aiono_backend(
        cfg=OmegaConf.create(cfg),
        config=config,
        device=torch.device("cpu"),
        using_cuda=False,
    )
    source = Path(aiono.__file__).parent
    digest = hashlib.sha256()
    for f in sorted(source.rglob("*.py")):
        digest.update(str(f.relative_to(source)).encode())
        digest.update(f.read_bytes())
    return (x[:, 0].numpy() for x, _ in bundle.train_iterator), digest.hexdigest()


def cauker_batches(path: Path, seed: int):
    import pyarrow.parquet as pq

    parquet = pq.ParquetFile(path)
    order = np.random.default_rng(seed).permutation(parquet.num_row_groups).tolist()
    for batch in parquet.iter_batches(
        batch_size=2048, columns=["data"], row_groups=order
    ):
        x = np.asarray(batch.column(0).to_pylist())
        if x.shape[1:] != (1, LENGTH):
            raise ValueError(f"Unexpected CauKer shape {x.shape}")
        yield x[:, 0]


def prefix_scale(x: np.ndarray) -> np.ndarray:
    """Normalize each 8-sample token using only that token and earlier ones."""
    shifted = x - x[:, :1]
    blocks = shifted.reshape(len(x), LENGTH // 8, 8)
    count = np.arange(8, LENGTH + 1, 8)
    avg = blocks.sum(2).cumsum(1) / count
    var = (blocks**2).sum(2).cumsum(1) / count - avg**2
    scale = np.sqrt(np.maximum(var, 0))
    centered = blocks - avg[:, :, None]
    z = np.divide(
        centered,
        scale[:, :, None],
        out=np.zeros_like(centered),
        where=scale[:, :, None] > 1e-10,
    )
    return z.reshape(x.shape).astype("f4")


def normalized(
    rows: np.ndarray, stats: Counter, seen: set
) -> tuple[np.ndarray, np.ndarray]:
    """Only the observed context determines centering and scale."""
    rows = np.asarray(rows, dtype=np.float64)
    stats["candidates"] += len(rows)
    finite = np.isfinite(rows).all(1)
    stats["nonfinite"] += int((~finite).sum())
    rows = rows[finite]
    ctx = rows[:, :LENGTH]
    mean = ctx.mean(1, keepdims=True)
    scale = ctx.std(1, keepdims=True)
    ok = np.isfinite(scale[:, 0]) & (scale[:, 0] > 1e-10)
    stats["flat"] += int((~ok).sum())
    x = ((ctx[ok] - mean[ok]) / scale[ok]).astype("f4")
    y = (rows[ok, LENGTH:] - mean[ok]) / scale[ok]
    keep = []
    for i, row in enumerate(x):
        key = hashlib.sha256(row.tobytes()).digest()
        if key not in seen:
            seen.add(key)
            keep.append(i)
    stats["duplicate"] += len(x) - len(keep)
    keep = np.asarray(keep, dtype=np.intp)
    # The fingerprint is never passed to the network. For the held-out
    # forecasting diagnostic the complete observed context is available.
    if rows.shape[1] == LENGTH:
        return prefix_scale(ctx[ok][keep]), y[keep]
    return x[keep], y[keep]


def boom_rows(
    path: Path,
    probe: bool,
    rng: np.random.Generator,
    series: set,
    seen: set,
    stats: Counter,
) -> np.ndarray:
    """One BOOM query, flat [T] or nested [C,T]. Never concatenate variates."""
    import pyarrow as pa

    width = LENGTH + HORIZON if probe else LENGTH
    limit = 32 if probe else 512
    windows = []
    for item in pa.ipc.open_stream(str(path)).read_all()["target"]:
        if not item.is_valid:
            continue
        values = item.values
        channels = values if pa.types.is_list(values.type) else [item]
        if len(channels) > 128:
            stats["unsampled_channels"] += len(channels) - 128
            channels = [
                channels[int(i)] for i in rng.choice(len(channels), 128, replace=False)
            ]
        for channel in channels:
            if not channel.is_valid:
                continue
            x = channel.values.to_numpy(zero_copy_only=False).astype("f8")
            key = hashlib.sha256(x.tobytes()).digest()
            if key in series:
                stats["duplicate_series"] += 1
                continue
            series.add(key)
            if len(x) < width:
                stats["short"] += 1
                continue
            stride = width if probe else 128
            starts = np.arange(0, len(x) - width + 1, stride)
            for s in rng.permutation(starts)[:128]:
                windows.append(x[s : s + width])
    x, future = normalized(np.asarray(windows).reshape(-1, width), stats, seen)
    if probe:
        delta = future.mean(1)
        target = np.sign(delta) * np.log1p(abs(delta))
        x = np.column_stack([x, target]).astype("f4")
    return x[rng.permutation(len(x))[:limit]]


def prepare(cache: Path, out: Path, seed: int, queries: int, count: int) -> None:
    if queries < 8 or count < 256:
        raise ValueError(
            "Need at least 8 queries and 256 synthetic windows per generator"
        )
    out.mkdir(parents=True, exist_ok=False)
    cache = cache / (CAUKER.split("/")[-1] + "-" + BOOM.split("/")[-1])
    cache.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    manifest = {
        "seed": seed,
        "cauker": CAUKER,
        "boom": BOOM,
        "groups": {},
        "files": {},
        "stats": {},
    }
    taxonomy = json.loads(
        fetch(BOOM + "/dataset_taxonomy.json", cache / "taxonomy.json").read_text()
    )
    groups = rng.permutation(sorted(taxonomy))[:queries].tolist()
    if len(groups) != queries:
        raise ValueError("Insufficient BOOM groups")

    def download(group: str) -> Path:
        return fetch(
            f"{BOOM}/{group}/data-00000-of-00001.arrow", cache / f"{group}.arrow"
        )

    def save(name: str, data: np.ndarray) -> None:
        if not len(data) or not np.isfinite(data).all():
            raise ValueError(f"Empty or invalid {name}")
        path = out / (name + ".npy")
        np.save(path, data)
        manifest["files"][name] = {"sha256": sha(path), "rows": len(data)}
        print(name, data.shape, flush=True)

    seen, series = set(), set()
    with ThreadPoolExecutor(max_workers=5) as pool:
        parquet = pool.submit(
            fetch, CAUKER + "/CauKer2M.parquet", cache / "CauKer2M.parquet"
        )
        files = []
        for path in pool.map(download, groups):
            files.append(path)
            if len(files) % 32 == 0:
                print("BOOM queries downloaded", len(files), flush=True)
        path = parquet.result()
    batches, manifest["aiono_sha256"] = aiono_batches(seed)
    if sha(path) != CAUKER_SHA:
        raise ValueError("Invalid CauKer parquet checksum")
    for name, source in [("cauker", cauker_batches(path, seed)), ("aiono", batches)]:
        parts, n, stats = [], 0, Counter()
        for batch in source:
            x, _ = normalized(batch, stats, seen)
            parts.append(x)
            n += len(x)
            if n >= count:
                break
            if stats["candidates"] > count * 10:
                raise ValueError(f"Too few usable {name} windows")
        if n < count:
            raise ValueError(f"Insufficient {name} data")
        manifest["stats"][name] = dict(stats)
        save(name, np.concatenate(parts)[:count])

    k = queries // 8
    for name, ids in [
        ("boom", range(queries - 2 * k)),
        ("fit", range(queries - 2 * k, queries - k)),
        ("test", range(queries - k, queries)),
    ]:
        parts = []
        for i in ids:
            stats = Counter()
            rows = boom_rows(files[i], name != "boom", rng, series, seen, stats)
            manifest["groups"][groups[i]] = dict(
                split=name, index=i, kept=len(rows), **stats
            )
            if len(rows):
                if name != "boom":
                    rows = np.column_stack([rows, np.full(len(rows), i, dtype="f4")])
                parts.append(rows)
        save(name, np.concatenate(parts))

    (out / "manifest.json").write_text(json.dumps(manifest, sort_keys=True, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--queries", type=int, default=384)
    parser.add_argument("--count", type=int, default=65536)
    prepare(**vars(parser.parse_args()))

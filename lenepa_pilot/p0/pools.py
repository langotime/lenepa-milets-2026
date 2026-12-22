"""Prepare raw, pretraining-only pools. The historical prefix-normalized arrays are unsuitable."""

from __future__ import annotations

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
import yaml
from data.backend_aiono import build_aiono_backend
from models.stable_ssl import build_model
from omegaconf import OmegaConf

from lenepa_pilot.prepare import BOOM, CAUKER, CAUKER_SHA, fetch, sha

ROOT = Path(__file__).resolve().parents[2]
RECIPE = ROOT / "configs/pretrain/dataset/aiono_basic_components_balanced.yaml"
SOURCES = ("cauker", "aiono", "boom")


def generate(k: int, seed: int, batches: int) -> dict[str, np.ndarray]:
    """Independent generator stream, with exact latent metadata from Aionoscope."""
    cfg = yaml.safe_load(RECIPE.read_text())
    a = cfg["aiono"]
    a.update(train_seed=seed, offline_probe_train_batches=batches)
    a["basic_components"]["num_enabled"] = k
    base = build_model("lejepa", "sigreg", dim=32, depth=2).config
    config = replace(
        base,
        sampling_frequency=500,
        datasets={"aiono": 1.0},
        data_backend="aiono",
        probe_source="aiono",
        aiono=a,
        offline_probe_sources=("aiono",),
        offline_probe_eval_interval=1,
        offline_probe_batch_size=256,
    )
    bundle = build_aiono_backend(
        cfg=OmegaConf.create(cfg),
        config=config,
        device=torch.device("cpu"),
        using_cuda=False,
    )
    x, y, d = (
        torch.cat(rows).numpy() for rows in zip(*bundle.offline_probe_train_loader)
    )
    assert x.shape == (256 * batches, 1, 512) and (y.sum(1) == k).all()
    assert bundle.offline_dense_probe_target_names[0] == "spike_time_frac"
    assert np.nanmin(d[:, 0]) >= 0 and np.nanmax(d[:, 0]) <= 1
    return {
        "x": x[:, 0].astype("f8"),
        "enabled": y,
        "params": d,
        "names": np.array(bundle.offline_dense_probe_target_names),
        "keys": np.array(bundle.offline_probe_class_names),
    }


def z(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    return (
        (x - x.mean(1, keepdims=True)) / np.maximum(x.std(1, keepdims=True), 1e-12)
    ).astype("f4")


def unique(
    x: np.ndarray, seen: set, limit: int, stats: dict | None = None
) -> np.ndarray:
    """Deduplicate by observed shape, before any subsampling for the audit."""
    idx = np.flatnonzero(np.isfinite(x).all(1))
    ctx = x[idx, :512].astype("f8")
    idx = idx[
        (np.ptp(ctx, axis=1) > 0)
        & (ctx.std(1) > np.maximum(1e-10, 1e-12 * abs(ctx).max(1)))
    ]
    keep = []
    local = set()
    if stats is not None:
        stats["supplied"] = stats.get("supplied", 0) + len(x)
        stats["invalid"] = stats.get("invalid", 0) + len(x) - len(idx)
    for i, row in zip(idx, z(x[idx, :512])):
        h = hashlib.sha256(row.tobytes()).digest()
        if stats is not None:
            stats["compared"] = stats.get("compared", 0) + 1
            kind = (
                "within_batch" if h in local else ("prior" if h in seen else "unique")
            )
            stats[kind] = stats.get(kind, 0) + 1
            local.add(h)
        if h not in seen:
            seen.add(h)
            keep.append(i)
            if len(keep) == limit:
                break
    return np.asarray(keep, dtype=int)


def boom_file(cache: Path, key: str) -> Path:
    return fetch(f"{BOOM}/{key}/data-00000-of-00001.arrow", cache / f"{key}.arrow")


def windows(
    path: Path,
    rng: np.random.Generator,
    series: set,
    seen: set,
    width: int,
    cap: int,
    stats: dict | None = None,
) -> tuple[np.ndarray, list]:
    """Use at most 128 channels per query item. Keep series and interval provenance."""
    import pyarrow as pa

    rows, ids = [], []
    table = pa.ipc.open_stream(str(path)).read_all()
    for j, item in enumerate(table["target"]):
        if not item.is_valid:
            continue
        channels = item.values if pa.types.is_nested(item.values.type) else [item]
        for c in rng.permutation(len(channels))[:128]:
            channel = channels[int(c)]
            if not channel.is_valid:
                continue
            a = channel.values.to_numpy(zero_copy_only=False).astype("f8")
            h = hashlib.sha256(a.tobytes()).hexdigest()
            if h in series or len(a) < width:
                continue
            series.add(h)
            starts = rng.permutation(np.arange(0, len(a) - width + 1, width))[:128]
            for start in starts:
                rows.append(a[start : start + width])
                ids.append(
                    [
                        path.stem,
                        j,
                        int(c),
                        int(start),
                        h,
                        *[str(table[col][j]) for col in ("item_id", "start", "freq")],
                    ]
                )
    order = rng.permutation(len(rows))
    x = np.asarray(rows).reshape(-1, width)[order]
    use = unique(x, seen, cap, stats)
    return x[use], [ids[order[i]] for i in use]


def cauker(
    path: Path, split: str, count: int, seen: set, stats: dict | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Reserve contiguous regions by row before reading examples. No graph IDs assumed."""
    import pyarrow.parquet as pq

    f = pq.ParquetFile(path)
    group_columns = [
        col
        for col in f.schema_arrow.names
        if any(t in col.lower() for t in ("graph", "seed", "process", "family"))
    ]
    if group_columns:
        raise ValueError(f"Group split required: {group_columns}")
    n = f.metadata.num_rows
    i = ("train", "fit", "dev", "test").index(split)
    lo, hi = [0, n * 7 // 10, n * 8 // 10, n * 9 // 10, n][i : i + 2]
    rng = np.random.default_rng(66824 + i)
    candidate = np.sort(
        lo + 4096 + rng.choice(hi - lo - 8192, count + count // 4, replace=False)
    )
    parts = []
    start = 0
    for batch in f.iter_batches(batch_size=8192, columns=["data"]):
        end = start + len(batch)
        idx = candidate[
            np.searchsorted(candidate, start) : np.searchsorted(candidate, end)
        ]
        if len(idx):
            parts.append(
                np.asarray(batch.column(0).take(idx - start).to_pylist())[:, 0]
            )
        start = end
        if end > candidate[-1]:
            break
    x = np.concatenate(parts)
    assert x.shape == (len(candidate), 512)
    order = rng.permutation(len(x))
    # Probe rows reserve the last 64 samples. Never use future values for shape filtering.
    screen = x if split == "train" else x[:, :448]
    use = order[unique(screen[order], seen, count, stats)]
    if len(use) != count:
        raise ValueError("Insufficient CauKer rows")
    return x[use], candidate[use]


def generator_sha() -> str:
    import aiono

    root = Path(aiono.__file__).parent
    digest = hashlib.sha256()
    for f in sorted(root.rglob("*.py")):
        digest.update(str(f.relative_to(root)).encode())
        digest.update(f.read_bytes())
    return digest.hexdigest()


def prepare(cache: Path, out: Path, pilot: Path) -> None:
    import pyarrow.parquet as pq

    cache.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    old = json.loads(pilot.read_text())
    assert set(old["files"]) == {"boom", "fit", "test", "aiono", "cauker"}
    assert generator_sha() == old["aiono_sha256"]
    assert old["boom"] == BOOM and old["cauker"] == CAUKER
    keys = sorted(k for k, v in old["groups"].items() if v["split"] == "boom")
    assert len(keys) == 288
    seed = 66821
    rng = np.random.default_rng(seed)
    seen, series = set(), set()
    for part in ("fit", "test"):
        archive = pilot.with_name(part + ".npy")
        assert sha(archive) == old["files"][part]["sha256"]
        seen.update(
            hashlib.sha256(row.tobytes()).digest() for row in np.load(archive)[:, :512]
        )
    stats = {s: {} for s in ("cauker", "boom", "2", "4")}
    meta = {
        "screening": stats,
        "boom": BOOM,
        "cauker": CAUKER,
        "row_fractions": [0, 0.7, 0.8, 0.9, 1],
        "guard": 4096,
        "seed": seed,
        "pilot": sha(pilot),
        "aiono": sha(RECIPE),
        "generator": generator_sha(),
        "queries": keys,
        "files": {},
        "arrows": {},
    }
    with ThreadPoolExecutor(5) as pool:
        task = pool.submit(
            fetch, CAUKER + "/CauKer2M.parquet", cache / "CauKer2M.parquet"
        )
        arrows = pool.map(lambda k: boom_file(cache, k), keys)
        parts, ids = [], []
        for i, path in enumerate(arrows):
            meta["arrows"][path.stem] = sha(path)
            x, idx = windows(path, rng, series, seen, 512, 512, stats["boom"])
            parts.append(x)
            ids.extend(idx)
            if i % 24 == 0:
                print(i, len(ids), flush=True)
        np.save(out / "boom.npy", np.concatenate(parts))
        (out / "boom.json").write_text(json.dumps(ids))
        path = task.result()
    assert sha(path) == CAUKER_SHA
    meta.update(parquet=sha(path), schema=str(pq.ParquetFile(path).schema))
    x, idx = cauker(path, "train", 65536, seen, stats["cauker"])
    np.save(out / "cauker.npy", x)
    np.save(out / "rows.npy", idx)
    parts = []
    for k in (2, 4):
        a = generate(k, seed + k, 160)
        assert not np.array_equal(a["x"][:512], generate(k, seed + 100 + k, 2)["x"])
        keep = unique(a["x"], seen, 32768, stats[str(k)])
        assert len(keep) == 32768
        np.savez(
            out / f"a{k}.npz",
            rows=keep,
            **{
                n: v[keep] if n in ("x", "enabled", "params") else v
                for n, v in a.items()
            },
        )
        parts.append(a["x"][keep])
    assert not np.array_equal(*parts)
    np.save(out / "aiono.npy", np.concatenate(parts))
    meta["files"] = {
        p.name: sha(p) for p in sorted(out.iterdir()) if p.name != "train.json"
    }
    (out / "train.json").write_text(json.dumps(meta, sort_keys=True, indent=2))
    print(meta["schema"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("cache", "out", "pilot"):
        p.add_argument("--" + key, required=True, type=Path)
    prepare(**vars(p.parse_args()))

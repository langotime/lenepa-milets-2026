"""Prepare immutable task arrays. Split membership is fixed before rendering variants."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.signal import lfilter
from sklearn.model_selection import train_test_split

from lenepa_pilot.p0.pools import (
    RECIPE,
    SOURCES,
    boom_file,
    cauker,
    generate,
    generator_sha,
    windows,
    z,
)
from lenepa_pilot.prepare import BOOM, fetch, sha

UCR = (
    "GunPoint",
    "ItalyPowerDemand",
    "SyntheticControl",
    "Trace",
    "TwoLeadECG",
    "Coffee",
    "BeetleFly",
    "BirdChicken",
    "ECG200",
    "Fish",
    "Plane",
    "SwedishLeaf",
)
PARTS = ("fit", "dev", "test")


def archive(name: str, root: Path) -> tuple[list, dict]:
    file = root / (name + ".zip")
    with ZipFile(file) as f:
        train, test = [np.loadtxt(f.open(f"{name}_{s}.txt")) for s in ("TRAIN", "TEST")]
    classes = np.unique(train[:, 0])
    assert np.isin(test[:, 0], classes).all()
    ids = np.arange(len(train))
    fit, dev = train_test_split(
        ids,
        test_size=max(len(classes), round(len(train) * 0.2)),
        random_state=704,
        stratify=train[:, 0],
    )
    parts = []
    for a, rows in ((train, fit), (train, dev), (test, np.arange(len(test)))):
        x = a[rows, 1:]
        t = np.linspace(0, x.shape[1] - 1, 512)
        x = np.stack([np.interp(t, np.arange(len(row)), row) for row in x])
        parts.append((x, np.searchsorted(classes, a[rows, 0]), rows))
    return parts, {
        "sha256": sha(file),
        "length": train.shape[1] - 1,
        "labels": classes.tolist(),
    }


def corrupt(x: np.ndarray, rng: np.random.Generator) -> dict[str, np.ndarray]:
    """Different corruptions share the same latent series. RMS ratios are exact."""
    gauss = rng.normal(size=x.shape)
    noise = {
        "normal": gauss,
        "uniform": rng.uniform(-1, 1, x.shape),
        "student3": rng.standard_t(3, x.shape),
        "ar": lfilter([1], [1, -0.88], gauss),
        "hetero": gauss * np.linspace(0.05, 2, 512),
        "impulse": gauss * (rng.random(x.shape) < 0.025),
    }
    empty = ~noise["impulse"].any(axis=1)
    noise["impulse"][empty, 0] = 1.0
    return {
        f"{name}_{snr}": z(x) + z(n) * 10 ** (-snr / 20)
        for name, n in noise.items()
        for snr in (10, 0)
    }


def latent(i: int) -> dict:
    """Three active components. Component count absent in pretraining."""
    a = generate(3, 97130 + i, 128)
    x, y, p = a["x"], a["enabled"], a["params"]
    keys = a["keys"].tolist()
    names = a["names"].tolist()
    rng = np.random.default_rng(7820 + i)
    # Assign distinct latent rows to tasks. Restrict parameter probes to an enabled factor.
    eligible = x.std(1) > 1e-10
    # Assign non-overlapping candidate pools before selecting any factors or ranges.
    pools = np.array_split(rng.permutation(len(x)), 6)

    def subset(j):
        return eligible & np.isin(np.arange(len(x)), pools[j])

    available = subset(0)

    def take(mask, n):
        ids = rng.choice(np.flatnonzero(available & mask), n, False)
        available[ids] = False
        return ids

    out = {}
    n = (768, 256, 512)[i]
    for key, name in [
        ("sine", "sine_frequency_hz"),
        ("linear_trend", "linear_trend_slope"),
        ("spike", "spike_time_frac"),
    ]:
        v = p[:, names.index(name)]
        valid = np.isfinite(v) & y[:, keys.index(key)].astype(bool)
        available = subset(["sine", "linear_trend", "spike"].index(key))
        ix = take(valid, n)
        if key == "sine":
            # Separate extrapolation task below. Keep IID frequencies here.
            available = subset(3)
            extra = take(valid & ((v > 170) if i == 2 else (v <= 170)), n // 2)
            out["extrapolate"] = (x[extra], v[extra], extra)
        out[name] = (x[ix], v[ix], ix)
        if key == "linear_trend":
            out["relative_slope"] = (x[ix], v[ix] / x[ix].std(1), ix)
    available = subset(4)
    spike = y[:, keys.index("spike")].astype(bool)
    nrare = (1536, 512, 1024)[i]
    ix = rng.permutation(
        np.r_[take(spike, nrare // 16), take(~spike, nrare - nrare // 16)]
    )
    out["rare"] = (x[ix], spike[ix].astype(int), ix)
    # Balanced binary sine detection in three-component backgrounds.
    available = subset(5)
    sine = y[:, keys.index("sine")].astype(bool)
    ix = rng.permutation(np.r_[take(sine, n // 2), take(~sine, n // 2)])
    out["balanced"] = (x[ix], sine[ix].astype(int), ix)
    for name, arr in corrupt(x[ix], rng).items():
        out["noise_" + name] = (arr, sine[ix].astype(int), ix)
    return out


def neighbors(x: np.ndarray, bank: np.ndarray) -> np.ndarray:
    """Exhaustive zero-lag shape correlation search in bounded memory."""
    best = []
    for i in range(0, len(x), 256):
        q = z(x[i : i + 256])
        top = np.full(len(q), -1.0)
        for j in range(0, len(bank), 8192):
            top = np.maximum(top, (q @ bank[j : j + 8192].T).max(1) / 512)
        best.append(top)
    return np.concatenate(best)


def prepare_tasks(train: Path, cache: Path, pilot: Path, ucr: Path, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    old = json.loads((pilot / "manifest.json").read_text())
    manifest = json.loads((train / "train.json").read_text())
    assert generator_sha() == manifest["generator"] and sha(RECIPE) == manifest["aiono"]
    assert sha(pilot / "manifest.json") == manifest["pilot"]
    assert sha(cache / "CauKer2M.parquet") == manifest["parquet"]
    for name, digest in manifest["files"].items():
        assert sha(train / name) == digest
    rng = np.random.default_rng(17287)
    taxonomy = fetch(BOOM + "/dataset_taxonomy.json", cache / "taxonomy.json")
    keys = rng.permutation(
        sorted(set(json.loads(taxonomy.read_text())) - set(old["groups"]))
    )[:240]
    assert len(keys) == 240
    queries = np.split(keys, [120, 160])
    seen = set()
    series = {row[4] for row in json.loads((train / "boom.json").read_text())}
    bank = np.concatenate([z(np.load(train / f"{s}.npy")) for s in SOURCES])
    for part in ("fit", "test"):
        assert sha(pilot / f"{part}.npy") == old["files"][part]["sha256"]
    prior = [np.load(pilot / f"{s}.npy") for s in ("fit", "test")]
    prior_meta = np.vstack(prior)
    hist_groups = prior_meta[:, 513].astype(int)
    assert not set(hist_groups[: len(prior[0])]) & set(hist_groups[len(prior[0]) :])
    result = {
        "train": sha(train / "train.json"),
        "taxonomy": sha(taxonomy),
        "tasks": {},
        "arrows": {},
        "ucr": {},
    }

    def add(name, split, x, y, g, *, source_ids=None):
        key = f"{name}.{split}"
        assert (
            len(x) == len(y) == len(g) and np.isfinite(x).all() and np.isfinite(y).all()
        )
        assert x.shape[1:] == (512,) and (x.std(1) > 0).all()
        obj = {
            "x": x,
            "y": y,
            "group": np.asarray(g),
            "id": np.arange(len(x)) if source_ids is None else source_ids,
        }
        np.savez(out / f"{key}.npz", **obj)
        result["tasks"][key] = {"rows": len(x), "sha256": sha(out / f"{key}.npz")}

    add(
        "history",
        "fit",
        prior[0][:, :512],
        prior[0][:, 512],
        hist_groups[: len(prior[0])],
    )
    add(
        "history",
        "test",
        prior[1][:, :512],
        prior[1][:, 512],
        hist_groups[len(prior[0]) :],
    )
    for key, a in zip(("history.fit", "history.test"), prior):
        ok = neighbors(a[:, :512], bank) < 0.9999
        np.save(out / f"{key}.keep.npy", ok)
        result["tasks"][key].update(
            keep_sha=sha(out / f"{key}.keep.npy"), excluded=int((~ok).sum())
        )
        bank = np.concatenate([bank, z(a[:, :512])])
    t = np.linspace(0, 447, 512)
    external_bank = bank
    ck_bank = z(
        np.stack(
            [
                np.interp(t, np.arange(448), r[:448])
                for r in np.load(train / "cauker.npy")
            ]
        )
    )
    # Generate all independent split assignments before fitting any readout.
    for name in UCR:
        parts, info = archive(name, ucr)
        result["ucr"][name] = info
        for split, (x, y, rows) in zip(PARTS, parts):
            add("ucr_" + name, split, x, y, rows)
    for i, split in enumerate(PARTS):
        print("Preparing", split, flush=True)
        for task, (x, y, idx) in latent(i).items():
            if task.startswith("noise_") and split != "test":
                continue
            add(task, split, x, y, idx)
        x, idx = cauker(cache / "CauKer2M.parquet", split, (1024, 384, 768)[i], seen)
        # Last 64 values are target only. Interpolate the observed 448 to 512.
        t = np.linspace(0, 447, 512)
        context = np.stack([np.interp(t, np.arange(448), row[:448]) for row in x])
        scale = context.std(1)
        valid = (scale > np.maximum(1e-10, 1e-8 * abs(context).max(1))) & np.isfinite(
            x[:, 448:]
        ).all(1)
        result[f"nonfinite_cauker_{split}"] = int(
            (~np.isfinite(x[:, 448:]).all(1)).sum()
        )
        result[f"excluded_cauker_{split}"] = int((~valid).sum())
        y = (x[valid, 448:] - context[valid].mean(1, keepdims=True)) / scale[
            valid, None
        ]
        add(
            "cauker", split, context[valid], y, idx[valid] // 256, source_ids=idx[valid]
        )
        ids, parts = [], []
        with ThreadPoolExecutor(5) as pool:
            for path in pool.map(lambda key: boom_file(cache, key), queries[i]):
                result["arrows"][path.stem] = sha(path)
                x, rows = windows(path, rng, series, seen, 576, 24)
                ids.extend(rows)
                parts.append(x)
        arr = np.concatenate(parts)
        valid = arr[:, :512].std(1) > np.maximum(1e-10, 1e-8 * abs(arr[:, :512]).max(1))
        result[f"flat_boom_{split}"] = int((~valid).sum())
        ids = [row for row, ok in zip(ids, valid) if ok]
        arr = arr[valid]
        x = arr[:, :512]
        y = (arr[:, 512:] - x.mean(1, keepdims=True)) / x.std(1, keepdims=True)
        groups = np.array([row[0] for row in ids])
        add("boom", split, x, y, groups)
        (out / f"boom.{split}.json").write_text(json.dumps(ids))
    # Screen against training, historical contexts and earlier splits.
    # Preserve official UCR rows and report the clean subset separately.
    # Noise rows use the same parent IDs as balanced and inherit its screen.
    for split in PARTS:
        extra = []
        for key, info in result["tasks"].items():
            name, part = key.split(".")
            if part != split or name == "history" or name.startswith("noise_"):
                continue
            with np.load(out / f"{key}.npz") as a:
                x = a["x"]
                corr = neighbors(x, external_bank if name.startswith("ucr_") else bank)
                if name == "cauker":
                    corr = np.maximum(corr, neighbors(x, ck_bank))
                assert np.isfinite(corr).all()
                within = z(x) @ z(x).T / 512
                earlier = np.tril(within >= 0.9999, k=-1).any(1)
                use = (
                    (corr < 0.9999)
                    if name.startswith("ucr_")
                    else (corr < 0.9999) & ~earlier
                )
                info["within"] = int(earlier.sum())
                info.update(
                    near=int((corr > 0.99).sum()),
                    excluded=int((~use).sum()),
                    max_corr=float(corr.max()),
                )
                np.save(out / f"{key}.keep.npy", use)
                info["keep_sha"] = sha(out / f"{key}.keep.npy")
                extra.append(z(x))
                print(key, len(x), info["excluded"], flush=True)
        bank = np.concatenate([bank, *extra])
    (out / "tasks.json").write_text(json.dumps(result, sort_keys=True, indent=2))


if __name__ == "__main__":
    import sys

    prepare_tasks(*map(Path, sys.argv[1:]))

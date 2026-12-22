"""Train-only pool characterization. Distances describe shape, not downstream utility."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.signal import detrend
from scipy.spatial.distance import cdist

from lenepa_pilot.p0.pools import SOURCES, sha, z


def describe(x: np.ndarray) -> dict[str, np.ndarray]:
    y = z(x).astype(float)
    d = np.diff(y)
    spec = abs(np.fft.rfft(y)[:, 1:]) ** 2
    power = spec / spec.sum(1, keepdims=True)
    edges = [0, 1, 2, 4, 8, 16, 32, 64, 128]
    return {
        "stats": np.column_stack(
            [
                np.quantile(y, [0.01, 0.25, 0.5, 0.75, 0.99], axis=1).T,
                (y**3).mean(1),
                np.log((y**4).mean(1)),
                d.std(1),
            ]
        ),
        "spectrum": np.column_stack(
            [
                np.sqrt(np.add.reduceat(power, edges, axis=1)),
                -(power * np.log(power + 1e-20)).sum(1),
                power.max(1),
            ]
        ),
        "acf": np.column_stack(
            [(y[:, k:] * y[:, :-k]).mean(1) for k in (1, 2, 4, 8, 16, 32, 64, 128)]
        ),
        "events": np.column_stack(
            [
                abs(d).max(1),
                abs(y).max(1),
                (abs(y) > 3).mean(1),
                (abs(d) > 2).mean(1),
                (y[:, 1:] * y[:, :-1] < 0).mean(1),
                y.reshape(-1, 16, 32).std(2).std(1),
                abs(y[:, -32:].mean(1) - y[:, :32].mean(1)),
            ]
        ),
    }


def summary(a: np.ndarray) -> list:
    if not len(a):
        return []
    return [float(a.mean()), *np.quantile(a, [0.1, 0.5, 0.9]).tolist()]


def repeats(x: np.ndarray) -> dict:
    def rate(a):
        y = z(a)
        s = y @ y.T / y.shape[1]
        np.fill_diagonal(s, -1)
        best = s.max(1)
        return [float((best > v).mean()) for v in (0.99, 0.999, 0.9999)]

    shifted = z(x[:, 128:]) @ z(x[:, :-128]).T / 384
    np.fill_diagonal(shifted, -1)
    return {
        "shape": rate(x),
        "residual": rate(detrend(z(x))),
        "lag128": float((shifted.max(1) > 0.999).mean()),
        "location": summary(x.mean(1)),
        "scale": summary(x.std(1)),
    }


def audit(root: Path, n: int = 2048, reps: int = 12) -> dict:
    m = json.loads((root / "train.json").read_text())
    for f, h in m["files"].items():
        assert sha(root / f) == h
    data = {s: np.load(root / (s + ".npy")) for s in SOURCES}
    groups = np.array([r[0] for r in json.loads((root / "boom.json").read_text())])
    report = {"train": sha(root / "train.json"), "components": {}, "draws": []}
    for k in [2, 4]:
        a = np.load(root / f"a{k}.npz")
        data[str(k)] = a["x"]
        keys = a["keys"].tolist()
        labels = a["enabled"]
        combos, counts = np.unique(labels, axis=0, return_counts=True)
        pos = a["params"][:, a["names"].tolist().index("spike_time_frac")]
        events = (labels[:, keys.index("spike")] > 0) & np.isfinite(pos)
        report["components"][str(k)] = {
            "histogram": {
                "+".join(np.array(keys)[c.astype(bool)]): int(v)
                for c, v in zip(combos, counts)
            },
            "marginal": dict(zip(keys, labels.mean(0).tolist())),
            "params": {
                name: summary(a["params"][:, j][np.isfinite(a["params"][:, j])])
                for j, name in enumerate(a["names"])
            },
            "spike_abs_z": summary(
                abs(
                    z(a["x"][events])[
                        np.arange(events.sum()),
                        np.rint(pos[events].clip(0, 1) * 511).astype(int),
                    ]
                )
            ),
        }
    rng = np.random.default_rng(66823)
    report["full_pool"] = {}
    for name, x in data.items():
        y = z(x)
        idx = rng.choice(len(x), min(len(x), n), False)
        best = []
        for q in np.array_split(idx, 16):
            sim = y[q] @ y.T / 512
            sim[np.arange(len(q)), q] = -1
            best.extend(sim.max(1))
        report["full_pool"][name] = [
            float((np.array(best) > v).mean()) for v in (0.99, 0.999, 0.9999)
        ]
    rows = root / "rows.npy"
    if rows.exists():
        ids = np.load(rows)
        ix = np.argsort(ids)
        a = z(data["cauker"][ix])
        adj = np.diff(ids[ix]) == 1
        report["adjacent_cauker"] = (
            [int(adj.sum()), summary((a[1:] * a[:-1]).mean(1)[adj])]
            if adj.any()
            else [0]
        )
    # One generator-only scale fit for every candidate, independent of BOOM.
    scale = describe(
        np.concatenate(
            [data[s][rng.choice(len(data[s]), n, False)] for s in ("cauker", "aiono")]
        )
    )
    limits = {
        k: np.quantile(v, [0.01, 0.25, 0.5, 0.75, 0.99], axis=0)
        for k, v in scale.items()
    }
    report["scale"] = {k: v.tolist() for k, v in limits.items()}

    def transform(x, name, record):
        chunks = {}
        for k, v in describe(x).items():
            if not np.isfinite(v).all():
                raise ValueError(f"Non-finite {name}/{k}")
            lo, q1, med, q3, hi = limits[k]
            denom = np.maximum(q3 - q1, np.maximum((hi - lo) / 8, 1e-5))
            record[name + "_" + k] = float((abs((v - med) / denom) > 5).mean())
            chunks[k] = np.clip((v - med) / denom, -5, 5) / np.sqrt(v.shape[1])
        chunks["joint"] = np.column_stack(list(chunks.values())) / 2
        return chunks

    for rep in range(reps):
        order = rng.permutation(np.unique(groups))
        ref = np.flatnonzero(np.isin(groups, order[: len(order) // 2]))
        target = np.concatenate(
            [
                rng.choice(np.flatnonzero(groups == g), 8, True)
                for g in order[len(order) // 2 :]
            ]
        )
        xs = {
            s: x[rng.choice(len(x), n, False)] for s, x in data.items() if s != "boom"
        }
        # Round-robin unique rows from query groups, with random within-group order.
        shuffled = rng.permutation(ref)
        buckets = [shuffled[groups[shuffled] == g] for g in order[: len(order) // 2]]
        ix = [
            b[j] for j in range(max(map(len, buckets))) for b in buckets if j < len(b)
        ]
        xs["boom"] = data["boom"][ix[:n]]
        assert len(xs["boom"]) == n
        # Independent generator queries for a BOOM-free coverage comparison.
        for s in ("cauker", "aiono"):
            # Replace the initial sample to obtain disjoint draws without replacement.
            ix = rng.choice(len(data[s]), n + n // 2, False)
            if s == "aiono":
                half = len(data[s]) // 2
                ix = np.column_stack(
                    [
                        rng.permutation(half)[: 3 * n // 4],
                        half + rng.permutation(half)[: 3 * n // 4],
                    ]
                ).ravel()
            xs[s], xs[s + "Q"] = data[s][ix[:n]], data[s][ix[n:]]
        xs["target"] = data["boom"][target]
        clipped = {}
        f = {s: transform(v, s, clipped) for s, v in xs.items()}
        row = {
            "clipped": clipped,
            "repeat": {s: repeats(xs[s]) for s in data},
            "distance": {},
        }
        for block in [*limits, "joint"]:
            ref = {s: f[s][block] for s in data}
            query = f["target"][block]
            result = {"spacing": {}, "reverse": {}, "candidates": {}}
            distances = {}
            for s, a in ref.items():
                d = cdist(a, a)
                np.fill_diagonal(d, np.inf)
                result["spacing"][s] = summary(d.min(1))
                d = cdist(query, a)
                result["reverse"][s] = summary(d.min(0))
                distances[s] = np.minimum.accumulate(d, axis=1)[:, n // 8 - 1 :: n // 8]
            result["boom_reference"] = summary(distances["boom"][:, -1])
            for s in ("aiono", "2", "4"):
                for i in range(9):
                    c = (
                        distances["cauker"][:, i - 1]
                        if i
                        else np.full(len(query), np.inf)
                    )
                    a = distances[s][:, 7 - i] if i < 8 else np.full(len(query), np.inf)
                    d = np.minimum(c, a)
                    result["candidates"][f"{s}_{i}"] = {
                        "distance": summary(d),
                        "cauker_nn": float((c < a).mean()),
                        "query_means": d.reshape(-1, 8).mean(1).tolist()
                        if block == "joint"
                        else [],
                    }
            if block == "joint":
                result["intrinsic"] = {}
                for s in ("cauker", "aiono"):
                    q = f[s + "Q"][block]
                    c, a = [
                        np.minimum.accumulate(cdist(q, ref[t]), axis=1)
                        for t in ("cauker", "aiono")
                    ]
                    result["intrinsic"][s] = [
                        summary(
                            np.minimum(
                                c[:, i * n // 8 - 1] if i else np.inf,
                                a[:, (8 - i) * n // 8 - 1] if i < 8 else np.inf,
                            )
                        )
                        for i in range(9)
                    ]
                result["query_ids"] = order[len(order) // 2 :].tolist()
            row["distance"][block] = result
        report["draws"].append(row)
        print("coverage", rep, flush=True)
    return report


if __name__ == "__main__":
    Path(sys.argv[2]).write_text(json.dumps(audit(Path(sys.argv[1])), allow_nan=False))

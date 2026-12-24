"""CPU-only replay of the frozen representation bank. Never refit on development/test rows."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.linalg import cholesky, solve_triangular
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import average_precision_score, f1_score, r2_score
from sklearn.preprocessing import StandardScaler, normalize


def digest(p: Path) -> str:
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def classic(x: np.ndarray) -> dict:
    import pycatch22

    x = x.astype(float)
    mean = x.mean(1, keepdims=True)
    sd = x.std(1, keepdims=True)
    assert (sd > 0).all()
    y = (x - mean) / sd
    c = np.array([pycatch22.catch22_all(row.tolist())["values"] for row in y])
    return {
        "shape": y,
        "fft": abs(np.fft.rfft(y))[:, 1:],
        "raw": x,
        "location": np.hstack([mean, sd]),
        "catch22": np.nan_to_num(c, nan=0.0, posinf=0.0, neginf=0.0),
    }


def scores(
    task: str,
    y: np.ndarray,
    pred: np.ndarray,
    g: np.ndarray,
    proba: np.ndarray | None = None,
) -> dict:
    assert y.shape == pred.shape
    if classification(task):
        s = {
            "accuracy": float(np.mean(pred == y)),
            "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
        }
        if task == "rare" and proba is not None:
            s["ap"] = float(average_precision_score(y, proba))
        return s
    err = abs(y - pred).reshape(len(y), -1).mean(1)
    ids = np.unique(g, return_inverse=True)[1].ravel()
    return {
        "mae": float((np.bincount(ids, weights=err) / np.bincount(ids)).mean())
        if task in ("history", "boom")
        else float(err.mean()),
        "median": float(np.median(err)),
        "r2": float(r2_score(y, pred)) if len(y) > 1 else None,
    }


def classification(task: str) -> bool:
    return task.startswith(("ucr_", "noise_")) or task in ("balanced", "rare")


def readout(
    task: str,
    x: np.ndarray,
    y: np.ndarray,
    q: np.ndarray,
    reg: float = 1.0,
    *,
    kind: str = "linear",
    delta: np.ndarray | None = None,
) -> tuple:
    """Fit preprocessing and predictor solely on x,y. Return predictions, probabilities, state."""
    x = x.astype(float)
    q = q.astype(float)
    state = {}
    if kind.startswith("knn"):
        if kind == "knn_cw":
            assert delta is not None
            cov = np.cov(delta.astype(float).T) / 2
            l = cholesky(
                cov
                + np.eye(cov.shape[0]) * (0.1 * np.trace(cov) / cov.shape[0] + 1e-10),
                lower=True,
            )
            mu = x.mean(0)
            state.update(mu=mu, L=l)
            x, q = [solve_triangular(l, (v - mu).T, lower=True).T for v in (x, q)]
        if kind == "knn_z":
            sc = StandardScaler().fit(x)
            state.update(mu=sc.mean_, scale=sc.scale_)
            x, q = sc.transform(x), sc.transform(q)
        k = min(5, len(y))
        sim = normalize(q) @ normalize(x).T
        top = np.argpartition(-sim, k - 1, axis=1)[:, :k]
        classes, idx = np.unique(y, return_inverse=True)
        votes = np.eye(len(classes))[idx[top]].mean(1)
        return classes[votes.argmax(1)], votes[:, -1], state
    sc = StandardScaler().fit(x)
    state.update(mu=sc.mean_, scale=sc.scale_)
    x, q = sc.transform(x), sc.transform(q)
    if kind == "rbf":
        model = KernelRidge(alpha=reg, kernel="rbf", gamma=0.5 / x.shape[1]).fit(
            x, y - y.mean()
        )
        p = model.predict(q) + y.mean()
        state.update(y_mean=y.mean(), dual=model.dual_coef_, gamma=model.gamma)
        return p, None, state
    if classification(task):
        model = LogisticRegression(
            C=reg,
            max_iter=800,
            solver="lbfgs",
            class_weight="balanced" if task == "rare" else None,
        ).fit(x, y)
        state.update(n_iter=model.n_iter_, classes=model.classes_)
        if task == "rare":
            np.testing.assert_array_equal(model.classes_, [0, 1])
        prob = model.predict_proba(q)[:, -1]
    else:
        model = Ridge(alpha=reg).fit(x, y)
        prob = None
    state.update(coef=model.coef_, bias=model.intercept_)
    return model.predict(q), prob, state


def evaluate(tasks: Path, bank: Path | None, out: Path, *, final: bool = False) -> None:
    """Run dev or final replay. Tasks with corruptions always reuse the clean readout."""
    out.mkdir(parents=True, exist_ok=True)
    if (out / "scores.json").exists():
        raise FileExistsError(out)
    info = json.loads((tasks / "tasks.json").read_text())
    meta = info["tasks"]
    source = json.loads((bank / "features.json").read_text()) if bank else {}
    if bank:
        assert source["tasks"] == digest(tasks / "tasks.json")
    overall = {
        "replay_sha": digest(Path(__file__)),
        "source": source,
        "data": digest(tasks / "tasks.json"),
        "final": final,
        "scores": {},
    }

    def load(key):
        path = tasks / (key + ".npz")
        assert digest(path) == meta[key]["sha256"]
        with np.load(path) as f:
            a = dict(f)
        if bank:
            file = bank / (key + ".npz")
            assert digest(file) == source["files"][key]
            with np.load(file) as f:
                features = dict(f)
        else:
            features = classic(a["x"])
        use = "balanced.test" if key.startswith("noise_") else key
        keep = tasks / (use + ".keep.npy")
        assert digest(keep) == meta[use]["keep_sha"]
        assert all(len(v) == len(a["x"]) for v in features.values())
        mask = np.load(keep)
        assert mask.dtype == bool and mask.shape == (len(a["x"]),)
        return a, features, mask

    for task in sorted({k.split(".")[0] for k in meta}):
        if not final and (task == "history" or task.startswith("noise_")):
            continue
        base = "balanced" if task.startswith("noise_") else task
        a, f, fit = load(base + ".fit")
        d, v, dev = load(base + ".dev") if base != "history" else (None, None, None)
        if final:
            b, q, test = load(task + ".test")
        else:
            b, q, test = d, v, dev
        if task.startswith("noise_"):
            with np.load(tasks / "balanced.test.npz") as ref:
                for key in ("group", "id", "y"):
                    np.testing.assert_array_equal(b[key], ref[key])
        if task.startswith("ucr_") or task == "history":
            clean = test.copy()
            fit, dev, test = [
                np.ones_like(t, dtype=bool) if t is not None else None
                for t in (fit, dev, test)
            ]
        else:
            clean = None
        result = {}
        predictions = {
            "rows": b["id"][test],
            "groups": b["group"][test],
            "true": b["y"][test],
        }
        if clean is not None:
            predictions["clean"] = clean
        state = {}

        def save(
            label,
            p,
            prob=None,
            params=None,
            *,
            task=task,
            b=b,
            test=test,
            clean=clean,
            result=result,
            predictions=predictions,
            state=state,
        ):
            s = scores(task, b["y"][test], p, b["group"][test], prob)
            if clean is not None and clean.any():
                s["clean"] = scores(
                    task,
                    b["y"][clean],
                    p[clean],
                    b["group"][clean],
                    prob[clean] if prob is not None else None,
                )
            result[label] = s
            predictions[label] = p
            if prob is not None:
                predictions[label + "_prob"] = prob
            if params is not None:
                for k, value in params.items():
                    state[label + "_" + k] = value

        if not bank and task in ("history", "boom", "cauker"):
            raw = b["x"][test].astype(float)
            last = (raw[:, -1] - raw.mean(1)) / raw.std(1)
            persist = (
                np.sign(last) * np.log1p(abs(last))
                if task == "history"
                else np.repeat(last[:, None], 64, axis=1)
            )
            save("persistence", persist)
            save("context_mean", np.zeros_like(persist))
        reg = 1.0 if classification(task) else 10.0
        metric = (
            "macro_f1"
            if task == "rare"
            else ("accuracy" if classification(task) else "mae")
        )
        candidates = []
        primary = "L8" if bank else "shape"
        if "L7" in f and task != "history" and not task.startswith("noise_"):
            for data in (f, v, q) if final else (f, v):
                data["last4"] = np.column_stack(
                    [data["L" + str(i)] for i in range(5, 9)]
                )
        for name in list(f):
            if name == "difference":
                continue
            if bank and task.startswith("noise_") and name != primary:
                continue
            X = f[name][fit]
            Y = a["y"][fit]
            Q = q[name][test]
            if task == "history" or len(f) == 1 or task.startswith("noise_"):
                save(name, *readout(task, X, Y, Q, reg))
                continue
            V = v[name][dev]
            # Evaluate all reported fixed labels. Select alternative linear probes on dev only.
            for penalty in [reg * 0.1, reg, reg * 10] if bank else [reg]:
                pred, prob, params = readout(task, X, Y, V, penalty)
                devscore = scores(task, d["y"][dev], pred, d["group"][dev], prob)[
                    metric
                ]
                candidates.append(
                    (devscore if classification(task) else -devscore, name, penalty)
                )
                if penalty == reg:
                    if final:
                        save(name, *readout(task, X, Y, Q, reg))
                    else:
                        save(name, pred, prob, params)
            if classification(task) and name == primary:
                for kind in ["knn_raw", "knn_z"] + (
                    ["knn_cw"] if "difference" in f else []
                ):
                    delta = f["difference"][fit] if kind == "knn_cw" else None
                    save(kind, *readout(task, X, Y, Q, reg, kind=kind, delta=delta))
            if name == primary and task in (
                "sine_frequency_hz",
                "spike_time_frac",
                "linear_trend_slope",
            ):
                save("rbf", *readout(task, X, Y, Q, 1.0, kind="rbf"))
        if candidates:
            _, layer, penalty = max(
                candidates,
                key=lambda row: (row[0], row[1] == primary, row[2] == reg, row[1]),
            )
            save(
                "selected",
                *readout(task, f[layer][fit], a["y"][fit], q[layer][test], penalty),
            )
            result["choice"] = [layer, penalty]
            result["development"] = candidates
        np.savez(out / (task + ".pred.npz"), **predictions)
        np.savez(out / (task + ".fit.npz"), **state)
        overall["scores"][task] = result
        print(task, result[primary][metric], flush=True)
    tmp = out / "scores.partial"
    tmp.write_text(json.dumps(overall, allow_nan=False))
    tmp.replace(out / "scores.json")


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    for k in ("tasks", "bank", "out"):
        p.add_argument("--" + k, required=k != "bank", type=Path)
    p.add_argument("--final", action="store_true")
    evaluate(**vars(p.parse_args()))

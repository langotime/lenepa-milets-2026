"""Paired native LeJEPA runner. One writer per arm, immutable milestone files."""

from __future__ import annotations

import json
import os
import shutil
import signal
import tempfile
import time
import uuid
from pathlib import Path

import numpy as np
import torch

from lenepa_pilot.p0.diagnostics import diagnostic, view_check
from lenepa_pilot.p0.protocol import (
    Streams,
    create,
    fingerprint,
    frozen,
    load_train,
    matrix,
)
from lenepa_pilot.prepare import sha


def atomic(path: Path, value: dict) -> None:
    temp = path.with_suffix(f".{uuid.uuid4().hex}.partial")
    if path.suffix == ".pt":
        torch.save(value, temp)
    else:
        temp.write_text(json.dumps(value, allow_nan=False))
    os.replace(temp, path)


def arrays(tasks: Path, mode: str) -> dict:
    meta = json.loads((tasks / "tasks.json").read_text())
    data = {}
    for key, info in meta["tasks"].items():
        name, split = key.split(".")
        if split == "test" and mode != "final":
            continue
        path = tasks / (key + ".npz")
        assert sha(path) == info["sha256"]
        with np.load(path) as f:
            x = f["x"]
        if name == "history":
            from lenepa_pilot.prepare import prefix_scale

            x = prefix_scale(x.astype("f8"))
        data[key] = torch.as_tensor(x[:, None], dtype=torch.float64)
    return data


def get_dev(tasks: Path, device: str) -> tuple:
    xs, ys = [], []
    for part in ("fit", "dev"):
        key = "balanced." + part
        keep = tasks / (key + ".keep.npy")
        assert (
            sha(keep)
            == json.loads((tasks / "tasks.json").read_text())["tasks"][key]["keep_sha"]
        )
        use = np.load(keep)
        with np.load(tasks / (key + ".npz")) as a:
            xs.append(a["x"][use][:128])
            ys.append(a["y"][use][:128])
            assert len(np.unique(ys[-1])) == 2
    return (
        torch.tensor(np.vstack(xs)[:, None], device=device),
        torch.tensor(np.concatenate(ys), device=device),
        len(xs[0]),
    )


@torch.no_grad()
def extract(
    model: torch.nn.Module,
    data: dict,
    root: Path,
    device: str,
    step: int,
    checkpoint: str,
    task_sha: str = "",
) -> dict:
    """FP32, no autocast. Keep original row order and full fit-view differences for whitening."""
    model.eval()
    root.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    files = {}
    for key, x in data.items():
        name, split = key.split(".")
        path = root / (key + ".npz")
        values = {}
        for batch in x.split(256):
            batch = batch.to(device)
            if name == "history":
                layers, _ = model.encoder.forward_vit_layers(batch.float())
                rep = {
                    f"L{i}": layers.patch_tokens(
                        i, apply_norm=(i == model.config.depth)
                    )
                    .float()
                    .mean(1)
                    for i in range(model.config.depth + 1)
                }
            else:
                rep = frozen(model, batch)
            if step in (625, 2500):
                rep = {k: v for k, v in rep.items() if k == f"L{model.config.depth}"}
            for k, v in rep.items():
                values.setdefault(k, []).append(v.cpu().numpy())
        if (
            step not in (625, 2500)
            and split == "fit"
            and (name.startswith("ucr_") or name in ("rare", "balanced"))
        ):
            from lenepa_pilot.p0.protocol import masks

            rng = np.random.default_rng(9191)
            for batch in x.split(128):
                h, _ = model.visible_views(
                    batch.to(device), masks(rng, len(batch)).to(device)
                )
                values.setdefault("difference", []).append((h[1] - h[2]).cpu().numpy())
        values = {
            k: np.concatenate(v).astype("f4", copy=False) for k, v in values.items()
        }
        assert all(np.isfinite(v).all() and len(v) == len(x) for v in values.values())
        with tempfile.TemporaryDirectory() as local:
            tmp = Path(local) / path.name
            np.savez(tmp, **values)
            files[key] = sha(tmp)
            shutil.copyfile(tmp, path.with_suffix(".partial"))
            os.replace(path.with_suffix(".partial"), path)
    info = {
        "files": files,
        "tasks": task_sha,
        "checkpoint": checkpoint,
        "step": step,
        "seconds": time.monotonic() - start,
    }
    atomic(root / "features.json", info)
    model.train()
    return info


def run(
    cfg: dict,
    pools: list,
    dev: tuple,
    root: Path,
    device: str,
    mode: str,
    *,
    small: bool = False,
    stop: int | None = None,
) -> dict:
    root.mkdir(exist_ok=True, parents=True)
    cuda = device == "cuda"

    def sync():
        if cuda:
            torch.cuda.synchronize()

    start = time.monotonic()
    model = create(cfg, device, small)
    opt = model.get_optimizer(fused=cuda)
    streams = Streams(cfg, list(map(len, pools)))
    steps = 180 if mode == "profile" else cfg["steps"]
    status = {
        "config": cfg,
        "mode": mode,
        "initial": fingerprint(*(p.detach().cpu().numpy() for p in model.parameters())),
        "train": [],
        "dev": [],
        "hashes": {},
        "timing": [],
        "snapshots": {},
    }
    resume = root / "resume.pt"
    first = 0
    if resume.exists() and mode != "profile":
        saved = torch.load(resume, map_location="cpu", weights_only=True)
        assert saved["status"]["config"] == cfg and saved["status"]["mode"] == mode
        model.load_state_dict(saved["model"])
        opt.load_state_dict(saved["optimizer"])
        torch.set_rng_state(saved["rng"])
        if cuda:
            torch.cuda.set_rng_state(saved["cuda"])
        status = saved["status"]
        first = saved["step"]
        assert len(status["train"]) == first
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    sync()
    if not first:
        status["dev"].append({"step": 0, **diagnostic(model, dev)})
    spent = sum(row["seconds"] for row in status["train"])
    measured = time.monotonic()
    for i in range(first, steps):
        step = i + 1
        if mode == "profile" and i == 30:
            sync()
            measured = time.monotonic()
        t = time.monotonic()
        ids, positions = streams.batch(i)
        x = torch.cat(
            [
                pool[torch.as_tensor(j, device=device)]
                for j, pool in zip(ids, pools)
                if len(j)
            ]
        )
        if step in (1, 30, 180, 625, 2500, steps) or step % 500 == 0:
            status["hashes"][step] = fingerprint(
                *ids, positions.numpy(), x.cpu().numpy()
            )
        if mode == "train" and spent + time.monotonic() - start > 3500:
            raise TimeoutError(cfg["id"])
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device, dtype=torch.bfloat16, enabled=cuda):
            result = model(x, positions=positions.to(device), return_metrics=True)
        loss = result["loss"]
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), 1.0, error_if_nonfinite=True
        )
        if not torch.isfinite(loss):
            raise FloatingPointError(f"{cfg['id']} step {step}")
        opt.step()
        entry = {
            "step": step,
            "loss": float(loss.detach()),
            "grad": float(norm),
            "metrics": {k: float(v) for k, v in result["metrics"].items()},
        }
        components = entry["metrics"]
        for metric in ("m2_mean", "swd2_mean", "ep_mean", "mmd2_mean"):
            if metric in components:
                offset = components.get("floor", cfg["kwargs"].get("log_eps"))
                components["weight_at_mean"] = cfg["kwargs"]["p"] / (
                    components[metric] + offset
                )
        entry["seconds"] = time.monotonic() - t
        status["train"].append(entry)
        if step % 100 == 0 or step == steps:
            t = time.monotonic()
            status["dev"].append(
                {
                    "step": step,
                    **diagnostic(model, dev),
                    "seconds": time.monotonic() - t,
                }
            )
            print(
                cfg["id"],
                step,
                entry["loss"],
                status["dev"][-1]["backbone"]["dev_nn"],
                flush=True,
            )
        if step % 500 == 0 or step in cfg["snapshots"] or step == steps or stop == step:
            sync()
            t = time.monotonic()
            if step in cfg["snapshots"] or step == steps:
                snap = root / f"model-{step}.pt"
                atomic(snap, {"model": model.state_dict(), "step": step, "config": cfg})
                status["snapshots"][step] = sha(snap)
            status["timing"].append(
                {"step": step, "elapsed": time.monotonic() - start, "previous": first}
            )
            atomic(
                resume,
                {
                    "model": model.state_dict(),
                    "optimizer": opt.state_dict(),
                    "rng": torch.get_rng_state(),
                    "cuda": torch.cuda.get_rng_state() if cuda else None,
                    "step": step,
                    "status": status,
                },
            )
            status["timing"][-1]["write_seconds"] = time.monotonic() - t
            atomic(root / "progress.json", status)
            if stop == step:
                return status
            if mode == "train" and time.monotonic() - start > 3500:
                raise TimeoutError(cfg["id"])
    status["wall"] = time.monotonic() - start
    status["peak_gb"] = torch.cuda.max_memory_allocated() / 1e9 if cuda else 0.0
    if mode == "profile":
        status["measured"] = time.monotonic() - measured
        status["step_seconds"] = float(
            np.mean([p["seconds"] for p in status["train"][30:]])
        )
    atomic(root / "completed.json", status)
    return status


def launch(
    path: Path,
    train: Path,
    tasks: Path,
    out: Path,
    mode: str,
    *,
    device: str = "cuda",
    only: str = "",
) -> None:
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if device == "cuda":
        assert "H100" in torch.cuda.get_device_name()
    start = time.monotonic()
    configs = matrix(path)
    out.mkdir(exist_ok=True, parents=True)
    profile = mode == "profile"
    random = mode in ("baseline", "random-final")
    data = arrays(tasks, "final" if mode in ("train", "random-final") else mode)
    dev = None if random else get_dev(tasks, device)
    pools = [] if random else load_train(train, device)
    ids = sha(train / "train.json"), sha(tasks / "tasks.json")
    code = os.environ.get("P0_CODE_SHA")
    if device == "cuda" and not code:
        raise ValueError("Set P0_CODE_SHA to the staged source archive SHA256")
    env = {
        "code": code,
        "data": list(ids),
        "spec": sha(path),
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "device": torch.cuda.get_device_name() if device == "cuda" else device,
        "mode": mode,
    }
    if (out / "env.json").exists():
        assert json.loads((out / "env.json").read_text()) == env
    else:
        atomic(out / "env.json", env)
    print(env, "startup", time.monotonic() - start, flush=True)
    if profile:
        configs = [
            c
            for c in configs
            if c["seed"] == 42
            and c["regime"] == "mixed"
            and not c["id"].endswith("-all")
        ]
        assert len(configs) == 10
    if random:
        configs = [next(c for c in configs if c["seed"] == s) for s in (42, 43)]
    if only:
        configs = [
            c for c in configs if (f"random-{c['seed']}" if random else c["id"]) == only
        ]
        assert configs
    for cfg in configs:
        cfg["data"] = list(ids)
        cfg["code"] = code
        name = f"random-{cfg['seed']}" if random else cfg["id"]
        root = out / name
        root.mkdir(parents=True, exist_ok=True)
        if (root / "done.json").exists():
            assert json.loads((root / "done.json").read_text())["config"] == cfg
            continue
        t = time.monotonic()
        # Only one writer per arm. Persist a conservative charge up front. A killed
        # process has its actual consumed time reconciled from the job log before resume.
        ledger = root / "budget.json"
        previous = json.loads(ledger.read_text())["seconds"] if ledger.exists() else 0.0
        if mode == "train":
            remaining = 3540 - previous
            if remaining <= 0:
                raise TimeoutError(f"Check previous job duration for {name}")
            atomic(
                ledger, {"seconds": 3540, "previous": previous, "started": time.time()}
            )
            print("arm_start", name, time.time(), flush=True)
            signal.signal(signal.SIGALRM, signal.SIG_DFL)
            signal.setitimer(signal.ITIMER_REAL, remaining)
        if random:
            model = create(cfg, device)
            model.eval()
            check = {}
            for name_view in ("spike_time_frac", "sine_frequency_hz"):
                with np.load(tasks / f"{name_view}.dev.npz") as a:
                    x = torch.tensor(a["x"][:, None], device=device)
                    idx = (
                        torch.tensor(
                            np.rint(a["y"] * 511), dtype=torch.long, device=device
                        )
                        if name_view == "spike_time_frac"
                        else None
                    )
                    check[name_view] = [
                        view_check(model, x, idx, k) for k in range(10, 20)
                    ]
            atomic(root / "views.json", check)
            atomic(
                root / "model-0.pt",
                {"model": model.state_dict(), "config": cfg, "step": 0},
            )
            stages = [0]
        else:
            if not (root / "completed.json").exists():
                run(cfg, pools, dev, root, device, mode)
            status = json.loads((root / "completed.json").read_text())
            assert status["config"] == cfg and status["mode"] == mode
            stages = (
                [180]
                if profile
                else ([5000] if cfg["regime"] == "mixed" else [5000, 2500])
            )
        timings = {}
        for step in stages:
            snap = root / f"model-{step}.pt"
            digest = sha(snap)
            if not random:
                assert status["snapshots"][str(step)] == digest
            state = torch.load(snap, weights_only=True, map_location="cpu")
            assert state["config"] == cfg and state["step"] == step
            model = create(cfg, device)
            model.load_state_dict(state["model"])
            sub = root / f"features-{step}"
            info = extract(model, data, sub, device, step, digest, ids[1])
            timings[step] = info["seconds"]
            if step == 5000:
                del state
        elapsed = time.monotonic() - t + previous
        if mode == "train":
            if elapsed >= 3540:
                raise TimeoutError(name)
            atomic(ledger, {"seconds": elapsed})
        print(name, "elapsed", elapsed, "extraction", timings, flush=True)
        atomic(
            root / "done.json",
            {"elapsed": elapsed, "extraction": timings, "config": cfg},
        )

        if mode == "train":
            signal.setitimer(signal.ITIMER_REAL, 0)

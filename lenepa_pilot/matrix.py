"""Run a paired matrix from a stable-ssl-losses YAML preset, one GPU at a time."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import random
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from lenepa_pilot.data import RATIOS
from lenepa_pilot.prepare import sha
from lenepa_pilot.train_and_eval import run_timeseries_benchmark


def run_matrix(
    preset: Path,
    pools: Path,
    output: Path,
    mode: str,
    steps: int,
    seed: int,
    seconds: float = 3000,
) -> None:
    """Use separate output directories for timing, training and offline smoke checks."""
    if mode not in {"smoke", "timing", "train"}:
        raise ValueError("Choose smoke, timing or train")
    smoke = mode == "smoke"
    profile = mode == "timing"
    if not smoke and (
        not torch.cuda.is_available() or not torch.cuda.is_bf16_supported()
    ):
        raise RuntimeError(
            "Expected BF16 GPU. Use --mode smoke for local verification."
        )
    arms = yaml.safe_load(preset.read_text())["timeseries"]["pilot"]["runs"]
    if len({a["name"] for a in arms}) != 10 or len(arms) != 10:
        raise ValueError("Expected the ten pilot variants")
    cells = [(regime, arm) for regime in RATIOS for arm in arms]
    random.Random(seed).shuffle(cells)
    root = output / mode
    root.mkdir(parents=True, exist_ok=True)
    meta = {
        "mode": mode,
        "seed": seed,
        "steps": 180 if profile else 2 if smoke else steps,
        "preset_sha256": sha(preset),
        "data_sha256": sha(pools / "manifest.json"),
        "torch": str(torch.__version__),
        "gpu": "cpu" if smoke else torch.cuda.get_device_name(),
        "cuda": torch.version.cuda,
    }
    for name, module in [
        ("training", "lenepa_pilot"),
        ("models", "models"),
        ("config", "configs"),
        ("losses", "losses"),
    ]:
        folder = Path(importlib.import_module(module).__file__).parent
        meta[name] = hashlib.sha256(
            "".join(sha(f) for f in sorted(folder.rglob("*.py"))).encode()
        ).hexdigest()
    manifest = root / "run.json"
    if manifest.exists() and json.loads(manifest.read_text()) != meta:
        raise ValueError("Output provenance mismatch")
    manifest.write_text(json.dumps(meta, indent=2))
    print(meta, flush=True)
    paired = {}
    for source, arm in cells:
        name = arm["name"]
        target = root / f"{source}_{name}.json"
        ckpt = root / source / name
        if target.exists():
            result = json.loads(target.read_text())
        else:
            print("start", source, name, flush=True)
            if profile:
                ckpt.mkdir(exist_ok=True, parents=True)
                ckpt = Path(tempfile.mkdtemp(dir=ckpt, prefix="attempt-"))
            begin = time.monotonic()
            if not smoke:
                torch.cuda.reset_peak_memory_stats()
            try:
                result = run_timeseries_benchmark(
                    **arm["kwargs"],
                    source=source,
                    windows=pools,
                    steps=meta["steps"],
                    seed=seed,
                    save_checkpoint_dir=ckpt,
                    smoke=smoke,
                    profile=profile,
                    resume=not profile and (ckpt / "training.pt").exists(),
                    seconds=300 if profile else seconds,
                )
            except FloatingPointError as exc:
                if mode != "train":
                    raise
                result = {
                    "status": "diverged",
                    "arm": name,
                    "source": source,
                    "error": str(exc),
                    "wall_seconds": time.monotonic() - begin,
                }
                tmp = target.with_suffix(".tmp")
                tmp.write_text(json.dumps(result))
                tmp.replace(target)
                print("diverged", source, name, str(exc), flush=True)
                continue
            result.update(
                arm=name,
                wall_seconds=time.monotonic() - begin,
                peak_bytes=0 if smoke else torch.cuda.max_memory_allocated(),
            )
            if result["truncated"]:
                raise RuntimeError(f"Budget exhausted in {source}/{name}")
            if profile:
                # Pay the actual probe costs without retaining test scores for model selection.
                result.pop("synthetic_probe")
                result.pop("baseline_step0")
                times = np.asarray(result["step_seconds"][30:])
                result["blocks"] = times.reshape(5, 30).mean(1).tolist()
                result["ms_per_step"] = float(times.mean() * 1000)
                result["p95_ms"] = float(np.percentile(times, 95) * 1000)
            tmp = target.with_suffix(".tmp")
            tmp.write_text(json.dumps(result, allow_nan=False))
            tmp.replace(target)
            print(
                "done",
                source,
                name,
                round(result["wall_seconds"], 3),
                result.get("ms_per_step"),
                flush=True,
            )
        if result.get("status") == "diverged":
            continue
        config = result["config"]
        for key, digest in [
            (source, config["batch0_sha256"]),
            (config["recipe"], config["encoder_sha256"]),
        ]:
            if paired.setdefault(key, digest) != digest:
                raise RuntimeError(f"Unpaired inputs or initialization: {key}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preset", type=Path, required=True)
    parser.add_argument("--pools", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", required=True, choices=["smoke", "timing", "train"])
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--seconds", type=float, default=3000)
    parser.add_argument("--seed", type=int, default=42)
    run_matrix(**vars(parser.parse_args()))

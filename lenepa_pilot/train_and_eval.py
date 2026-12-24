"""[Adapted] Hands-on loss comparison with the native LeJEPA and LeNEPA models."""

from __future__ import annotations

import hashlib
import inspect
import os
import random
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.linear_model import RidgeClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn

from lenepa_pilot.data import RATIOS, CorpusWindows, TrainingWindows, synthetic
from lenepa_pilot.prepare import prefix_scale
from lenepa_pilot.real_probe import boom_probe


def centered_geometry(features: np.ndarray) -> dict[str, float]:
    """RankMe, participation ratio and anisotropy of centered frozen features."""
    x = features.astype(np.float64)
    singular = np.linalg.svd(x - x.mean(0), compute_uv=False)
    if singular.sum() <= 1e-12:
        return {"rankme": 0.0, "pr_c": 0.0, "top_eig_anisotropy": 1.0}
    p = singular / singular.sum()
    p = p[p > 1e-12]
    eig = singular**2
    return {
        "rankme": float(np.exp(-np.sum(p * np.log(p)))),
        "pr_c": float(eig.sum() ** 2 / (eig**2).sum()),
        "top_eig_anisotropy": float(eig[0] / eig.sum()),
    }


@torch.no_grad()
def diagnostics(
    model: nn.Module, recipe: str, device: str, smoke: bool, causal_scale: bool = False
) -> dict[str, Any]:
    """Same independent probe fit/test processes across checkpoints, seeds and data sources."""
    model.eval()
    n = 64 if smoke else 1024
    x, y = synthetic(np.random.default_rng([8517, 2]), n, model.config.channel_size)

    def score(features: np.ndarray) -> float:
        mid = n // 2
        probe = make_pipeline(StandardScaler(), RidgeClassifier(alpha=1.0))
        probe.fit(features[:mid], y[:mid])
        return float(probe.score(features[mid:], y[mid:]))

    features: dict[int, list[torch.Tensor]] = {}
    temporal = []
    encoded = prefix_scale(x.astype(np.float64)) if causal_scale else x
    for batch in torch.from_numpy(encoded[:, None]).split(64):
        batch = batch.to(device)
        layers, _ = (
            model.encoder(batch)
            if recipe == "lenepa"
            else model.encoder.forward_vit_layers(batch)
        )
        for i in range(layers.depth + 1):
            tokens = layers.patch_tokens(i).float()
            features.setdefault(i, []).append(tokens.mean(1).cpu())
        temporal.append(tokens.std(dim=1).mean().item())
    arrays = {i: torch.cat(v).numpy() for i, v in features.items()}
    last = arrays[model.config.depth]
    return {
        "probe_fit_n": n // 2,
        "probe_test_n": n // 2,
        "accuracy_by_layer": {str(i): score(a) for i, a in arrays.items()},
        "fft_accuracy": score(np.abs(np.fft.rfft(x))),
        "raw_accuracy": score(x),
        "temporal_std": float(np.mean(temporal)),
        "centered_last": centered_geometry(last),
    }


def run_timeseries_benchmark(
    *,
    recipe: str,
    loss_name: str,
    prediction: str = "mse",
    source: str = "synthetic",
    windows: Path | None = None,
    steps: int = 5000,
    batch_size: int = 256,
    seed: int = 42,
    smoke: bool = False,
    seconds: float = 3000,
    save_checkpoint_dir: Path | None = None,
    resume: bool = False,
    profile: bool = False,
) -> dict[str, Any]:
    """Run one arm. The timer covers training, excluding setup and diagnostics."""
    from models.stable_ssl import build_model

    if steps < 1 or seconds <= 0 or not np.isfinite(seconds) or not 0 <= seed < 2**32:
        raise ValueError("Invalid steps, seconds or seed")
    if profile and (resume or save_checkpoint_dir is None or steps != 180 or smoke):
        raise ValueError("Timing requires 180 fresh steps and a checkpoint directory")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = "cuda" if torch.cuda.is_available() and not smoke else "cpu"
    bf16 = device == "cuda" and torch.cuda.is_bf16_supported()
    if smoke:
        steps, batch_size = 2, 8
    size = (
        {"length": 64, "dim": 32, "depth": 2, "num_slices": 16}
        if smoke
        else {"length": 512, "dim": 256, "depth": 8, "num_slices": 256}
    )
    loader = CorpusWindows if source in RATIOS else TrainingWindows
    data = loader(source, windows, size["length"], batch_size, seed)

    def evaluate() -> dict:
        metrics = diagnostics(
            model,
            recipe,
            device,
            smoke,
            causal_scale=isinstance(data, CorpusWindows) and not smoke,
        )
        if isinstance(data, CorpusWindows) and not smoke:
            metrics["boom"] = boom_probe(model, recipe, device, data)
        return metrics

    spec = dict(
        recipe=recipe,
        loss_name=loss_name,
        prediction=prediction,
        batch_size=batch_size,
        steps=steps,
        **size,
    )
    config = dict(
        **spec,
        source=source,
        windows_sha256=data.sha256,
        seed=seed,
        smoke=smoke,
        device=device,
        bf16=bf16,
    )
    model = build_model(**spec).to(device)
    cfg = model.config
    if isinstance(data, CorpusWindows):
        config["profile"] = profile
        config["per_batch"] = data.counts
        config["available"] = {k: len(data.pools[k]) for k in data.counts}
        config["encoder_sha256"] = hashlib.sha256(
            b"".join(
                t.detach().cpu().contiguous().numpy().tobytes()
                for t in model.encoder.parameters()
            )
        ).hexdigest()
        config["batch0_sha256"] = hashlib.sha256(
            data.batch_at(0).numpy().tobytes()
        ).hexdigest()
    config["model_config"] = asdict(cfg)
    criterion = model.temporal_loss.criterion if recipe == "lenepa" else model.view_loss
    config["loss_settings"] = {
        k: getattr(criterion, k)
        for k in (
            "p",
            "log_eps",
            "lamb",
            "n_global",
            "num_slices",
            "num_knots",
            "t_max",
        )
        if hasattr(criterion, k)
    }
    # Bind resume to both source trees, including imported helpers.
    import losses

    from configs.pretrain import Config

    for key, obj in [
        ("models", build_model),
        ("losses", losses),
        ("config", Config),
        ("training", TrainingWindows),
    ]:
        root = Path(inspect.getfile(obj)).parent
        digest = hashlib.sha256()
        for source_file in sorted(root.rglob("*.py")):
            digest.update(str(source_file.relative_to(root)).encode())
            digest.update(hashlib.sha256(source_file.read_bytes()).digest())
        config[key + "_sha256"] = digest.hexdigest()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.learning_rate,
        betas=cfg.opt_betas,
        eps=cfg.opt_eps,
        weight_decay=cfg.weight_decay,
    )
    path = save_checkpoint_dir / "training.pt" if save_checkpoint_dir else None
    before = evaluate()
    completed, elapsed, loss_value = 0, 0.0, None
    terms = {}
    history = []
    if resume:
        if path is None:
            raise ValueError("Resume requires --save-checkpoint-dir")
        state = torch.load(path, map_location="cpu", weights_only=True)
        if state["config"] != config:
            raise ValueError("Checkpoint configuration or dataset mismatch")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        completed, elapsed, loss_value = state["step"], state["elapsed"], state["loss"]
        terms, history = state["terms"], state["history"]
        torch.set_rng_state(state["rng"])
        if device == "cuda":
            torch.cuda.set_rng_state(state["cuda_rng"])
    elif path and path.exists():
        raise FileExistsError(f"Use --resume or a new directory: {path}")

    writes = []
    step_times = []

    def save() -> None:
        if path is None:
            return
        save_start = time.monotonic()
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        torch.save(
            {
                "config": config,
                "step": completed,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state() if device == "cuda" else None,
                "elapsed": elapsed,
                "loss": loss_value,
                "terms": terms,
                "history": history,
            },
            tmp,
        )
        os.replace(tmp, path)
        writes.append(time.monotonic() - save_start)

    model.train()
    start, prior = time.monotonic(), elapsed
    while completed < steps and elapsed < seconds:
        tick = time.monotonic()
        # Native block masks use NumPy's legacy RNG, independent of the loss sketch.
        np.random.seed([seed, completed, 3])
        batch = data.batch_at(completed).to(device)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device, dtype=torch.bfloat16, enabled=bf16):
            outputs = model(batch)
            loss = outputs["loss"]
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Nonfinite loss at step {completed}")
        loss.backward()
        grad_norm = nn.utils.clip_grad_norm_(model.parameters(), cfg.gradient_clip)
        if not torch.isfinite(grad_norm):
            raise FloatingPointError(f"Nonfinite gradient at step {completed}")
        optimizer.step()
        if device == "cuda":
            torch.cuda.synchronize()
        completed += 1
        loss_value = loss.item()
        if recipe == "lenepa":
            terms = {
                "prediction": outputs["loss_nepa"].item(),
                "weighted_temporal": cfg.nepa_sigreg_scale_time
                * outputs["loss_temporal"].item(),
                "mean_cosine": outputs["nepa_pred_target_cos_mean"].item(),
                "prediction_norm": outputs["prediction_norm"].item(),
                "target_norm": outputs["target_norm"].item(),
            }
            if (completed - 1) % cfg.checkpoint_interval == 0:
                history.append({"updates_before_batch": completed - 1, **terms})
        del outputs, loss
        if profile:
            step_times.append(time.monotonic() - tick)
        elapsed = prior + time.monotonic() - start
        if completed % cfg.checkpoint_interval == 0:
            save()
            elapsed = prior + time.monotonic() - start
    if completed % cfg.checkpoint_interval:
        save()
    return {
        "step_seconds": step_times,
        "checkpoint_seconds": writes,
        "config": config,
        "completed_steps": completed,
        "truncated": completed < steps,
        "training_seconds": elapsed,
        "budget_seconds": seconds,
        "last_loss": loss_value,
        "last_terms": terms,
        "term_history": history,
        "baseline_step0": before,
        "synthetic_probe": evaluate(),
    }

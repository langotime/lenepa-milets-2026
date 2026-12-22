"""Offline data checks and optional cross-repository CPU tests."""

import numpy as np
import pytest
import torch

from lenepa_pilot.data import TrainingWindows


def test_mixed_training(tmp_path):
    path = tmp_path / "train.npy"
    np.save(path, np.full((8, 80), 77.0))
    data = TrainingWindows("mixed", path, 64, 8, 9)
    x = data.batch_at(3)
    assert x.shape == (8, 1, 64)
    assert (x == 77).all(-1).sum() == 4
    torch.testing.assert_close(x, data.batch_at(3))
    with pytest.raises(ValueError):
        TrainingWindows("synthetic", path, 64, 8, 9)
    np.save(tmp_path / "bad.npy", np.full((8, 64), np.nan))
    with pytest.raises(ValueError, match="finite"):
        TrainingWindows("local", tmp_path / "bad.npy", 64, 8, 9).batch_at(0)


@pytest.mark.parametrize(
    "recipe,name,prediction",
    [
        ("lenepa", "sigreg", "mse"),
        ("lenepa", "spherical_log_sigreg", "mse"),
        ("lenepa", "spherical_log_sigreg", "spherical"),
        ("lenepa", "spherical_log_swd", "mse"),
        ("lenepa", "spherical_log_swd", "spherical"),
        ("lenepa", "visreg", "mse"),
        ("lejepa", "sigreg", "mse"),
        ("lejepa", "visreg", "mse"),
        ("lejepa", "spherical_log_sigreg", "mse"),
        ("lejepa", "spherical_log_swd", "mse"),
    ],
)
def test_resume(recipe, name, prediction, tmp_path):
    pytest.importorskip("losses")
    from lenepa_pilot.train_and_eval import run_timeseries_benchmark

    args = {
        "recipe": recipe,
        "loss_name": name,
        "prediction": prediction,
        "smoke": True,
    }
    reference = run_timeseries_benchmark(**args)
    partial = run_timeseries_benchmark(
        **args, seconds=1e-10, save_checkpoint_dir=tmp_path
    )
    assert partial["completed_steps"] == 1
    resumed = run_timeseries_benchmark(
        **args, resume=True, save_checkpoint_dir=tmp_path
    )
    assert resumed["completed_steps"] == 2
    assert resumed["term_history"] == reference["term_history"]
    assert resumed["last_terms"] == pytest.approx(reference["last_terms"])
    if recipe == "lenepa":
        terms = resumed["last_terms"]
        assert terms["prediction"] + terms["weighted_temporal"] == pytest.approx(
            resumed["last_loss"], abs=1e-6
        )
    assert resumed["last_loss"] == pytest.approx(reference["last_loss"])
    assert resumed["synthetic_probe"] == reference["synthetic_probe"]
    with pytest.raises(ValueError, match="mismatch"):
        run_timeseries_benchmark(
            **args, resume=True, seed=22, save_checkpoint_dir=tmp_path
        )

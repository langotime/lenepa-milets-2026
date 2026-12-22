"""Truncated training or the wrong feature checkpoint must never enter a comparison."""

import json

import pytest
from lenepa_pilot.p0.bank import replay_arm
from lenepa_pilot.p0.replay import digest


def test_replay_requires_complete_trajectory_and_matching_features(tmp_path):
    name = "42-infonce-mixed"
    arm = tmp_path / name
    bank = arm / "features-5000"
    bank.mkdir(parents=True)
    (tmp_path / "tasks.json").write_text("{}")
    config = {
        "id": name,
        "regime": "mixed",
        "seed": 42,
        "data": ["", digest(tmp_path / "tasks.json")],
    }
    (arm / "done.json").write_text(json.dumps({"config": config}))
    snap = arm / "model-5000.pt"
    snap.write_bytes(b"demo")
    history = {"config": config, "mode": "train", "snapshots": {5000: digest(snap)}}
    for n in (4999, 5000):
        history["train"] = [{"step": i + 1} for i in range(n)]
        (arm / "completed.json").write_text(json.dumps(history))
        if n == 5000:
            (bank / "features.json").write_text(
                json.dumps({"step": n, "checkpoint": "wrong"})
            )
        with pytest.raises(AssertionError):
            replay_arm(tmp_path, tmp_path, tmp_path, tmp_path / "out", name)
        assert not (tmp_path / "out").exists()

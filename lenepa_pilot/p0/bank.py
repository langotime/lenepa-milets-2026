"""Replay verified complete trajectories on a CPU host. Do not open unfinished banks."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from lenepa_pilot.p0.replay import digest, evaluate


def replay_arm(root: Path, controls: Path, tasks: Path, out: Path, name: str) -> None:
    """Score one completed configuration and, where available, its exposure control."""
    scores = out / name / "scores.json"
    replay_sha = digest(Path(__file__).with_name("replay.py"))

    def validate(path):
        report = json.loads(path.read_text())
        assert (
            report["final"]
            and report["data"] == digest(tasks / "tasks.json")
            and report["replay_sha"] == replay_sha
        )

    if name == "classic":
        if scores.exists():
            validate(scores)
        else:
            evaluate(tasks, None, out / name, final=True)
        return
    random = name.startswith("random-")
    arm = (controls if random else root) / name
    done = json.loads((arm / "done.json").read_text())
    c = done["config"]
    expected = f"random-{c['seed']}" if random else c["id"]
    if expected != name or c["data"][1] != digest(tasks / "tasks.json"):
        raise ValueError(name)
    steps = [0] if random else [5000]
    if not random:
        history = json.loads((arm / "completed.json").read_text())
        assert history["config"] == c and history["mode"] == "train"
        assert [s["step"] for s in history["train"]] == list(range(1, 5001))
        if c["regime"] != "mixed":
            steps.append(2500)
    for step in steps:
        bank = arm / f"features-{step}"
        meta = json.loads((bank / "features.json").read_text())
        fingerprint = digest(arm / f"model-{step}.pt")
        assert meta["step"] == step and meta["checkpoint"] == fingerprint
        if not random:
            assert history["snapshots"][str(step)] == fingerprint
        dest = out / (name + ("-2500" if step == 2500 else ""))
        identity = {
            **c,
            "step": step,
            "checkpoint": fingerprint,
            "final": digest(arm / "done.json"),
        }
        if (dest / "scores.json").exists():
            validate(dest / "scores.json")
            assert json.loads((dest / "identity.json").read_text()) == identity
            continue
        dest.mkdir(parents=True, exist_ok=True)
        tmp = dest / "identity.partial"
        tmp.write_text(json.dumps(identity))
        os.replace(tmp, dest / "identity.json")
        evaluate(tasks, bank, dest, final=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("root", "controls", "tasks", "out"):
        p.add_argument("--" + key, required=True, type=Path)
    p.add_argument("--name", required=True)
    replay_arm(**vars(p.parse_args()))

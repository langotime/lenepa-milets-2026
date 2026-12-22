"""Local CPU contract, mixed precision, gradient and paired resume smoke checks."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

from lenepa_pilot.p0.protocol import create, masks, matrix
from lenepa_pilot.p0.train import extract, run


def smoke(preset: Path) -> None:
    torch.set_num_threads(1)
    g = torch.Generator().manual_seed(732)

    def sample(n):
        return torch.randn(n, 1, 512, generator=g, dtype=torch.float64)

    pools = [sample(320) for _ in range(3)]
    dev = (sample(32), torch.arange(32) % 2, 16)
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        init = set()
        for cfg in matrix(preset):
            if cfg["seed"] != 42:
                continue
            cfg.update(steps=2, snapshots=[2])
            out = root / cfg["id"]
            status = run(cfg, pools, dev, out, "cpu", "smoke", small=True)
            init.add(status["initial"])
            if cfg["regime"] != "mixed":
                continue
            run(
                cfg,
                pools,
                dev,
                root / "resume" / cfg["id"],
                "cpu",
                "smoke",
                small=True,
                stop=1,
            )
            again = run(
                cfg, pools, dev, root / "resume" / cfg["id"], "cpu", "smoke", small=True
            )
            assert [v["loss"] for v in status["train"]] == [
                v["loss"] for v in again["train"]
            ]
            assert status["hashes"] == again["hashes"]
            model = create(cfg, "cpu", True)
            for path in [out, root / "resume" / cfg["id"]]:
                state = torch.load(
                    path / "model-2.pt", map_location="cpu", weights_only=True
                )["model"]
                if path == out:
                    model.load_state_dict(state)
                else:
                    for name, t in model.state_dict().items():
                        torch.testing.assert_close(t, state[name], atol=0, rtol=0)
            extract(
                model,
                {"balanced.fit": dev[0]},
                out / "extract",
                "cpu",
                2,
                status["snapshots"][2],
            )
            captured = []

            def record(module, args, captured=captured):
                args[0].retain_grad()
                captured.append(args[0])

            model.view_loss.register_forward_pre_hook(record)
            pos = masks(np.random.default_rng(18), 32)
            with torch.autocast("cpu", dtype=torch.bfloat16):
                torch.manual_seed(998)
                value = model(dev[0], positions=pos)["loss"]
            assert value.dtype == torch.float32 and captured[0].shape == (3, 32, 64)
            torch.manual_seed(998)
            reference = model.view_loss(captured[0])
            torch.testing.assert_close(value, reference)
            value.backward()
            assert (
                torch.isfinite(captured[0].grad).all()
                and (captured[0].grad.norm(dim=(1, 2)) > 0).all()
            )
        assert len(init) == 1
        print("CPU smoke passed")


if __name__ == "__main__":
    smoke(Path(sys.argv[1]))

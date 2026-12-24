"""Offline fixture with both official BOOM Arrow layouts and nested CauKer rows."""

import json
from collections import Counter

import numpy as np
import pytest
from lenepa_pilot import prepare as prep


def test_context_normalization():
    x = np.arange(512, dtype=float)
    rows = np.stack([x, x, x * 0, x * np.nan])
    stats = Counter()
    ctx, y = prep.normalized(np.c_[rows, np.full(4, 10000)], stats, set())
    assert ctx.shape == (1, 512)
    assert ctx.mean() == pytest.approx(0, abs=1e-6)
    assert y[0, 0] == pytest.approx((10000 - x.mean()) / x.std())
    assert stats["flat"] == stats["nonfinite"] == stats["duplicate"] == 1


def test_prepare(tmp_path, monkeypatch):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    rng = np.random.default_rng(9)
    path = tmp_path / "input.parquet"
    pq.write_table(pa.table({"data": rng.normal(size=(256, 1, 512)).tolist()}), path)
    monkeypatch.setattr(prep, "CAUKER_SHA", prep.sha(path))
    monkeypatch.setattr(
        prep, "aiono_batches", lambda seed: ([rng.normal(size=(256, 512))], "fixture")
    )
    taxonomy = tmp_path / "taxonomy.json"
    taxonomy.write_text(json.dumps({f"ds-{i}": {} for i in range(8)}))
    for i in range(8):
        rows = rng.normal(size=(2, 8192))
        table = pa.table({"target": [rows.tolist() if i % 2 else rows[0].tolist()]})
        with pa.ipc.new_stream(str(tmp_path / f"ds-{i}.arrow"), table.schema) as s:
            s.write_table(table)

    def fixture(remote, dest):
        if dest.suffix == ".parquet":
            return path
        return tmp_path / dest.name

    monkeypatch.setattr(prep, "fetch", fixture)
    out = tmp_path / "pools"
    prep.prepare(tmp_path, out, 42, 8, 256)
    fit, test = (np.load(out / f"{k}.npy") for k in ("fit", "test"))
    assert fit.shape[1] == test.shape[1] == 514
    assert set(fit[:, -1]).isdisjoint(test[:, -1])
    assert np.load(out / "boom.npy").shape[1] == 512

    from lenepa_pilot.data import CorpusWindows

    paired = CorpusWindows("combined", out, 512, 256, 42)
    assert paired.counts == {"cauker": 64, "aiono": 64, "boom": 128}
    assert np.array_equal(paired.batch_at(10), paired.batch_at(10))
    assert not np.array_equal(paired.batch_at(10), paired.batch_at(11))
    assert paired.batch_at(10).shape == (256, 1, 512)
    (out / "boom.npy").write_bytes(b"modified")
    with pytest.raises(ValueError, match="Checksum"):
        CorpusWindows("boom", out, 512, 256, 42)


def test_no_future_in_training_scale():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(4, 512))
    x[0, :80] = 100
    y = prep.prefix_scale(x)
    x[:, 80:] += 1e6
    assert np.isfinite(y).all()
    assert np.array_equal(prep.prefix_scale(x)[:, :80], y[:, :80])
    assert not y[0, :80].any()


def test_p0_screening():
    pytest.importorskip("losses")
    from lenepa_pilot.p0.pools import unique

    x = np.arange(512.0)
    y = np.stack([x, x, x * 0 + 12345678.9, x * np.nan])
    stats = {}
    assert unique(y, set(), 10, stats).tolist() == [0]
    assert stats["invalid"] == stats["compared"] == 2
    assert stats["within_batch"] == 1
    # Pilot future-mean probes used precisely this observed-only z transform.
    prior, _ = prep.normalized(np.c_[y[:1], np.ones((1, 64))], Counter(), set())
    import hashlib

    assert not len(unique(y[:1], {hashlib.sha256(prior[0].tobytes()).digest()}, 10))

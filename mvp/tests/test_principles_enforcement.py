from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from chantless import config as cfgmod, pipeline
from chantless.env.protocol import Task


def test_freeze_and_exam_refuse_ungated_promotion_unless_opted_in(tmp_path: Path):
    stats_cfg = cfgmod.StatsConfig()
    assert stats_cfg.allow_ungated_promotion is False
    assert cfgmod.StatsConfig(allow_ungated_promotion=True).allow_ungated_promotion is True

    r = pipeline.Run.__new__(pipeline.Run)
    r.dir = tmp_path
    r.cfg = {"stats": {"allow_small_pool": True}}
    (tmp_path / "search_result.json").write_text(
        json.dumps({"mask": {"groups": {}}, "weights": "src.gguf", "gate_on_record": False}),
        encoding="utf-8",
    )

    with pytest.raises(RuntimeError, match="gate_on_record=False"):
        r.phase_freeze()
    with pytest.raises(RuntimeError, match="gate_on_record=False"):
        r.phase_exam()

    r.cfg = {"stats": {"allow_small_pool": True, "allow_ungated_promotion": True}}
    sr = r._check_gated_promotion("freeze")
    assert sr is not None and sr["gate_on_record"] is False

    (tmp_path / "search_result.json").write_text(
        json.dumps({"mask": {"groups": {}}, "weights": "src.gguf", "gate_on_record": True}),
        encoding="utf-8",
    )
    r.cfg = {"stats": {"allow_small_pool": True}}
    sr_ok = r._check_gated_promotion("exam")
    assert sr_ok is not None and sr_ok["gate_on_record"] is True


def test_seed_source_scores_excludes_exam_split_ids(tmp_path: Path):
    ids_p = tmp_path / "ids.json"
    npy_p = tmp_path / "vals.npy"
    ids_p.write_text(json.dumps([{"id": "t0"}, {"id": "t1"}, {"id": "ex0"}]), encoding="utf-8")
    np.save(npy_p, np.array([1.25, -0.5, 2.0], dtype=np.float64))

    scored_ids: list[str] = []
    seeded: dict[str, dict[str, float]] = {}
    logs: list[str] = []

    r = pipeline.Run.__new__(pipeline.Run)
    r.src = "src.gguf"
    r.scorer = object()
    r.log = logs.append
    r.by_id = {
        "p:t0": Task(id="p:t0", family="f0", split="search", prompt="a", meta={}),
        "p:t1": Task(id="p:t1", family="f1", split="select", prompt="b", meta={}),
        "p:ex0": Task(id="p:ex0", family="f2", split="exam", prompt="c", meta={}),
    }
    r.env = SimpleNamespace(
        score=lambda tasks, m, sc: (
            scored_ids.extend(t.id for t in tasks),
            {t.id: {"p:t0": 1.25, "p:t1": -0.5, "p:ex0": 2.0}[t.id] for t in tasks},
        )[1]
    )
    r.ev = SimpleNamespace(seed=lambda src, rec: seeded.setdefault(src, dict(rec)))

    r._seed_source_scores({"files": [{"prefix": "p", "ids": str(ids_p), "npy": str(npy_p)}], "check": 10})

    assert "p:ex0" not in scored_ids
    assert set(scored_ids) == {"p:t0", "p:t1"}
    assert set(seeded["src.gguf"]) == {"p:t0", "p:t1"}
    assert any("dropped 1 exam-split" in msg for msg in logs)

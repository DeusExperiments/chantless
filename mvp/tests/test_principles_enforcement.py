from __future__ import annotations

import json
from pathlib import Path

import pytest

from chantless import config as cfgmod, pipeline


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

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


def test_search_oneshot_respect_floors_defaults_true(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import chantless.oneshot as oneshot_mod

    assert cfgmod.LearnerConfig().respect_floors is True

    groups = {
        "blk.0.ffn": {"quantizable": ["blk.0.ffn_up.weight"], "fixed": [], "bytes": 1000, "ne0": 256, "min_ne0": 256, "droppable": True, "no_drop": False},
    }
    init = {
        "schema": "chantless.mask/v3",
        "source": {"repo": "r", "revision": "rev", "gguf_sha256": "0"},
        "mode": "preserve",
        "groups": {"blk.0.ffn": {"tier": "BF16"}},
        "floors": {"blk.0.ffn": {"min_tier": "Q4_K", "drop_ok": False}},
    }

    captured_solos: list[set[tuple[str, str]]] = []

    class _Stop(RuntimeError):
        pass

    def fake_solve(*args, **kwargs):
        solo = kwargs["solo"] if "solo" in kwargs else next(a for a in args if isinstance(a, dict) and any(isinstance(k, tuple) for k in a))
        captured_solos.append(set(solo.keys()))
        raise _Stop()

    def _run_with_lc(lc: dict) -> set[tuple[str, str]]:
        rdir = tmp_path / f"run_{len(captured_solos)}"
        (rdir / "probe" / "sanity").mkdir(parents=True)
        (rdir / "sanity").mkdir(parents=True)
        (rdir / "sanity" / "uniform.json").write_text(json.dumps({"Q4_K": {"bytes": 250}}), encoding="utf-8")
        (rdir / "proxy").mkdir(parents=True)
        (rdir / "proxy" / "base_task.json").write_text(
            json.dumps({"trajs": [{"n_tgt": 4, "kl": 0.0, "nll_src": 1.0, "nll_cand": 1.0}]}),
            encoding="utf-8",
        )
        base_m = pipeline.mk.new_mask(groups, "BF16", init["source"], "preserve")
        for tier, kl_val in (("Q8_0", 0.005), ("Q4_K", 0.01), ("IQ3_S", 0.05), ("drop", 0.5)):
            key = pipeline.bmod.mask_key(pipeline.mk.apply(base_m, "blk.0.ffn", tier))
            (rdir / "probe" / "sanity" / f"p-{key}-task.json").write_text(
                json.dumps({"trajs": [{"n_tgt": 4, "kl": kl_val, "nll_src": 1.0, "nll_cand": 1.0 + kl_val}]}),
                encoding="utf-8",
            )
        r = pipeline.Run.__new__(pipeline.Run)
        r.dir = rdir
        r.groups = groups
        r.ladder = ["BF16", "Q8_0", "Q4_K", "IQ3_S"]
        r.mode = "preserve"
        r.classifier = False
        r.src = str(tmp_path / "src.gguf")
        r.probe_src = r.src
        r.info = {"arch": "qwen3", "n_layer": 1}
        r.cfg = {"proxy": {}, "learner": lc}
        r.log = lambda _m: None
        r._source_pin = lambda: init["source"]
        r.stores = lambda: {"task": {}}
        r.build_and_audit = lambda *a, **kw: None
        r.tc = SimpleNamespace()
        r.ev = None
        r.dead_tensors = []
        r.uniform_mask = lambda b, t: pipeline.mk.apply(b, "blk.0.ffn", t)

        monkeypatch.setattr(pipeline.gguf_ops, "ffn_widths", lambda _p: {})
        monkeypatch.setattr(pipeline, "_SliceCacheBuilder", lambda *a, **kw: SimpleNamespace(cleanup=lambda: None))
        class _FakeBM:
            def __call__(self, *a, **kw):
                return 1000
            def calibrate(self, *a, **kw):
                return None
            def base_bytes(self):
                return 1000
            def group_bytes(self, g, t):
                return {"BF16": 1000, "Q8_0": 500, "Q4_K": 250, "IQ3_S": 180, "drop": 0}[t]
            def lazy_bytes(self, *a, **kw):
                return 0
            def mask_bytes(self, *a, **kw):
                return 400

        monkeypatch.setattr(oneshot_mod, "ByteModel", lambda *a, **kw: _FakeBM())
        monkeypatch.setattr(oneshot_mod, "solve", fake_solve)
        P = SimpleNamespace(
            probe=lambda m, want: {},
            work=rdir / "probe" / "sanity",
            stores=[SimpleNamespace(kind="kl", name="task", weight=1.0)],
            builder=None,
        )
        with pytest.raises(_Stop):
            r._search_oneshot(P, init, lc)
        return captured_solos[-1]

    solo_default = _run_with_lc({"algo": "oneshot", "target_bytes": 400, "oneshot_tiers": ["Q8_0", "Q4_K", "IQ3_S"], "allow_drop": True})
    assert ("blk.0.ffn", "IQ3_S") not in solo_default
    assert ("blk.0.ffn", "drop") not in solo_default
    assert ("blk.0.ffn", "Q4_K") in solo_default

    solo_false = _run_with_lc({"algo": "oneshot", "target_bytes": 400, "oneshot_tiers": ["Q8_0", "Q4_K", "IQ3_S"], "allow_drop": True, "respect_floors": False})
    assert ("blk.0.ffn", "IQ3_S") in solo_false
    assert ("blk.0.ffn", "drop") in solo_false


def test_learn_run_generative_controls_complete_gating(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from chantless import kl, learn

    assert cfgmod.LearnSpecConfig(model="m.gguf", out_dir="out").controls_allow_partial is False
    assert cfgmod.LearnSpecConfig(model="m.gguf", out_dir="out", controls_allow_partial=True).controls_allow_partial is True

    model_p = tmp_path / "base.gguf"
    model_p.write_bytes(b"stub")

    monkeypatch.setattr(learn, "_tokenize_seq_lessons", lambda tc, m, rows, **kw: rows)
    monkeypatch.setattr(learn, "_load_replay_trajs", lambda tc, m, sp, **kw: [])
    monkeypatch.setattr(learn, "learn_gates_seq", lambda *a, **kw: (Path(a[4]).write_bytes(b"G"), {"off": 1})[1])
    monkeypatch.setattr(learn, "sha256", lambda p: "0")
    monkeypatch.setattr(kl, "write_trj", lambda p, recs: {"n_seq": len(recs), "n_targets": len(recs)})
    monkeypatch.setattr(
        kl,
        "traj_kl",
        lambda tc, mode, model, trj, store, out, *a, **kw: {
            "trajs": [{"nll_cand": 0.4 if "apprentice" in str(model) else 1.0}] * 10
        },
    )

    full_lessons = [
        {"pos_tokens": [1, 2, 3, 4], "pos_targets": [2, 3], "neg_tokens": [1, 2, 5, 6], "neg_targets": [2, 3]},
        {"pos_tokens": [10, 11, 12, 13], "pos_targets": [2, 3], "neg_tokens": [10, 11, 14, 15], "neg_targets": [2, 3]},
    ]
    pos_only_lessons = [
        {"pos_tokens": [1, 2, 3, 4], "pos_targets": [2, 3]},
        {"pos_tokens": [10, 11, 12, 13], "pos_targets": [2, 3]},
    ]

    def _run(tag_dir: str, lessons: list[dict], extra_learn: dict):
        logs: list[str] = []
        cfg = {
            "toolchain": {"llama_bin": str(tmp_path), "traj_kl": str(tmp_path / "tk"), "gpus": [""]},
            "learn": {
                "mode": "generative",
                "method": "gates_seq",
                "model": str(model_p),
                "out_dir": str(tmp_path / tag_dir),
                "lessons": lessons,
                "controls": True,
                **extra_learn,
            },
        }
        res = learn.run_generative(cfg, log=logs.append)
        return res, logs

    res_full, logs_full = _run("full", full_lessons, {})
    assert res_full["controls_complete"] is True
    assert res_full["controls_present"] == ["base", "empty", "flipped", "shuffled"]
    assert res_full["controls_missing"] == []
    assert res_full["accepted"] is True
    assert not any("partial controls" in m for m in logs_full)

    res_part, logs_part = _run("partial_default", pos_only_lessons, {})
    assert res_part["controls_complete"] is False
    assert res_part["controls_missing"] == ["flipped"]
    assert res_part["accepted"] is False
    assert any("partial controls" in m for m in logs_part)

    res_opt, logs_opt = _run("partial_optin", pos_only_lessons, {"controls_allow_partial": True})
    assert res_opt["controls_complete"] is False
    assert res_opt["controls_missing"] == ["flipped"]
    assert res_opt["accepted"] is True
    assert any("partial controls" in m for m in logs_opt)

    res_off, logs_off = _run("controls_off", full_lessons, {"controls": False})
    assert res_off["controls_complete"] is False
    assert res_off["controls_missing"] == ["empty", "flipped", "shuffled"]
    assert res_off["accepted"] is False
    assert any("partial controls" in m for m in logs_off)


def test_cli_out_mask_fallback_refuses_ungated_promotion_unless_opted_in(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import sys
    from chantless import cli

    run_dir = tmp_path / "run_cli"
    run_dir.mkdir()
    (run_dir / "search_result.json").write_text(
        json.dumps({"mask": {"schema": "chantless.mask/v3", "groups": {}}, "weights": "src.gguf", "gate_on_record": False}),
        encoding="utf-8",
    )

    def _invoke(allow_ungated: bool, out_path: Path):
        cfg = {"stats": {"allow_small_pool": True, "allow_ungated_promotion": allow_ungated}}
        fake_run = pipeline.Run.__new__(pipeline.Run)
        fake_run.dir = run_dir
        fake_run.cfg = cfg
        fake_run.run_phases = lambda upto=None: None

        monkeypatch.setattr(cli, "_load_validated", lambda _p, _cmd, _ov=None: SimpleNamespace(to_raw_dict=lambda: cfg))
        monkeypatch.setattr(cli, "Run", lambda _cfg: fake_run)
        monkeypatch.setattr(cli.os, "setpgrp", lambda: None)
        monkeypatch.setattr(cli.signal, "signal", lambda *a, **kw: None)
        monkeypatch.setattr(sys, "argv", ["chantless", "extract", "--config", "cfg.yaml", "--upto", "search", "--out-mask", str(out_path)])
        cli.main()

    out_blocked = tmp_path / "blocked.mask.json"
    with pytest.raises(RuntimeError, match="out-mask: refusing promotion with gate_on_record=False"):
        _invoke(False, out_blocked)
    assert not out_blocked.exists()

    out_allowed = tmp_path / "allowed.mask.json"
    _invoke(True, out_allowed)
    assert out_allowed.exists()
    assert json.loads(out_allowed.read_text(encoding="utf-8"))["schema"] == "chantless.mask/v3"


def test_split_guard_pre_exam_and_single_use(tmp_path: Path):
    tasks = [
        Task(id="s0", family="f0", split="search", prompt="p", meta={}),
        Task(id="sel0", family="f1", split="select", prompt="p", meta={}),
        Task(id="ex0", family="f2", split="exam", prompt="p", meta={}),
    ]
    sg = pipeline.SplitGuard(tasks)
    assert [t.id for t in sg.get("search")] == ["s0"]
    assert [t.id for t in sg.get("select")] == ["sel0"]
    for phase in ("prepare", "pool", "aa", "proxy", "sanity", "search", "freeze"):
        sg.phase = phase
        with pytest.raises(PermissionError, match="exam"):
            sg.get("exam")
    sg.phase = "exam"
    assert [t.id for t in sg.get("exam")] == ["ex0"]

    r = pipeline.Run.__new__(pipeline.Run)
    r.dir = tmp_path
    r.cfg = {}
    (tmp_path / "gates").mkdir()
    (tmp_path / "gates" / "exam.json").write_text("{}", encoding="utf-8")
    with pytest.raises(RuntimeError, match="already spent"):
        r.phase_exam()


def test_receipt_toolchain_sha_mismatch_rejected(tmp_path: Path):
    tk = tmp_path / "traj-kl"
    tk.write_bytes(b"binary-v1")
    r = pipeline.Run.__new__(pipeline.Run)
    r.dir = tmp_path
    r.cfg = {"toolchain": {"traj_kl": str(tk)}}
    (tmp_path / "run.json").write_text(
        json.dumps({"pins": {"traj_kl_sha256": pipeline.sha256_file(tk)}}),
        encoding="utf-8",
    )
    r._verify_pinned_toolchain()

    tk.write_bytes(b"binary-v2-tampered")
    with pytest.raises(RuntimeError, match="traj_kl sha256"):
        r._verify_pinned_toolchain()


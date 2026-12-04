"""Real-artifact parity tests for Qwen4-35B-A3B (`qwen4exp`) against compiled `llama-qwen4exp`."""
from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np
import pytest
import torch

from chantless import builder, gguf_ops, lattice, learn, mask as mk, runtime, vocab

ROOT = Path(__file__).resolve().parents[2]


def _pack_str(s: str | bytes) -> bytes:
    b = s.encode("utf-8") if isinstance(s, str) else s
    return struct.pack("<Q", len(b)) + b


def _pack_kv_str(v: str) -> tuple[int, bytes]:
    return 8, _pack_str(v)


def _pack_kv_u32(v: int) -> tuple[int, bytes]:
    return 4, struct.pack("<I", int(v))


def _pack_kv_f32(v: float) -> tuple[int, bytes]:
    return 6, struct.pack("<f", float(v))


def _pack_kv_arr(elem_t: int, fmt: str, vals: list) -> tuple[int, bytes]:
    return 9, struct.pack("<IQ", elem_t, len(vals)) + struct.pack(f"<{len(vals)}{fmt}", *vals)


def _pack_kv_str_arr(vals: list[bytes]) -> tuple[int, bytes]:
    return 9, struct.pack("<IQ", 8, len(vals)) + b"".join(_pack_str(v) for v in vals)


def _f32_to_bf16(a: np.ndarray) -> bytes:
    u32 = np.ascontiguousarray(a, dtype=np.float32).view(np.uint32)
    return ((u32 + 0x7FFF + ((u32 >> 16) & 1)) >> 16).astype(np.uint16).tobytes()


def _write_gguf(path: Path, kvs: list[tuple[str, tuple[int, bytes]]], tensors: list[tuple[str, list[int], int, bytes]]) -> None:
    align = 32
    kv_buf = bytearray()
    for k, (vt, raw) in kvs:
        kv_buf += _pack_str(k) + struct.pack("<I", vt) + raw
    ti = bytearray()
    off = 0
    offs = []
    for name, dims, tt, raw in tensors:
        ti += _pack_str(name) + struct.pack("<I", len(dims)) + struct.pack(f"<{len(dims)}Q", *dims) + struct.pack("<IQ", tt, off)
        offs.append(off)
        off = (off + len(raw) + align - 1) // align * align
    with open(path, "wb") as f:
        f.write(b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kvs)))
        f.write(kv_buf)
        f.write(ti)
        pos = f.tell()
        f.write(b"\0" * ((pos + align - 1) // align * align - pos))
        base = f.tell()
        for (_, _, _, raw), o in zip(tensors, offs):
            pad = o - (f.tell() - base)
            if pad:
                f.write(b"\0" * pad)
            f.write(raw)
        pos = f.tell()
        f.write(b"\0" * ((pos + align - 1) // align * align - pos))


def _resolve_qwen4_tc() -> runtime.Toolchain | None:
    lbin = ROOT / ".local/toolchain/llama-qwen4exp/build/bin"
    tbin = ROOT / ".local/toolchain/bin"
    if (lbin / "llama-quantize").exists() and (tbin / "traj-kl").exists():
        return runtime.Toolchain(lbin, tbin / "traj-kl", [""])
    return None


def _build_mini_qwen4_fixture(tmp_path: Path) -> tuple[Path, dict]:
    rng = np.random.default_rng(7)
    n_layer = 4
    n_embd = 64
    hc = 4
    hc_low = 16
    n_head = 4
    n_head_kv = 2
    head_dim = 32
    rope_dim = 16
    idx_heads = 2
    idx_dim = 32
    idx_top_k = 16
    kpool = 4
    ssm_k_heads = 2
    ssm_v_heads = 4
    ssm_dim = 16
    ssm_conv = 4
    n_expert = 8
    n_expert_used = 2
    n_ff_exp = 64
    n_ff_shexp = 64
    ple_head_dim = 16
    ple_ngram = 3
    ple_hpg = 2
    ple_n_heads = (ple_ngram - 1) * ple_hpg  # 4
    ple_dim = ple_n_heads * ple_head_dim     # 64
    ple_conv = 4
    ple_vocabs = [37, 41, 43, 47]
    ple_offsets = [0, 37, 78, 121]
    ple_rows = sum(ple_vocabs)               # 168
    ple_mults = [1315423911, 2654435761, 2246822519]

    v_size = 64
    tokens = [f"tok{i}".encode() for i in range(v_size)]
    ttypes = [3 if i < 2 else 1 for i in range(v_size)]
    eos_id = 1

    kvs = [
        ("general.architecture", _pack_kv_str("qwen4exp")),
        ("general.alignment", _pack_kv_u32(32)),
        ("qwen4exp.block_count", _pack_kv_u32(n_layer)),
        ("qwen4exp.context_length", _pack_kv_u32(128)),
        ("qwen4exp.embedding_length", _pack_kv_u32(n_embd)),
        ("qwen4exp.embedding_length_per_layer_input", _pack_kv_u32(ple_head_dim)),
        ("qwen4exp.attention.head_count", _pack_kv_u32(n_head)),
        ("qwen4exp.attention.head_count_kv", _pack_kv_u32(n_head_kv)),
        ("qwen4exp.attention.key_length", _pack_kv_u32(head_dim)),
        ("qwen4exp.attention.value_length", _pack_kv_u32(head_dim)),
        ("qwen4exp.attention.layer_norm_rms_epsilon", _pack_kv_f32(1e-6)),
        ("qwen4exp.attention.recurrent_layers", _pack_kv_arr(7, "?", [True, True, True, False])),
        ("qwen4exp.attention.compress_ratios", _pack_kv_arr(4, "I", [0, 0, 0, kpool])),
        ("qwen4exp.attention.indexer.head_count", _pack_kv_u32(idx_heads)),
        ("qwen4exp.attention.indexer.key_length", _pack_kv_u32(idx_dim)),
        ("qwen4exp.attention.indexer.top_k", _pack_kv_u32(idx_top_k)),
        ("qwen4exp.full_attention_interval", _pack_kv_u32(4)),
        ("qwen4exp.hyper_connection.count", _pack_kv_u32(hc)),
        ("qwen4exp.hyper_connection.low_rank", _pack_kv_u32(hc_low)),
        ("qwen4exp.expert_count", _pack_kv_u32(n_expert)),
        ("qwen4exp.expert_used_count", _pack_kv_u32(n_expert_used)),
        ("qwen4exp.expert_feed_forward_length", _pack_kv_u32(n_ff_exp)),
        ("qwen4exp.expert_shared_feed_forward_length", _pack_kv_u32(n_ff_shexp)),
        ("qwen4exp.ple.layers", _pack_kv_arr(4, "I", [1])),
        ("qwen4exp.ple.ngram_size", _pack_kv_u32(ple_ngram)),
        ("qwen4exp.ple.heads_per_ngram", _pack_kv_u32(ple_hpg)),
        ("qwen4exp.ple.conv_kernel", _pack_kv_u32(ple_conv)),
        ("qwen4exp.ple.eos_token_id", _pack_kv_u32(eos_id)),
        ("qwen4exp.ple.head_vocab_sizes", _pack_kv_arr(10, "Q", ple_vocabs)),
        ("qwen4exp.ple.head_offsets", _pack_kv_arr(10, "Q", ple_offsets)),
        ("qwen4exp.ple.layer_multipliers", _pack_kv_arr(10, "Q", ple_mults)),
        ("qwen4exp.rope.dimension_count", _pack_kv_u32(rope_dim)),
        ("qwen4exp.rope.dimension_sections", _pack_kv_arr(4, "I", [3, 3, 2, 0])),
        ("qwen4exp.rope.freq_base", _pack_kv_f32(10000.0)),
        ("qwen4exp.ssm.conv_kernel", _pack_kv_u32(ssm_conv)),
        ("qwen4exp.ssm.group_count", _pack_kv_u32(ssm_k_heads)),
        ("qwen4exp.ssm.inner_size", _pack_kv_u32(ssm_v_heads * ssm_dim)),
        ("qwen4exp.ssm.state_size", _pack_kv_u32(ssm_dim)),
        ("qwen4exp.ssm.time_step_rank", _pack_kv_u32(ssm_v_heads)),
        ("tokenizer.ggml.model", _pack_kv_str("gpt2")),
        ("tokenizer.ggml.tokens", _pack_kv_str_arr(tokens)),
        ("tokenizer.ggml.token_type", _pack_kv_arr(5, "i", ttypes)),
        ("tokenizer.ggml.merges", _pack_kv_str_arr([])),
        ("tokenizer.ggml.bos_token_id", _pack_kv_u32(0)),
        ("tokenizer.ggml.eos_token_id", _pack_kv_u32(eos_id)),
    ]

    def bf16(shape, scale=0.05):
        return _f32_to_bf16(rng.normal(0.0, scale, size=shape).astype(np.float32))

    def f32(shape, val=None, scale=0.05):
        if val is not None:
            return np.full(shape, val, dtype=np.float32).tobytes()
        return rng.normal(0.0, scale, size=shape).astype(np.float32).tobytes()

    hc_dim = hc * n_embd
    qkv_dim = 2 * ssm_k_heads * ssm_dim + ssm_v_heads * ssm_dim
    v_dim = ssm_v_heads * ssm_dim

    tensors: list[tuple[str, list[int], int, bytes]] = [
        ("token_embd.weight", [n_embd, v_size], 30, bf16((v_size, n_embd))),
        ("output.weight", [n_embd, v_size], 30, bf16((v_size, n_embd))),
        ("per_layer_token_embd.weight", [ple_head_dim, ple_rows], 30, bf16((ple_rows, ple_head_dim))),
        ("output_hc_norm.weight", [hc_dim], 0, f32((hc_dim,), val=1.0)),
        ("output_hc_down.weight", [hc_dim, hc_low], 30, bf16((hc_low, hc_dim))),
        ("output_hc_up.weight", [hc_low, hc_dim], 30, bf16((hc_dim, hc_low))),
    ]

    for il in range(n_layer):
        p = f"blk.{il}."
        tensors += [
            (p + "hc_attn_norm.weight", [hc_dim], 0, f32((hc_dim,), val=1.0)),
            (p + "hc_attn_down_inject.weight", [hc_dim, hc_low + hc], 30, bf16((hc_low + hc, hc_dim))),
            (p + "hc_attn_up.weight", [hc_low, hc_dim], 30, bf16((hc_dim, hc_low))),
            (p + "hc_ffn_norm.weight", [hc_dim], 0, f32((hc_dim,), val=1.0)),
            (p + "hc_ffn_down_inject.weight", [hc_dim, hc_low + hc], 30, bf16((hc_low + hc, hc_dim))),
            (p + "hc_ffn_up.weight", [hc_low, hc_dim], 30, bf16((hc_dim, hc_low))),
        ]
        if il < 3:
            tensors += [
                (p + "attn_qkv_gate.weight", [n_embd, qkv_dim + v_dim], 30, bf16((qkv_dim + v_dim, n_embd))),
                (p + "ssm_beta_alpha.weight", [n_embd, 2 * ssm_v_heads], 30, bf16((2 * ssm_v_heads, n_embd))),
                (p + "ssm_conv1d.weight", [ssm_conv, qkv_dim], 0, f32((qkv_dim, ssm_conv))),
                (p + "ssm_a", [ssm_v_heads], 0, f32((ssm_v_heads,), val=-0.5)),
                (p + "ssm_dt.bias", [ssm_v_heads], 0, f32((ssm_v_heads,), val=-0.2)),
                (p + "ssm_norm.weight", [ssm_dim], 0, f32((ssm_dim,), val=1.0)),
                (p + "ssm_out.weight", [v_dim, n_embd], 30, bf16((n_embd, v_dim))),
            ]
        else:
            tensors += [
                (p + "attn_q.weight", [n_embd, 2 * head_dim * n_head], 30, bf16((2 * head_dim * n_head, n_embd))),
                (p + "attn_k.weight", [n_embd, head_dim * n_head_kv], 30, bf16((head_dim * n_head_kv, n_embd))),
                (p + "attn_v.weight", [n_embd, head_dim * n_head_kv], 30, bf16((head_dim * n_head_kv, n_embd))),
                (p + "attn_output.weight", [head_dim * n_head, n_embd], 30, bf16((n_embd, head_dim * n_head))),
                (p + "attn_q_norm.weight", [head_dim], 0, f32((head_dim,), val=1.0)),
                (p + "attn_k_norm.weight", [head_dim], 0, f32((head_dim,), val=1.0)),
                (p + "indexer.q_proj.weight", [n_embd, idx_heads * idx_dim], 30, bf16((idx_heads * idx_dim, n_embd))),
                (p + "indexer.k_proj.weight", [n_embd, idx_dim], 30, bf16((idx_dim, n_embd))),
                (p + "indexer.q_norm.weight", [idx_dim], 0, f32((idx_dim,), val=1.0)),
                (p + "indexer.k_norm.weight", [idx_dim], 0, f32((idx_dim,), val=1.0)),
            ]
        if il == 1:
            tensors += [
                (p + "ple_key.weight", [ple_dim, hc_dim], 30, bf16((hc_dim, ple_dim))),
                (p + "ple_value.weight", [ple_dim, n_embd], 30, bf16((n_embd, ple_dim))),
                (p + "ple_norm_key.weight", [hc_dim], 0, f32((hc_dim,), val=1.0)),
                (p + "ple_norm_query.weight", [hc_dim], 0, f32((hc_dim,), val=1.0)),
                (p + "ple_norm_conv.weight", [hc_dim], 0, f32((hc_dim,), val=1.0)),
                (p + "ple_conv1d.weight", [ple_conv, hc_dim], 30, bf16((hc_dim, ple_conv))),
            ]
        tensors += [
            (p + "ffn_gate_inp.weight", [n_embd, n_expert], 0, f32((n_expert, n_embd))),
            (p + "ffn_gate_exps.weight", [n_embd, n_ff_exp, n_expert], 30, bf16((n_expert, n_ff_exp, n_embd))),
            (p + "ffn_up_exps.weight", [n_embd, n_ff_exp, n_expert], 30, bf16((n_expert, n_ff_exp, n_embd))),
            (p + "ffn_down_exps.weight", [n_ff_exp, n_embd, n_expert], 30, bf16((n_expert, n_embd, n_ff_exp))),
            (p + "ffn_gate_inp_shexp.weight", [n_embd, 1], 0, f32((1, n_embd))),
            (p + "ffn_gate_shexp.weight", [n_embd, n_ff_shexp], 30, bf16((n_ff_shexp, n_embd))),
            (p + "ffn_up_shexp.weight", [n_embd, n_ff_shexp], 30, bf16((n_ff_shexp, n_embd))),
            (p + "ffn_down_shexp.weight", [n_ff_shexp, n_embd], 30, bf16((n_embd, n_ff_shexp))),
        ]

    src = tmp_path / "mini-qwen4-bf16.gguf"
    _write_gguf(src, kvs, tensors)
    return src, {"n_layer": n_layer, "n_expert": n_expert, "n_ff_exp": n_ff_exp, "v_size": v_size}


def _write_traj(path: Path, toks: list[int], tgts: list[int]) -> None:
    with open(path, "wb") as f:
        f.write(b"TRJ1" + struct.pack("<I", 1))
        f.write(struct.pack("<II", len(toks), len(tgts)))
        f.write(struct.pack(f"<{len(toks)}i", *toks))
        f.write(struct.pack(f"<{len(tgts)}I", *tgts))


def test_qwen4exp_student_parity_switches_and_var_widths(tmp_path: Path):
    tc = _resolve_qwen4_tc()
    if tc is None:
        pytest.skip("local .local/toolchain/llama-qwen4exp not built")

    src, dims = _build_mini_qwen4_fixture(tmp_path)
    toks = [0, 5, 12, 19, 7, 1, 9, 23, 31, 4]
    tgts = [1, 2, 3, 4, 6, 7, 8, 9]
    traj = tmp_path / "t.bin"
    _write_traj(traj, toks, tgts)

    # 1. Run llama-qwen4exp traj-kl in base mode to get exact reference log-probs
    store = tmp_path / "store"
    store.mkdir()
    res_base = tmp_path / "base.json"
    import subprocess
    p = subprocess.run(
        [str(tc.traj_kl), "--mode", "base", "-m", str(src), "--traj", str(traj), "--store", str(store), "--out", str(res_base), "--threads", "4"],
        capture_output=True, text=True,
    )
    assert p.returncode == 0, p.stderr + p.stdout
    ref_lp = np.fromfile(store / "base_0.f16", dtype=np.float16).reshape(len(tgts), dims["v_size"]).astype(np.float32)

    # 2. Run PyTorch Qwen4ExpStudent on the exact same GGUF and verify logit parity
    art = lattice.Artifact(str(src))
    try:
        student, _ = learn.build_student(art, None, [], str(tc.llama_bin), device="cpu")
    finally:
        art.close()
    with torch.no_grad():
        logits = student(torch.tensor([toks], dtype=torch.long)).logits[0]  # [L, V]
        stu_lp = torch.log_softmax(logits[[t - 1 for t in tgts]].float(), dim=-1).numpy()

    max_diff = float(np.max(np.abs(stu_lp - ref_lp)))
    print(f"Qwen4ExpStudent vs llama-qwen4exp max_abs_logprob_diff={max_diff:.6e}")
    assert max_diff < 5e-3, f"Qwen4ExpStudent vs llama-qwen4exp max log-prob diff={max_diff:.6f}"

    # 3. Verify +0 B up_row_zero switches match identically between PyTorch student and rebuilt GGUF
    groups, _ = gguf_ops.adapter_from_gguf(src)
    dead = np.arange(0, 16, dtype=np.int64)
    mask_sw = mk.new_mask(groups, "BF16", {"repo": "test", "revision": "0", "gguf_sha256": "0"})
    mask_sw["apprentice"] = {
        "switch_mode": "up_row_zero",
        "switches": {"3": mk.pack_bitmap(dead, dims["n_ff_exp"])},
    }
    sw_gguf = tmp_path / "sw.gguf"
    br = builder.Builder(tc, str(src), groups, None, tmp_path / "work", threads=4, quantize_shards=1).build(mask_sw, sw_gguf)
    assert br.core_bytes is not None and br.core_bpw is not None

    # Compare rebuilt switched GGUF in llama-qwen4exp vs student with switched rows zeroed
    store_sw = tmp_path / "store_sw"
    store_sw.mkdir()
    p2 = subprocess.run(
        [str(tc.traj_kl), "--mode", "base", "-m", str(sw_gguf), "--traj", str(traj), "--store", str(store_sw), "--out", str(tmp_path / "sw.json"), "--threads", "4"],
        capture_output=True, text=True,
    )
    assert p2.returncode == 0, p2.stderr + p2.stdout
    ref_sw_lp = np.fromfile(store_sw / "base_0.f16", dtype=np.float16).reshape(len(tgts), dims["v_size"]).astype(np.float32)

    art_sw = lattice.Artifact(str(sw_gguf))
    try:
        student_sw, _ = learn.build_student(art_sw, None, [], str(tc.llama_bin), device="cpu")
    finally:
        art_sw.close()
    with torch.no_grad():
        logits_sw = student_sw(torch.tensor([toks], dtype=torch.long)).logits[0]
        stu_sw_lp = torch.log_softmax(logits_sw[[t - 1 for t in tgts]].float(), dim=-1).numpy()
    assert float(np.max(np.abs(stu_sw_lp - ref_sw_lp))) < 5e-3
    assert float(np.max(np.abs(ref_sw_lp - ref_lp))) > 1e-4, "switches had no effect!"

    # 4. Verify variable per-layer expert widths ([64, 32, 64, 32]) + expert pruning (8 -> 4) on patched llama-qwen4exp
    mask_vw = mk.new_mask(groups, "BF16", {"repo": "test", "revision": "0", "gguf_sha256": "0"})
    mask_vw["experts"] = {str(il): mk.pack_bitmap(np.arange(4), dims["n_expert"]) for il in range(dims["n_layer"])}
    mask_vw["widths"] = {"1": mk.pack_bitmap(np.arange(32), dims["n_ff_exp"]), "3": mk.pack_bitmap(np.arange(32), dims["n_ff_exp"])}
    vw_gguf = tmp_path / "vw.gguf"
    builder.Builder(tc, str(src), groups, None, tmp_path / "work2", threads=4, quantize_shards=1).build(mask_vw, vw_gguf)
    p3 = subprocess.run(
        [str(tc.traj_kl), "--mode", "kl", "-m", str(vw_gguf), "--traj", str(traj), "--store", str(store), "--out", str(tmp_path / "vw.json"), "--threads", "4"],
        capture_output=True, text=True,
    )
    assert p3.returncode == 0, p3.stderr + p3.stdout
    vw_res = json.loads((tmp_path / "vw.json").read_text())
    assert vw_res["n_tgt"] == len(tgts) and np.isfinite(vw_res["kl"])


def test_qwen4_pin_groups_tensors_and_target_core_bytes(tmp_path: Path) -> None:
    from chantless import config as cfgmod, oneshot, pipeline

    # 1. LearnerConfig validation: target_core_bytes + pin_groups + pin_tensors
    lc = cfgmod.LearnerConfig(
        algo="oneshot",
        target_core_bytes=11_200_000_000,
        pin_groups={"per_layer_token_embd": "IQ4_NL"},
        pin_tensors={"*.indexer.*_proj.weight": "BF16", "*_shexp.weight": "Q6_K"},
    )
    assert lc.target_core_bytes == 11_200_000_000
    with pytest.raises(ValueError, match="only one of learner.target_bytes or learner.target_core_bytes"):
        cfgmod.LearnerConfig(algo="oneshot", target_bytes=20_000_000_000, target_core_bytes=10_000_000_000)

    # 2. Mini fixture auto-pin lazy PLE + glob tensor expansion + exact lazy_group_bytes
    src, _dims = _build_mini_qwen4_fixture(tmp_path)
    groups, _ = gguf_ops.adapter_from_gguf(src)
    pg = pipeline.resolve_pinned_groups(groups)
    assert "per_layer_token_embd" in pg and pg["per_layer_token_embd"] in ("IQ4_NL", "BF16")
    with pytest.raises(ValueError, match="not allowed"):
        pipeline.resolve_pinned_groups(groups, {"per_layer_token_embd": "Q4_K"})

    pt = pipeline.resolve_pinned_tensors(groups, {
        "*.indexer.*_proj.weight": "BF16",
        "blk.1.ple_*.weight": "BF16",
        "*_shexp.weight": "Q6_K",
        "*.ssm_beta_alpha.weight": "Q8_0",
    })
    assert "blk.3.indexer.q_proj.weight" in pt and pt["blk.3.indexer.q_proj.weight"] == "BF16"
    assert "blk.1.ple_key.weight" in pt and pt["blk.1.ple_key.weight"] == "BF16"
    assert "blk.0.ffn_gate_shexp.weight" in pt and pt["blk.0.ffn_gate_shexp.weight"] == "Q6_K"
    assert "blk.0.ssm_beta_alpha.weight" in pt and pt["blk.0.ssm_beta_alpha.weight"] == "Q8_0"

    bm = oneshot.ByteModel(str(src), groups)
    lb = pipeline.lazy_group_bytes(bm, groups, pg)
    assert lb > 0

    # 3. If real Qwen4-35B-A3B header is cached locally, verify exact 11.52 GB lazy PLE & 172 pinned tensors
    real_hdr = Path(".local/qwen4-headers/Qwen4-35B-A3B-BF16.hdr.gguf")
    if real_hdr.exists():
        rgroups, _ = gguf_ops.adapter_from_gguf(real_hdr)
        rpg = pipeline.resolve_pinned_groups(rgroups)
        assert rpg == {"per_layer_token_embd": "IQ4_NL"}
        rpt = pipeline.resolve_pinned_tensors(rgroups, {
            "*.indexer.*_proj.weight": "BF16",
            "blk.1.ple_*.weight": "BF16",
            "*_shexp.weight": "Q6_K",
            "*.ssm_beta_alpha.weight": "Q8_0",
        })
        assert len(rpt) == 20 + 2 + 120 + 30
        rbm = oneshot.ByteModel(str(real_hdr), rgroups)
        rlb = pipeline.lazy_group_bytes(rbm, rgroups, rpg)
        assert 11_400_000_000 <= rlb <= 11_650_000_000, f"unexpected PLE lazy bytes: {rlb}"


def test_evaluator_external_source_and_jinja_mtp(tmp_path: Path, monkeypatch) -> None:
    from chantless import client as clmod, config as cfgmod, evaluator as evmod

    sc = cfgmod.ServingConfig(
        slots_per_gpu=4,
        ctx_per_slot=32768,
        cache_prompt=True,
        mtp_model="/models/mtp.gguf",
        source_url="http://127.0.0.1:8000",
        source_model="Qwen/Qwen4-35B-A3B-FP8",
    )
    assert sc.source_url == "http://127.0.0.1:8000" and sc.mtp_model == "/models/mtp.gguf"

    class _DummyEnv:
        name = "apprentice"
        classifier = False
        dialect = None

    class _DummyTC:
        gpus = ["0"]

    captured: list[dict] = []

    class _FakeLlamaServer:
        def __init__(self, tc, model, **kw):
            captured.append({"model": model, **kw})
            self.url = "http://127.0.0.1:9999"
            self.special = False
        def __enter__(self):
            return self
        def __exit__(self, *a):
            return False

    monkeypatch.setattr(evmod, "LlamaServer", _FakeLlamaServer)
    ev = evmod.Evaluator(
        _DummyTC(), _DummyEnv(), {"temperature": 0.7}, 4, 32768, "f16", tmp_path,
        mtp_model="/models/mtp.gguf",
        source_model_path="/models/src-bf16.gguf",
        source_url="http://127.0.0.1:8000",
        source_model_name="Qwen/Qwen4-35B-A3B-FP8",
    )
    with ev.servers("/models/src-bf16.gguf") as srvs:
        assert len(srvs) == 1 and isinstance(srvs[0], evmod.ExternalServer)
        assert srvs[0].url == "http://127.0.0.1:8000"
        assert srvs[0].model_name == "Qwen/Qwen4-35B-A3B-FP8"
    assert captured == []

    with ev.servers("/models/cand.gguf") as srvs:
        assert len(srvs) == 1 and srvs[0].url == "http://127.0.0.1:9999"
    assert len(captured) == 1
    assert "--jinja" in captured[0]["extra"]
    assert captured[0]["mtp_model"] == "/models/mtp.gguf"

    # Verify ChatClient sends "model" and omits llama.cpp-only cache_prompt for external servers
    sent_bodies: list[dict] = []

    class _FakeResp:
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def read(self): return json.dumps({"choices": [{"message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}]}).encode()

    def _fake_urlopen(req, timeout=None):
        sent_bodies.append(json.loads(req.data.decode()))
        return _FakeResp()

    monkeypatch.setattr(clmod.urllib.request, "urlopen", _fake_urlopen)
    cl = clmod.ChatClient("http://127.0.0.1:8000", {"temperature": 0.0}, model="Qwen/Qwen4-35B-A3B-FP8", is_external=True)
    cl.chat([{"role": "user", "content": "hi"}], seed=0, max_tokens=16)
    assert sent_bodies[0]["model"] == "Qwen/Qwen4-35B-A3B-FP8"
    assert "cache_prompt" not in sent_bodies[0]


def test_hotswap_probe_many_bit_for_bit_parity(tmp_path: Path) -> None:
    """Verify Prober.probe_many hot-swap matches full-file spliced probe() bit-for-bit in both KL and file_bytes."""
    from chantless import builder, mask as maskmod, prober as prmod

    tc = _resolve_qwen4_tc()
    if tc is None:
        pytest.skip("local .local/toolchain/llama-qwen4exp not built")

    src, _ = _build_mini_qwen4_fixture(tmp_path)
    traj = tmp_path / "t.bin"
    _write_traj(traj, [0, 5, 12, 19, 7, 1, 9, 23, 31, 4], [1, 2, 3, 4, 6, 7, 8, 9])
    store = tmp_path / "store"
    store.mkdir()
    import subprocess
    p = subprocess.run(
        [str(tc.traj_kl), "--mode", "base", "-m", str(src), "--traj", str(traj), "--store", str(store), "--out", str(tmp_path / "base.json"), "--threads", "4"],
        capture_output=True, text=True,
    )
    assert p.returncode == 0, p.stderr

    groups = gguf_ops.groups_from_inventory(gguf_ops.inventory(str(src)))
    base_m = maskmod.new_mask(groups, "BF16", {"repo": "test", "revision": "main"})
    b = builder.Builder(tc, str(src), groups, None, tmp_path / "build", threads=4)
    sp = builder.SpliceProbeBuilder.from_builder(b, base_m, ["Q8_0", "Q4_0"], ["BF16", "Q8_0", "Q4_0"], tmp_path / "tc", workers=2)

    q_groups = [g for g, info in groups.items() if info["quantizable"] and maskmod.tier_allowed(info, "Q4_0")][:4]
    masks = [maskmod.apply(base_m, g, tier) for g in q_groups for tier in ("Q8_0", "Q4_0")]

    # 1. Reference full-file probe() one by one
    p_ref = prmod.Prober(tc, sp, tmp_path / "ref_work", None, workers=1, scratch=tmp_path / "ref_scratch")
    p_ref.add_store(prmod.Store("task", str(traj), str(store), 8))
    ref_results = [p_ref.probe(m, ["task"]) for m in masks]

    # 2. Hot-swap batch probe_many() (single base model load, zero 100GB splices)
    p_hs = prmod.Prober(tc, sp, tmp_path / "hs_work", None, workers=1, scratch=tmp_path / "hs_scratch")
    p_hs.add_store(prmod.Store("task", str(traj), str(store), 8))
    hs_results = p_hs.probe_many(masks, ["task"])

    assert len(hs_results) == len(ref_results)
    for r_ref, r_hs in zip(ref_results, hs_results):
        assert r_hs.bytes == r_ref.bytes, f"file_bytes mismatch: {r_hs.bytes} vs {r_ref.bytes}"
        assert abs(r_hs.kl["task"] - r_ref.kl["task"]) < 1e-6, f"KL mismatch: {r_hs.kl['task']} vs {r_ref.kl['task']}"
        assert abs(r_hs.nll["task"] - r_ref.nll["task"]) < 1e-6
    # Verify zero spliced .gguf files were written into hs_scratch
    assert list((tmp_path / "hs_scratch").glob("*.gguf")) == []




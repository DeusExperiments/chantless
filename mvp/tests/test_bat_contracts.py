from __future__ import annotations

import http.server
import json
import math
import os
import shutil
import socketserver
import struct
import subprocess
import sys
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from chantless import (
    builder,
    cli,
    client,
    compare,
    config as cfgmod,
    detectors,
    doctor,
    evaluator,
    gguf_ops,
    kl,
    mask as mk,
    objectives,
    oneshot,
    pipeline,
    plan,
    prober,
    runtime,
    sanity,
    stats,
    vocab,
)
from chantless.env import bfcl, clsbench, codetasks, deepmath, families, protocol, sandbox

ROOT = Path(__file__).resolve().parents[2]


def _pack_kv_str(s: str | bytes) -> tuple[int, bytes]:
    b = s.encode("utf-8") if isinstance(s, str) else s
    return (8, struct.pack("<Q", len(b)) + b)


def _pack_kv_str_arr(items: list[bytes]) -> tuple[int, bytes]:
    out = bytearray(struct.pack("<IQ", 8, len(items)))
    for b in items:
        out += struct.pack("<Q", len(b)) + b
    return (9, bytes(out))


def _pack_kv_i32_arr(items: list[int]) -> tuple[int, bytes]:
    return (9, struct.pack("<IQ", 5, len(items)) + struct.pack(f"<{len(items)}i", *items))


def _write_minimal_gguf(path: Path, kvs: list[tuple[str, tuple[int, bytes]]]) -> Path:
    kv_buf = bytearray()
    for k, (vt, raw) in kvs:
        kb = k.encode("utf-8")
        kv_buf += struct.pack("<Q", len(kb)) + kb + struct.pack("<I", vt) + raw
    hdr = b"GGUF" + struct.pack("<IQQ", 3, 0, len(kvs)) + bytes(kv_buf)
    pad = (-len(hdr)) % 32
    path.write_bytes(hdr + b"\x00" * pad)
    return path


def _make_stub_hf_dir(dst: Path, *, dialect: str = "qwen3") -> Path:
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace

    dst.mkdir(parents=True, exist_ok=True)
    special = [
        "<unk>",
        "<|im_start|>",
        "<|im_end|>",
        "<think>",
        "</think>",
        "<tool_call>",
        "</tool_call>",
        "<|message_user|>",
        "<|message_model|>",
        "<|message_system|>",
        "<|message_tool|>",
        "<|content_text|>",
        "<|content_thought|>",
        "<|content_invoke_tool_json|>",
        "<|end_message|>",
    ]
    words = [
        "system", "user", "assistant", "tool", "You", "are", "helpful.", "Be",
        "Compute", "for", "7.", "Result", "is", "14.", "calc", "hi", "ok",
        "run_tests", "def", "f():", "return", "1", "pass", "done", "answer",
        '{"name":"calc","args":{"x":7}}',
        '{"name":"run_tests","arguments":{"code":"def f(): return 1"}}',
        '{"result":14}',
        '{"passed":true}',
    ]
    vocab_map = {tok: i for i, tok in enumerate(special + words)}
    tk = Tokenizer(WordLevel(vocab=vocab_map, unk_token="<unk>"))
    tk.pre_tokenizer = Whitespace()
    tk.save(str(dst / "tokenizer.json"))

    if dialect == "inkling2":
        chat_tpl = (
            "{%- for m in messages -%}"
            "{%- if m['role'] == 'system' -%}<|message_system|> <|content_text|> {{ m['content'] }} <|end_message|> "
            "{%- elif m['role'] == 'user' -%}<|message_user|> <|content_text|> {{ m['content'] }} <|end_message|> "
            "{%- elif m['role'] == 'tool' -%}<|message_tool|> <|content_text|> {{ m['content'] }} <|end_message|> "
            "{%- elif m['role'] == 'assistant' -%}"
            "{%- if m.get('tool_calls') -%}<|message_model|> <|content_invoke_tool_json|> {{ m['tool_calls'][0]['function']['name'] }} <|end_message|> "
            "{%- else -%}<|message_model|> <|content_text|> {{ m['content'] }} <|end_message|> "
            "{%- endif -%}"
            "{%- endif -%}"
            "{%- endfor -%}"
            "{%- if add_generation_prompt -%}<|message_model|> {%- endif -%}"
        )
        eos = "<|end_message|>"
    else:
        chat_tpl = (
            "{%- for m in messages -%}"
            "<|im_start|> {{ m['role'] }} "
            "{%- if m.get('tool_calls') -%}<tool_call> {{ m['tool_calls'][0]['function']['name'] }} </tool_call> "
            "{%- else -%}{{ m['content'] }} "
            "{%- endif -%}<|im_end|> "
            "{%- endfor -%}"
            "{%- if add_generation_prompt -%}<|im_start|> assistant {%- endif -%}"
        )
        eos = "<|im_end|>"

    (dst / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "tokenizer_class": "PreTrainedTokenizerFast",
                "unk_token": "<unk>",
                "eos_token": eos,
                "chat_template": chat_tpl,
                "additional_special_tokens": special,
            }
        ),
        encoding="utf-8",
    )
    (dst / "config.json").write_text(
        json.dumps({"model_type": "inkling2" if dialect == "inkling2" else "qwen3"}),
        encoding="utf-8",
    )
    return dst


def _write_cpp_stubs(inc: Path) -> None:
    inc.mkdir(parents=True, exist_ok=True)
    (inc / "ggml.h").write_text(
        """#pragma once
#include <cstddef>
#include <cstdint>
#include <cstring>
#define GGML_MAX_DIMS 4
enum ggml_type { GGML_TYPE_F32 = 0, GGML_TYPE_F16 = 1, GGML_TYPE_Q4_0 = 2, GGML_TYPE_Q8_0 = 8 };
typedef uint16_t ggml_fp16_t;
struct ggml_backend_buffer { int dummy; };
typedef ggml_backend_buffer * ggml_backend_buffer_t;
struct ggml_tensor {
    ggml_type type = GGML_TYPE_F16;
    int64_t ne[GGML_MAX_DIMS] = {1, 1, 1, 1};
    size_t nb[GGML_MAX_DIMS] = {2, 2, 2, 2};
    ggml_backend_buffer_t buffer = nullptr;
    void * data = nullptr;
    size_t nbytes = 0;
};
inline int64_t ggml_blck_size(ggml_type) { return 1; }
inline size_t ggml_type_size(ggml_type) { return 2; }
inline size_t ggml_nbytes(const ggml_tensor * t) { return t ? t->nbytes : 0; }
inline size_t ggml_row_size(ggml_type, int64_t ne) { return (size_t)ne * 2; }
inline int64_t ggml_nelements(const ggml_tensor *) { return 0; }
inline void ggml_fp32_to_fp16_row(const float * x, ggml_fp16_t * y, int64_t n) {
    for (int64_t i = 0; i < n; ++i) { uint32_t u; memcpy(&u, &x[i], 4); y[i] = (uint16_t)(u >> 16); }
}
inline void ggml_fp16_to_fp32_row(const ggml_fp16_t * x, float * y, int64_t n) {
    for (int64_t i = 0; i < n; ++i) { uint32_t u = ((uint32_t)x[i]) << 16; memcpy(&y[i], &u, 4); }
}
""",
        encoding="utf-8",
    )
    (inc / "ggml-backend.h").write_text(
        """#pragma once
#include "ggml.h"
inline bool ggml_backend_buffer_is_host(ggml_backend_buffer_t) { return true; }
inline void ggml_backend_tensor_get(const ggml_tensor *, void *, size_t, size_t) {}
inline void ggml_backend_tensor_set(ggml_tensor *, const void *, size_t, size_t) {}
""",
        encoding="utf-8",
    )
    (inc / "gguf.h").write_text(
        """#pragma once
#include "ggml.h"
struct gguf_context { int dummy; };
struct gguf_init_params { bool no_alloc; void * ctx; };
inline gguf_context * gguf_init_from_file(const char *, gguf_init_params) { return nullptr; }
inline void gguf_free(gguf_context *) {}
inline size_t gguf_get_data_offset(const gguf_context *) { return 0; }
inline int64_t gguf_find_tensor(const gguf_context *, const char *) { return -1; }
inline ggml_type gguf_get_tensor_type(const gguf_context *, int64_t) { return GGML_TYPE_F16; }
inline size_t gguf_get_tensor_offset(const gguf_context *, int64_t) { return 0; }
""",
        encoding="utf-8",
    )
    (inc / "llama.h").write_text(
        """#pragma once
#define LLAMA_H
#include "ggml.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <utility>
#include <vector>
typedef int32_t llama_token;
typedef int32_t llama_pos;
typedef int32_t llama_seq_id;
enum llama_flash_attn_type { LLAMA_FLASH_ATTN_TYPE_AUTO = -1, LLAMA_FLASH_ATTN_TYPE_DISABLED = 0, LLAMA_FLASH_ATTN_TYPE_ENABLED = 1 };
struct llama_model_params { int32_t n_gpu_layers; };
struct llama_context_params {
    uint32_t n_ctx, n_batch, n_ubatch, n_seq_max;
    llama_flash_attn_type flash_attn_type;
    ggml_type type_k, type_v;
    int32_t n_threads, n_threads_batch;
    bool kv_unified;
};
struct llama_batch {
    int32_t n_tokens;
    llama_token * token;
    float * embd;
    llama_pos * pos;
    int32_t * n_seq_id;
    llama_seq_id ** seq_id;
    int8_t * logits;
};
struct llama_vocab { int n; };
struct llama_model { llama_vocab v{32}; };
struct llama_memory_t { int d; };
typedef llama_memory_t * llama_memory_i;
struct llama_context {
    llama_context_params cp;
    llama_memory_t mem;
    std::vector<std::vector<float>> lb;
    bool inject_nan = false;
    bool inject_inf = false;
};
inline void llama_backend_init() {}
inline void llama_backend_free() {}
inline llama_model_params llama_model_default_params() { return {0}; }
inline llama_context_params llama_context_default_params() {
    return {512, 512, 512, 1, LLAMA_FLASH_ATTN_TYPE_AUTO, GGML_TYPE_F16, GGML_TYPE_F16, 1, 1, false};
}
inline llama_model * llama_model_load_from_file(const char *, llama_model_params) { return new llama_model(); }
inline void llama_model_free(llama_model * m) { delete m; }
inline const llama_vocab * llama_model_get_vocab(const llama_model * m) { return &m->v; }
inline int llama_vocab_n_tokens(const llama_vocab * v) { return v->n; }
inline ggml_tensor * llama_model_get_tensor(const llama_model *, const char *) { return nullptr; }
inline const std::vector<std::pair<std::string, ggml_tensor *>> & llama_internal_get_tensor_map(const llama_model *) {
    static const std::vector<std::pair<std::string, ggml_tensor *>> empty;
    return empty;
}
inline llama_context * llama_init_from_model(llama_model *, llama_context_params cp) {
    auto * c = new llama_context();
    c->cp = cp;
    c->inject_nan = getenv("STUB_INJECT_NAN") != nullptr;
    c->inject_inf = getenv("STUB_INJECT_INF") != nullptr;
    fprintf(stderr, "FA=%d\\n", (int)cp.flash_attn_type);
    return c;
}
inline void llama_free(llama_context * c) { delete c; }
inline llama_memory_i llama_get_memory(llama_context * c) { return &c->mem; }
inline void llama_memory_clear(llama_memory_i, bool) {}
inline void llama_synchronize(llama_context *) {}
inline llama_batch llama_batch_init(int32_t n, int32_t, int32_t s) {
    llama_batch b{};
    b.token = new llama_token[n];
    b.pos = new llama_pos[n];
    b.n_seq_id = new int32_t[n];
    b.seq_id = new llama_seq_id*[n];
    for (int i = 0; i < n; ++i) b.seq_id[i] = new llama_seq_id[s];
    b.logits = new int8_t[n];
    return b;
}
inline void llama_batch_free(llama_batch b) {
    delete[] b.token; delete[] b.pos; delete[] b.n_seq_id; delete[] b.logits; delete[] b.seq_id;
}
inline int llama_decode(llama_context * c, llama_batch b) {
    c->lb.assign(b.n_tokens, {});
    for (int i = 0; i < b.n_tokens; ++i) if (b.logits[i]) {
        c->lb[i].assign(32, 0.1f);
        if (c->inject_nan) c->lb[i][2] = std::numeric_limits<float>::quiet_NaN();
        if (c->inject_inf) c->lb[i][2] = std::numeric_limits<float>::infinity();
    }
    return 0;
}
inline float * llama_get_logits_ith(llama_context * c, int32_t i) { return c->lb.at(i).data(); }
""",
        encoding="utf-8",
    )


def test_cpp_traj_kl_and_logodds_nan_inf_oov_and_cli_contract(tmp_path: Path):
    cxx = shutil.which("c++") or shutil.which("g++") or shutil.which("clang++")
    if cxx is None:
        pytest.skip("no C++ compiler available")

    inc = tmp_path / "inc"
    _write_cpp_stubs(inc)
    tk_bin = tmp_path / "traj-kl"
    lo_bin = tmp_path / "logodds"
    subprocess.run([cxx, "-O2", "-std=c++17", f"-I{inc}", str(ROOT / "mvp/tools/traj-kl.cpp"), "-o", str(tk_bin)], check=True)
    subprocess.run([cxx, "-O2", "-std=c++17", f"-I{inc}", str(ROOT / "mvp/tools/logodds.cpp"), "-o", str(lo_bin)], check=True)

    m_p = tmp_path / "m.gguf"
    m_p.write_bytes(b"stub")
    store_p = tmp_path / "store"
    store_p.mkdir()
    valid_trj = tmp_path / "valid.bin"
    valid_trj.write_bytes(b"TRJ1" + struct.pack("<I", 1) + struct.pack("<II", 3, 1) + struct.pack("<3i", 1, 2, 3) + struct.pack("<I", 2))
    empty_trj = tmp_path / "empty.bin"
    empty_trj.write_bytes(b"TRJ1" + struct.pack("<I", 0))
    zero_tgt_trj = tmp_path / "zero_tgt.bin"
    zero_tgt_trj.write_bytes(b"TRJ1" + struct.pack("<I", 1) + struct.pack("<II", 3, 0) + struct.pack("<3i", 1, 2, 3))
    oov_trj = tmp_path / "oov.bin"
    oov_trj.write_bytes(b"TRJ1" + struct.pack("<I", 1) + struct.pack("<II", 3, 1) + struct.pack("<3i", 1, 999, 3) + struct.pack("<I", 2))

    ok_out = tmp_path / "base.json"
    p_ok = subprocess.run(
        [str(tk_bin), "--mode", "base", "-m", str(m_p), "--traj", str(valid_trj), "--store", str(store_p), "--out", str(ok_out), "--flash-attn", "on"],
        capture_output=True, text=True,
    )
    assert p_ok.returncode == 0, p_ok.stderr
    assert "FA=1" in p_ok.stderr
    assert ok_out.exists()

    for env_key in ("STUB_INJECT_NAN", "STUB_INJECT_INF"):
        env = {**os.environ, env_key: "1"}
        p_bad = subprocess.run(
            [str(tk_bin), "--mode", "kl", "-m", str(m_p), "--traj", str(valid_trj), "--store", str(store_p), "--out", str(tmp_path / f"{env_key}.json")],
            capture_output=True, text=True, env=env,
        )
        assert p_bad.returncode != 0, (env_key, p_bad.stdout, p_bad.stderr)

    for args in (
        ["--mode", "base", "-m", str(m_p), "--traj", str(valid_trj), "--store", str(store_p), "--ubatch", "abc"],
        ["--mode", "base", "-m", str(m_p), "--traj", str(empty_trj), "--store", str(store_p)],
        ["--mode", "base", "-m", str(m_p), "--traj", str(zero_tgt_trj), "--store", str(store_p)],
        ["--mode", "base", "-m", str(m_p), "--traj", str(oov_trj), "--store", str(store_p)],
        ["--mode", "base", "-m", str(m_p), "--traj", str(valid_trj), "--store", str(store_p), "--out", str(tmp_path / "no_such_dir" / "x.json")],
    ):
        p = subprocess.run([str(tk_bin), *args], capture_output=True, text=True)
        assert p.returncode > 0, (args, p.returncode, p.stderr)

    out_tsv = tmp_path / "out.tsv"
    for args in (
        ["-m", str(m_p), "--traj", str(valid_trj), "--pair", "1,2", "--out", str(out_tsv), "--ubatch", "abc"],
        ["-m", str(m_p), "--traj", str(valid_trj), "--pair", "1,2abc", "--out", str(out_tsv)],
        ["-m", str(m_p), "--traj", str(valid_trj), "--pair", "1,2", "--out", str(tmp_path / "no_such_dir" / "out.tsv")],
    ):
        p = subprocess.run([str(lo_bin), *args], capture_output=True, text=True)
        assert p.returncode > 0, (args, p.returncode, p.stderr)


def test_sanity_size_matched_cap_signed_pauc_and_nan_rejection():
    with pytest.raises(ValueError):
        sanity.SizeMatchedCap([])
    with pytest.raises(ValueError):
        sanity.SizeMatchedCap([(2.0, float("nan"))])
    with pytest.raises(ValueError):
        sanity.SizeMatchedCap([(float("inf"), 0.1)])

    cap = sanity.SizeMatchedCap([(1.0, 0.9), (2.0, 0.5), (2.0, 0.7), (4.0, 0.1)])
    assert math.isfinite(cap(2.0)) and math.isfinite(cap(3.0))
    with pytest.raises(ValueError):
        cap(float("nan"))

    res_neg = sanity.floors_from_solo(
        solo={"blk.0.ffn": {"Q8_0": {"kl": 0.0, "bytes_saved": 50}, "Q4_K": {"kl": 0.05, "bytes_saved": 100}, "drop": {"kl": 0.02, "bytes_saved": 0}}},
        uniform={"Q8_0": {"kl": 0.01, "bytes_saved": 50}, "Q4_K": {"kl": -0.2, "bytes_saved": 100}},
        ladder=["BF16", "Q8_0", "Q4_K"],
        factor=4.0,
        key="kl",
    )
    assert res_neg["blk.0.ffn"]["min_tier"] == "Q8_0"
    assert res_neg["blk.0.ffn"]["evidence"]["Q4_K"]["ok"] is False
    assert res_neg["blk.0.ffn"]["drop_ok"] is False

    with pytest.raises(ValueError):
        sanity.floors_from_solo(
            solo={"blk.0.ffn": {"Q4_K": {"kl": float("nan"), "bytes_saved": 100}}},
            uniform={"Q4_K": {"kl": 0.1, "bytes_saved": 100}},
            ladder=["BF16", "Q4_K"],
            factor=4.0,
            key="kl",
        )

    db = stats.detector_bounds(
        [{"task": "t0", "family": "f0", "seed": 0, "side": "cand", "detectors": {"d": True}}],
        alpha=0.05,
        bound=0.03,
    )
    assert db["d"]["ok"] is False


def test_vocab_rule_p_gemma4_asymmetric_tags_and_clsbench_trimmed_refusal(tmp_path: Path):
    tokens = [
        b"<unk>", b"<bos>", b"<|turn>", b"<turn|>", b"<|tool_call>", b"<tool_call|>",
        b"<|channel>", b"<channel|>", b'<|"|>', b"wordA", b"wordB", b"wordC", b"wordD",
    ]
    ttypes = [3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]
    counts = np.zeros(len(tokens), dtype=np.int64)
    counts[9] = 100
    g4_path = _write_minimal_gguf(
        tmp_path / "gemma4.gguf",
        [
            ("general.architecture", _pack_kv_str("gemma4")),
            ("tokenizer.ggml.tokens", _pack_kv_str_arr(tokens)),
            ("tokenizer.ggml.token_type", _pack_kv_i32_arr(ttypes)),
            ("tokenizer.ggml.merges", _pack_kv_str_arr([])),
        ],
    )
    keep = vocab.rule_p_keep_set(str(g4_path), counts, 10)
    kept_tokens = {tokens[int(i)] for i in keep}
    for tag in (b"<|turn>", b"<turn|>", b"<|tool_call>", b"<tool_call|>", b"<|channel>", b"<channel|>", b'<|"|>'):
        assert tag in kept_tokens

    ple_path = _write_minimal_gguf(
        tmp_path / "qwen4_ple.gguf",
        [
            ("general.architecture", _pack_kv_str("qwen4exp")),
            ("qwen4exp.ple.ngram_size", (4, struct.pack("<I", 3))),
            ("tokenizer.ggml.tokens", _pack_kv_str_arr(tokens)),
            ("tokenizer.ggml.token_type", _pack_kv_i32_arr(ttypes)),
            ("tokenizer.ggml.merges", _pack_kv_str_arr([])),
        ],
    )
    with pytest.raises(ValueError, match="PLE|n-gram|hashed"):
        vocab.trim_gguf(str(ple_path), str(tmp_path / "trimmed_ple.gguf"), keep)


def test_classifier_auroc_dynamic_pauc_cutoff_and_empty_rejection():
    pos = np.array([-3.0, -2.0, -1.0], dtype=np.float64)
    neg = np.array([1.0, 2.0, 3.0], dtype=np.float64)
    val = objectives.pauc({"pos": pos, "neg": neg}, tail=0.5)
    assert math.isfinite(val)
    dmg = objectives.pauc_damage({"pos": pos + 0.5, "neg": neg}, {"pos": pos, "neg": neg}, tail=0.5)
    assert math.isfinite(dmg)
    with pytest.raises(ValueError):
        objectives.pauc({"pos": np.array([float("nan")]), "neg": neg}, tail=0.5)

    c_one = compare.cutoff(np.array([0.1, 0.5, 0.9]), rate=1.0)
    assert math.isfinite(c_one)
    with pytest.raises(ValueError):
        compare.cutoff(np.array([]), rate=0.01)
    with pytest.raises(ValueError):
        compare.cutoff(np.array([0.1, 0.5]), rate=1.5)


def test_detectors_behavioral_traps_and_unhashable_tool_calls():
    for bad_name in (["run_tests"], {"bad": 1}):
        msgs = [{"role": "assistant", "content": "ok", "tool_calls": [{"id": "tc0", "function": {"name": bad_name, "arguments": "{}"}}]}]
        assert detectors.malformed_tool_call(msgs, codetasks.TOOL_NAMES) is True

    bad_nonlist = [{"role": "assistant", "content": "ok", "tool_calls": {}}]
    assert detectors.malformed_tool_call(bad_nonlist, codetasks.TOOL_NAMES) is True

    loop_text = " ".join(f"word{i % 16}" for i in range(96))
    assert detectors.doom_loop([{"role": "assistant", "content": loop_text}], False) is True
    assert detectors.premature_stop("", ["stop"]) is True
    assert detectors.malformed_tool_call([{"role": "assistant", "content": "<tool_call>not json</tool_call>"}], codetasks.TOOL_NAMES) is True


def test_sandbox_rlimits_stdout_no_newline_and_codetasks_coalescing(tmp_path: Path):
    ok_res = sandbox.run_tests("def add(a, b):\n    print('hi', end='')\n    return a + b\n", "add", [([2, 3], 5)], timeout=5.0)
    assert ok_res["passed"] is True

    crash_res = sandbox.run_tests("import os\ndef add(a, b):\n    os.chdir('/')\n    raise RuntimeError('boom')\n", "add", [([2, 3], 5)], timeout=5.0)
    assert crash_res["passed"] is False

    hf_dir = _make_stub_hf_dir(tmp_path / "qwen3_hf", dialect="qwen3")
    R = kl.Renderer(str(hf_dir))
    mt_msgs = [
        {"role": "system", "content": "Be helpful."},
        {"role": "user", "content": "Compute for 7."},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "run_tests", "arguments": '{"code":"def f(): return 1"}'}}]},
        {"role": "tool", "name": "run_tests", "content": '{"passed":true}'},
        {"role": "assistant", "content": "Result is 14."},
    ]
    recs = R.episode(mt_msgs, None)
    assert len(recs) == 1
    seq, tgts = recs[0]
    assert len(tgts) >= 4
    assert max(tgts) == len(seq) - 1


def test_kl_renderer_inkling2_wire_tool_calls_and_errors(tmp_path: Path):
    ink_hf = _make_stub_hf_dir(tmp_path / "ink_hf", dialect="inkling2")
    R = kl.Renderer(str(ink_hf), reasoning_effort="none")
    R.end_ids = {R.tok.convert_tokens_to_ids("<|end_message|>")}
    mt_msgs = [
        {"role": "system", "content": "Be helpful."},
        {"role": "user", "content": "Compute for 7."},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "calc", "arguments": '{"x":7}'}}]},
        {"role": "tool", "name": "calc", "content": '{"result":14}'},
        {"role": "assistant", "content": "Result is 14."},
    ]
    recs = R.episode(mt_msgs, None)
    assert len(recs) == 1
    seq, tgts = recs[0]
    assert len(tgts) >= 4 and max(tgts) == len(seq) - 1

    with pytest.raises(kl.RenderError):
        R.episode([{"role": "user", "content": 123}, {"role": "assistant", "content": "ok"}], None)
    with pytest.raises(kl.RenderError):
        R.render_trajectories([])


def test_learn_training_numerics_nonfinite_replay_and_softcapping(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    torch = pytest.importorskip("torch")
    from chantless import learn

    torch.manual_seed(0)
    head = torch.nn.Linear(4, 6, bias=False)
    with torch.no_grad():
        head.weight.mul_(10.0)
    model = SimpleNamespace(config=SimpleNamespace(final_logit_softcapping=5.0), lm_head=head)
    h = torch.randn(3, 4)
    target_h = torch.randn(3, 4)
    got = learn.kl_vector(model, h, target_h, temp=2.0)
    lq = torch.log_softmax(learn._head_logits(model, h) / 2.0, dim=-1)
    lt = torch.log_softmax(learn._head_logits(model, target_h) / 2.0, dim=-1)
    expected = (lt.exp() * (lt - lq)).sum(dim=-1).mean() * 4.0
    assert torch.allclose(got, expected, atol=1e-6)
    raw_lq = torch.log_softmax(head(h) / 2.0, dim=-1)
    raw_lt = torch.log_softmax(head(target_h) / 2.0, dim=-1)
    raw_kl = (raw_lt.exp() * (raw_lt - raw_lq)).sum(dim=-1).mean() * 4.0
    assert not torch.allclose(got, raw_kl, atol=1e-3)

    class FakeArt:
        def __init__(self, p):
            pass
        def close(self):
            pass

    monkeypatch.setattr(learn.lattice, "Artifact", FakeArt)
    dummy_model = SimpleNamespace(
        model=SimpleNamespace(layers=[SimpleNamespace()]),
        lm_head=torch.nn.Linear(4, 8, bias=False),
        config=SimpleNamespace(final_logit_softcapping=None),
    )
    monkeypatch.setattr(learn, "build_student", lambda *a, **kw: (dummy_model, None))
    monkeypatch.setattr(learn, "_switchable_layers", lambda *a, **kw: [0])
    monkeypatch.setattr(learn, "_layer_ffn_width", lambda *a, **kw: 4)
    monkeypatch.setattr(learn, "_switch_hook_module", lambda layer: SimpleNamespace(register_forward_pre_hook=lambda fn: SimpleNamespace(remove=lambda: None)))
    monkeypatch.setattr(learn.PrefixCache, "build", staticmethod(lambda *a, **kw: None))
    monkeypatch.setattr(learn, "_forward_backbone", lambda model, seqs, dev, amp, **kw: torch.full((len(seqs), 4, 4), float("nan"), requires_grad=True))

    with pytest.raises(FloatingPointError):
        learn.learn_gates_seq(
            str(tmp_path / "m.gguf"),
            None,
            [{"pos_tokens": [1, 2, 3], "pos_targets": [1, 2]}],
            [(np.array([1, 2, 3], dtype=np.int32), np.array([1, 2], dtype=np.uint32))],
            str(tmp_path / "out.gguf"),
            cfg={"steps": 1, "amp": False},
            log=lambda _m: None,
        )

    monkeypatch.setattr(runtime, "tokenize_docs", lambda tc, m, strs, threads=8: [np.array([1, 2, 3], dtype=np.int32) for _ in strs])
    with pytest.raises(ValueError, match="replay"):
        learn._load_replay_trajs(SimpleNamespace(), "m.gguf", [{"prompt": "a", "completion": "b"}])


def test_pipeline_oneshot_moe_experts_and_widths_sweep(tmp_path: Path):
    import sys as _sys
    _tests_dir = str(ROOT / "mvp/tests")
    if _tests_dir not in _sys.path:
        _sys.path.insert(0, _tests_dir)
    from test_inkling2_moe import _build_mini_inkling2_fixture

    src, im, dims = _build_mini_inkling2_fixture(tmp_path)
    groups, dead = gguf_ops.adapter_from_gguf(src)
    info = gguf_ops.arch_info(src)

    bin_dir = tmp_path / "fake_bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    fake_q = bin_dir / "llama-quantize"
    fake_q.write_text(
        f"""#!{sys.executable}
import re, struct, sys
sys.path.insert(0, {str(ROOT / "mvp")!r})
from pathlib import Path
from chantless import gguf_ops, oneshot
NAME_TO_TTYPE = {{name.upper(): (tt, bs, ts) for tt, (name, bs, ts) in gguf_ops.GGML_TYPES.items()}}
args = sys.argv[1:]
ov_rules = []
tok_type = None
pos = []
i = 0
while i < len(args):
    a = args[i]
    if a == "--pure":
        i += 1
    elif a == "--tensor-type-file":
        for line in open(args[i + 1]):
            line = line.strip()
            if line and "=" in line:
                pat, ty = line.split("=", 1)
                ov_rules.append((re.compile(pat), ty.upper()))
        i += 2
    elif a == "--token-embedding-type":
        tok_type = args[i + 1].upper(); i += 2
    elif a in ("--imatrix", "--tensor-type", "--output-tensor-type"):
        i += 2
    elif a.startswith("--"):
        i += 1
    else:
        pos.append(a); i += 1
src_p, dst_p, base_ty = pos[0], pos[1], pos[2].upper()
h = gguf_ops._Hdr(src_p)
try:
    kv_bytes = bytes(h.m[h.kv_start : h.kv_end])
    items = []
    for t in h.tensors:
        name, dims, old_tt = t["name"], list(t["dims"]), t["ttype"]
        if t["type"] in ("F32", "F16"):
            ty_name = t["type"]
        else:
            ty_name = tok_type if (name == "token_embd.weight" and tok_type) else base_ty
            for pat, r_ty in ov_rules:
                if pat.search(name):
                    ty_name = r_ty
        tt_id, bs, ts = NAME_TO_TTYPE[ty_name]
        nb = oneshot.tensor_bytes(dims, ty_name, padded=False)
        items.append((name, dims, tt_id, nb))
    tinfo = bytearray()
    off = 0
    for name, dims, tt_id, nb in items:
        b = name.encode("utf-8")
        tinfo += struct.pack("<Q", len(b)) + b + struct.pack("<I", len(dims))
        for d in dims:
            tinfo += struct.pack("<Q", d)
        tinfo += struct.pack("<IQ", tt_id, off)
        off += (nb + 31) // 32 * 32
    hdr = b"GGUF" + struct.pack("<IQQ", 3, len(items), h.n_kv) + kv_bytes + bytes(tinfo)
    pad = (-len(hdr)) % 32
    Path(dst_p).write_bytes(hdr + b"\\x00" * pad + b"\\x00" * off)
finally:
    h.close()
""",
        encoding="utf-8",
    )
    fake_q.chmod(0o755)
    tc = runtime.Toolchain(fake_q.parent, Path("/bin/true"), [""])

    run_dir = tmp_path / "run"
    for sub in ("sanity", "proxy", "probe/search", "probe/sanity"):
        (run_dir / sub).mkdir(parents=True, exist_ok=True)
    shutil_im = run_dir / "proxy" / "imatrix.gguf"
    shutil_im.write_bytes(im.read_bytes())

    base_m = mk.new_mask(groups, "BF16", {"repo": "inkling2-test", "revision": "0", "gguf_sha256": "0"}, "preserve")
    bm = oneshot.ByteModel(str(src), groups)
    cal_b = builder.Builder(tc, str(src), groups, str(shutil_im), tmp_path / "cal_build", threads=2)
    m_iq4 = {**base_m, "groups": {g: {"tier": mk.clip(groups[g], "IQ4_NL", ["BF16", "Q8_0", "IQ4_NL", "Q4_K"])} for g in base_m["groups"]}}
    r_iq4 = cal_b.build(m_iq4, tmp_path / "cal_iq4.gguf")
    bm.calibrate(m_iq4, r_iq4.file_bytes)
    Path(r_iq4.path).unlink()

    target_bytes = bm.spec_bytes(
        {g: e["tier"] for g, e in m_iq4["groups"].items()},
        {il: 256 for il in range(dims["n_layer"])},
        experts={il: 4 for il in range(dims["n_layer"])},
    ) + 4096
    (run_dir / "sanity" / "uniform.json").write_text(json.dumps({"IQ4_NL": {"bytes": r_iq4.file_bytes, "bpw": r_iq4.bpw}}), encoding="utf-8")

    dummy = object.__new__(pipeline.Run)
    dummy.dir = run_dir
    dummy.scratch = tmp_path / "scratch"
    dummy.scratch.mkdir()
    dummy.cfg = {"source": {"hf_dir": None}, "sanity": {"solo_tiers": ["Q8_0", "IQ4_NL", "Q4_K"]}, "probe": {"quantize_threads": 2}}
    dummy.tc = tc
    dummy.src = str(src)
    dummy.probe_src = str(src)
    dummy.groups = groups
    dummy.dead_tensors = dead
    dummy.info = info
    dummy.ladder = ["BF16", "Q8_0", "IQ4_NL", "Q4_K"]
    dummy.mode = "preserve"
    dummy.classifier = False
    dummy.env = None
    dummy.scorer = None
    dummy.log = lambda _msg: None
    dummy.records = []
    dummy.record = lambda k, v: dummy.records.append((k, v))
    dummy._source_pin = lambda: base_m["source"]
    dummy.uniform_mask = lambda b, t: pipeline.Run.uniform_mask(dummy, b, t)

    b_main = builder.Builder(tc, str(src), groups, str(shutil_im), tmp_path / "probe_build", threads=2)
    P = prober.Prober(tc, b_main, run_dir / "probe" / "search", None, workers=1, scratch=tmp_path / "p_scratch")
    P.add_store(prober.Store("task", "/dev/null", str(run_dir / "proxy"), 2, kind="kl"))
    P.add_store(prober.Store("general", "/dev/null", str(run_dir / "proxy"), 2, kind="kl"))

    def _write_kl(key_s: str, store_name: str, vals: list[float]) -> None:
        (run_dir / "probe" / "sanity" / f"p-{key_s}-{store_name}.json").write_text(
            json.dumps({"trajs": [{"kl": v, "n_tgt": 10} for v in vals]}), encoding="utf-8"
        )

    for g in base_m["groups"]:
        for t in ("Q8_0", "IQ4_NL", "Q4_K"):
            if mk.tier_allowed(groups[g], t):
                key_gt = builder.mask_key(mk.apply(base_m, g, t))
                kl_v = 0.01 if t == "Q8_0" else (0.04 if t == "IQ4_NL" else 0.08)
                _write_kl(key_gt, "task", [kl_v, kl_v])
                _write_kl(key_gt, "general", [kl_v, kl_v])

    def _stub_probe(mask: dict, stores: list[str] | None = None, keep: bool = False, gate=None):
        key = builder.mask_key(mask)
        br = P.builder.build(mask, tmp_path / "p_scratch" / f"p-{key}.gguf")
        Path(br.path).unlink(missing_ok=True)
        kl_t = (0.02 if mask.get("experts") else 0.0) + (0.01 if mask.get("widths") else 0.0)
        for sname in (stores or ["task", "general"]):
            _write_kl(key, sname, [kl_t, kl_t])
        return prober.ProbeResult(key, br.file_bytes, br.bpw, kl={"task": kl_t, "general": kl_t}, nll={"task": kl_t, "general": kl_t})

    P.probe = _stub_probe
    P.probe_many = lambda masks, stores=None, gate=None: [_stub_probe(mm, stores=stores, gate=gate) for mm in masks]

    cap = sanity.SizeMatchedCap([(16.0, 0.0), (4.0, 2.0)])
    lc = {
        "algo": "oneshot", "target_bytes": target_bytes, "oneshot_tiers": ["Q8_0", "IQ4_NL", "Q4_K"],
        "experts": True, "expert_counts": [4, 8], "widths": True, "width_fractions": [0.75], "width_step": 256,
        "allow_drop": False, "enforce_general_cap": True,
    }
    win_m = dummy._search_oneshot(P, base_m, lc, cap=cap)
    mk.validate(win_m, groups)
    assert "experts" in win_m and all(len(idx) == 4 for idx in mk.kept_experts(win_m).values())
    assert all(len(idx) == 256 for idx in mk.kept_widths(win_m).values())


def test_all_repo_configs_zero_trust_cli_schema_and_plan_none():
    cfg_dir = ROOT / "mvp/configs"
    for p in sorted(cfg_dir.glob("*")):
        if p.suffix not in (".yaml", ".json"):
            continue
        cmd = "learn" if "learn" in p.name else "extract"
        loaded = cfgmod.load_config(p, cmd)
        raw = loaded.to_raw_dict()
        if "serving" in raw:
            assert raw["serving"].get("cache_prompt", False) is False
            assert raw["serving"].get("flash_attn", "on") == "on"

    schemas = cfgmod.export_json_schema("all")
    assert {"extract", "learn", "anneal", "sweep"}.issubset(set(schemas))


def test_client_precedence_retry_and_evaluator_jinja_default(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    calls: list[dict] = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])).decode("utf-8"))
            calls.append(body)
            if len(calls) == 1:
                payload = json.dumps({"choices": None}).encode("utf-8")
            else:
                payload = json.dumps({"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}], "usage": {"completion_tokens": 1}}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *args):
            pass

    srv = socketserver.TCPServer(("127.0.0.1", 0), Handler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        port = srv.server_address[1]
        cc = client.ChatClient(f"http://127.0.0.1:{port}", {"temperature": 0.2, "max_tokens": 128}, retries=2)
        out = cc.chat([{"role": "user", "content": "hi"}], seed=1, max_tokens=16)
        assert out["message"]["content"] == "ok"
        assert len(calls) == 2
        assert calls[-1]["max_tokens"] == 16
        assert calls[-1]["temperature"] == 0.2
        with pytest.raises(TypeError):
            cc.chat([{"role": "user", "content": object()}], seed=1)
    finally:
        srv.shutdown()
        srv.server_close()

    seen_srv_kw: list[dict] = []

    class FakeSrv:
        def __init__(self, *a, **kw):
            seen_srv_kw.append(kw)
            self.url = "http://127.0.0.1:1"
        def __enter__(self):
            return self
        def __exit__(self, *a):
            return False

    monkeypatch.setattr(evaluator, "LlamaServer", FakeSrv)
    ev = evaluator.Evaluator(
        runtime.Toolchain(tmp_path, tmp_path / "tk", [""]),
        SimpleNamespace(
            run=lambda *a, **kw: protocol.Episode(task_id="t0", seed=1, messages=[], tools=None, final_text="ok", finish_reasons=["stop"], n_turns=1, completion_tokens=1, wall_s=0.01),
            verify=lambda *a, **kw: protocol.Verdict(task_id="t0", seed=1, tests_passed=True, detectors={}),
        ),
        {"temperature": 0.0},
        1,
        512,
        "f16",
        tmp_path / "ev_bat",
    )
    ev.run(str(tmp_path / "m.gguf"), [(protocol.Task(id="t0", family="f0", split="search", prompt="p", meta={}), 1)], "bat", "cand")
    assert "--jinja" in seen_srv_kw[-1]["extra"]


def test_families_42_determinism_and_deepmath_edges():
    fams = families.FAMILIES
    assert len(fams) == 42
    t1 = codetasks.CodeTasksEnv(seed=20261012, variants_per_family=1).tasks()
    t2 = codetasks.CodeTasksEnv(seed=20261012, variants_per_family=1).tasks()
    assert [t.id for t in t1] == [t.id for t in t2]
    assert [t.prompt for t in t1] == [t.prompt for t in t2]

    assert deepmath.extract_boxed_int(r"\boxed{{42}}") == 42
    assert deepmath.extract_boxed_int(r"\boxed{\textbf{7}}") == 7
    assert deepmath.extract_boxed_int(r"\boxed{\mbox{-13}}") == -13
    assert deepmath.extract_boxed_int("<think>unclosed reasoning \\boxed{99}") is None


def test_doctor_pinned_llama_commit_check(tmp_path: Path):
    def _make_stub_bin(name: str, commit: str) -> tuple[Path, Path]:
        b = tmp_path / name
        b.mkdir()
        (b / "llama-server").write_text(f"#!/bin/sh\necho 'version: 1.0.0-dev (build 1, commit {commit})'\n", encoding="utf-8")
        (b / "llama-quantize").write_text("#!/bin/sh\necho 'usage: --tensor-type-file tensor_types.txt'\n", encoding="utf-8")
        (b / "llama-imatrix").write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        tkl = tmp_path / f"traj-kl-{name}"
        tkl.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        for p in (b / "llama-server", b / "llama-quantize", b / "llama-imatrix", tkl):
            p.chmod(0o755)
        return b, tkl

    b_ok, tk_ok = _make_stub_bin("ok", doctor.PINNED_LLAMA_COMMIT)
    res_ok = doctor.run_doctor(str(b_ok), str(tk_ok))
    assert res_ok["checks"]["llama_bin"]["pinned_commit_match"] is True

    b_bad, tk_bad = _make_stub_bin("bad", "deadbeef")
    res_bad = doctor.run_doctor(str(b_bad), str(tk_bad))
    assert res_bad["checks"]["llama_bin"]["pinned_commit_match"] is False

    res_opt = doctor.run_doctor(str(b_bad), str(tk_bad), llama_commit="deadbeef")
    assert res_opt["checks"]["llama_bin"]["pinned_commit_match"] is True


def test_bfcl_grading_and_unified_patches_structural_sanity():
    refs = bfcl.expand_ground_truth([{"math.add": {"a": [2], "b": [3]}}])
    assert bfcl.calls_match([{"name": "math.add", "arguments": {"a": 2, "b": 3}}], refs) is True
    assert bfcl.calls_match([{"name": "math.add", "arguments": {"a": 2, "b": 99}}], refs) is False

    for patch_name in ("llama-cpp-afe77e18-chantless.patch", "llama-cpp-59b71652-chantless.patch"):
        txt = (ROOT / "mvp/patches" / patch_name).read_text(encoding="utf-8")
        assert "diff --git " in txt and "n_ff" in txt

# Chantless Engine Reference

The `chantless` package (`mvp/chantless/`) compiles stock open-weight checkpoints (`Qwen3`, `Qwen3.5`, `Gemma 4`, `Inkling-2-Mini`, `Qwen4-35B-A3B` (`qwen4exp`), plus `27B` imported allocations) into standalone GGUF specialists, adapts built models from `<=25` mistakes via `+0 B` binary MLP switches, and serves and benchmarks them on unified `llama.cpp @ afe77e18` ([`patches/llama-cpp-afe77e18-chantless.patch`](patches/llama-cpp-afe77e18-chantless.patch)) — with the `qwen4exp` line on `llama.cpp @ 59b71652` ([`patches/llama-cpp-59b71652-chantless.patch`](patches/llama-cpp-59b71652-chantless.patch)) via `scripts/build_toolchain.sh --qwen4`. For the `16` winner masks and SHA256 receipts see [`../masks/README.md`](../masks/README.md).

## Runtime Architecture

Unified on `llama.cpp @ afe77e18` + `patches/llama-cpp-afe77e18-chantless.patch` supporting `qwen3`, `qwen35`, `gemma4`, and `inkling2_loop` with per-layer `hparams.n_ff(il)` and `hparams.attn_dropped`:
- Dropped FFN or mixer blocks act as identity; dropped full-attention blocks allocate no KV cache, and dropped Gated Delta Net layers allocate no recurrent state.
- Narrowed FFN layers (`widths`) load sliced super-block weights cleanly alongside heterogeneous per-tensor `ggml` quantizations (`F32..IQ1_S`).
- Zero-byte Apprentice switches zero contiguous `up_row_zero` rows across `ffn_up.weight` and `ffn_gate.weight`, preserving `0.0f` exact PyTorch student-to-GGUF parity.
- `qwen4exp` (Qwen4-35B-A3B): lazy hashed n-gram PLE tables (`{arch}.ple.ngram_size`) mark their groups `lazy` for auto `IQ4_NL` pinning, `vocab.py` refuses Rule-P renumbering that would invalidate n-gram hashes, MTP `nextn` blocks are handled as fixed tensors, and `prober.py` hot-swaps pinned bases in VRAM across tiers.

## Quick CLI Usage

```bash
# 1. Validate configs and inspect environment health
chantless validate --config mvp/configs/extract-example.yaml
chantless doctor --llama-bin .local/toolchain/llama-afe77e18/build/bin --traj-kl .local/toolchain/bin/traj-kl --model-gb 54

# 2. Local integration smoke
chantless extract --config mvp/configs/local-smoke.json

# 3. Extract a specialist, then train a +0 B Switch Apprentice
chantless extract --config mvp/configs/extract-example.yaml --out-mask specialist-mask.json --out specialist.gguf
chantless learn   --config mvp/configs/learn-example.yaml --out-mask apprentice-mask.json

# 4. Deterministic rebuild and import
chantless build --source BASE.gguf --mask masks/qwen3-4b-bfcl-apprentice-mask.json --out out.gguf
chantless mask import --from-gguf built.gguf --source-gguf BASE.gguf --out imported-mask.json
```

Phases resume automatically from `<run_root>/<run_id>/phases/*.done`; pass `--reset PHASE` to re-run from a given stage.

## Contract pointers

Module structure, search drivers, and acceptance statistics live in `mvp/chantless/` and are documented by the test suite; this file carries only the runtime contract and CLI above. Text-only specialist conversion omits MTP heads and vision encoders.
# CHANTLESS

![Deus Experiments logo](assets/brand/deus-experiments-logo.png)

**Your taste. Multiplied.**

Chantless extracts capabilities from frozen models without training their weights. The extracted capabilities remain independently deployable and adaptable.

Conventional compression work tries to preserve as much of the model as possible, primarily under a size constraint. Chantless utilizes search algorithms to best attribute everything that really contributes to a capability and ensure it is neatly abstracted. Once we identify the capability, we extract it in a novel way that keeps it malleable.

In practice, you hand Chantless a small batch of up to 25 real mistakes. Instead of training new float weight values, it decides which small set of late-layer neurons to switch off. Flipping those switches adds zero bytes to the file.

[**Read the research announcement — How do models lose weight without crying?**](https://deusexperiments.com/research/how-do-models-lose-weight-without-crying/) · [**Hugging Face artifacts (`TokenBender/Chantless`)**](https://huggingface.co/TokenBender/Chantless)

---

## Architecture

![Chantless high-level architecture](assets/chantless-architecture.png)

---

## Quickstart

```bash
# 1. Build unified llama.cpp@afe77e18 (CUDA / Metal / CPU auto-detect) + C++ scorers & install CLI
./scripts/build_toolchain.sh --backend auto --prefix .local/toolchain
pip install -e ".[train,dev]"
chantless doctor --llama-bin .local/toolchain/llama-afe77e18/build/bin --traj-kl .local/toolchain/bin/traj-kl

# 2. Materialize any shipped winner mask into a standalone SHA256-exact GGUF
chantless build \
  --source qwen3-4b-bf16.gguf \
  --mask masks/qwen3-4b-bfcl-apprentice-mask.json \
  --llama-bin .local/toolchain/llama-afe77e18/build/bin \
  --out qwen3-4b-bfcl-apprentice.gguf

# 3. Serve or benchmark directly from stock base + mask (SHA256-cached auto-build + live CUDA/Metal VRAM)
chantless bench \
  --source qwen3-4b-bf16.gguf \
  --mask masks/qwen3-4b-bfcl-apprentice-mask.json \
  --compare qwen3-4b-bf16.gguf \
  --llama-bin .local/toolchain/llama-afe77e18/build/bin
```

---

## Repository Map

| Path | What it is |
| :--- | :--- |
| `mvp/` | The engine: `chantless` package, unified `llama.cpp @ afe77e18` patch, C++ scorers, configs, tests |
| `masks/` | 16 verified winner masks + pinned source checkpoints and SHA256 receipts |
| `scripts/` | `build_toolchain.sh` (pinned toolchain bootstrap) |
| `.local/` | Local-only state (toolchain builds, caches, receipts) — excluded from Git |

---

## Results, receipts & documentation

All **16 verified winner masks**, their pinned source checkpoints, and SHA256 rebuild receipts live in [`masks/README.md`](masks/README.md). Methodology, headline results, and hardware telemetry live in the research announcement above; the engine contract and CLI live in [`mvp/README.md`](mvp/README.md).
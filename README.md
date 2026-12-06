<div align="center">

<img src="assets/chantless-hero.png" alt="CHANTLESS — Your taste. Multiplied." width="100%" />

<p>
  <a href="https://deusexperiments.com/research/how-do-models-lose-weight-without-crying/"><img src="https://img.shields.io/badge/Research-How%20do%20models%20lose%20weight%20without%20crying%3F-8c1b29?style=for-the-badge&labelColor=241517" alt="Research Announcement" /></a>
  <a href="https://huggingface.co/TokenBender/Chantless"><img src="https://img.shields.io/badge/Hugging%20Face-TokenBender%2FChantless-c98812?style=for-the-badge&labelColor=241517" alt="Hugging Face Artifacts" /></a>
  <a href="https://huggingface.co/TokenBender/Apprentice-19B-A3B-GGUF"><img src="https://img.shields.io/badge/Latest%20Release-Apprentice%2019B%20A3B-6d8c26?style=for-the-badge&labelColor=241517" alt="Apprentice 19B A3B" /></a>
  <a href="masks/README.md"><img src="https://img.shields.io/badge/Receipts-16%20Winner%20Masks-6b3568?style=for-the-badge&labelColor=241517" alt="16 Winner Masks" /></a>
  <a href="mvp/README.md"><img src="https://img.shields.io/badge/Engine-CLI%20%26%20Runtime%20Contract-1d6984?style=for-the-badge&labelColor=241517" alt="Engine Reference" /></a>
</p>

</div>

**Chantless** extracts capabilities from frozen models without training their weights. The extracted capabilities remain independently deployable and adaptable.

Conventional compression work tries to preserve as much of the model as possible, primarily under a size constraint. Chantless utilizes search algorithms to best attribute everything that really contributes to a capability and ensure it is neatly abstracted. Once we identify the capability, we extract it in a novel way that keeps it malleable.

In practice, you hand Chantless a small batch of up to 25 real mistakes. Instead of training new float weight values, it decides which small set of late-layer neurons to switch off. Flipping those switches adds zero bytes to the file.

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

# 2. Materialize any shipped winner mask into a standalone GGUF
chantless build \
  --source qwen3-4b-bf16.gguf \
  --mask masks/qwen3-4b-bfcl-apprentice-mask.json \
  --llama-bin .local/toolchain/llama-afe77e18/build/bin \
  --out qwen3-4b-bfcl-apprentice.gguf

# 3. Serve or benchmark directly from stock base + mask (cached auto-build + live CUDA/Metal VRAM)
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
| `mvp/` | The engine: `chantless` package, pinned `llama.cpp` patches (`afe77e18` & `59b71652`), C++ scorers, configs, tests |
| `masks/` | 16 verified winner masks + pinned source checkpoints and SHA256 receipts |
| `scripts/` | `build_toolchain.sh` (pinned toolchain bootstrap) |
| `assets/` | Brand mark, editorial hero banner, and high-level architecture diagram |
| `.local/` | Local-only state (toolchain builds, caches, receipts) — excluded from Git |

> [!NOTE]
> **Results, receipts & documentation:** All **16 verified winner masks**, their pinned source checkpoints, and SHA256 rebuild receipts live in [`masks/README.md`](masks/README.md). Methodology, headline results, and hardware telemetry live in the [research announcement](https://deusexperiments.com/research/how-do-models-lose-weight-without-crying/); the engine contract and CLI live in [`mvp/README.md`](mvp/README.md).

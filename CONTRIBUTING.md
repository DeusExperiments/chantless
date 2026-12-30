# Contributing to Chantless

Chantless compiles frozen open-weight checkpoints + thin `chantless.mask/v3` JSON masks into standalone specialist GGUFs with **zero trained weight floats by default**. Every PR — whether engine code or a promoted mask — is held to the principles below (mechanically enforced in `mvp/tests/test_principles_enforcement.py` and `mvp/tests/test_bat_contracts.py`).

## Non-Negotiables

1. **Zero trained floats by default.** Extraction selects structure and native `ggml` precision tiers; post-build adaptation (`chantless learn`) zeros binary `up_row_zero` MLP rows (`+0 B`). Do not introduce SFT, LoRA, QAT, or distillation into default paths.
2. **Ship the skill standalone.** Artifacts must be expressed as `chantless.mask/v3` JSON that compiles cleanly from a pinned frozen upstream base via `chantless build` — no standalone patched checkpoints, runtime routers, sidecar verifiers, or fallbacks.
3. **Cut structure before smearing bits.** Prefer dropping dead tensors, physically pruning MoE experts/FFN widths, and mixed-precision allocation over uniform 2-bit smearing on generative cores.
4. **Verify on the real built GGUF, never proxies alone.** Surrogate KL/NLL guides search; promotion requires the real `Builder` GGUF running in `llama.cpp` against executable verifiers and behavioral detectors (`mvp/chantless/detectors.py`). PyTorch-only or keyword-proxy-only evaluations do not qualify for promotion.
5. **Strict split firewall (`search` / `select` / `exam`).** Keep `exam` sealed until single-use final evaluation. Never inspect `exam` failures to tune masks, prompts, thresholds, or recipes.
6. **Mandatory controls for generative `chantless learn`.** A `+0 B` Switch Apprentice mask only counts if it beats all four controls (`base`, `empty`, `flipped`, `shuffled`; `controls_complete=True`) under fixed compute with `replay_h0` full-vocab KL and A-GEM projection.
7. **Deterministic parity & receipts.** Same frozen base + same mask must reproduce the identical GGUF (`cli_rebuild_sha256_equal`), PyTorch student logits must match `llama.cpp`, and every reported number must trace to a saved receipt.

## PR Scope & Layout

Keep the release root clean (`mvp/`, `masks/`, `scripts/`, `assets/`):

- **Engine / CLI / Test PRs** (`mvp/`, `scripts/build_toolchain.sh`): Keep changes tightly scoped, preserve backwards compatibility, and expose any new YAML config field on the strict Pydantic schemas in `mvp/chantless/config.py` (`extra="forbid"`).
- **Promoted Masks (`masks/`)**: Must use `chantless.mask/v3`, pin the upstream base checkpoint + revision + SHA-256, clear all Non-Negotiables above, and include rebuild/eval receipts matching `masks/README.md`.
- **Exploratory experiments**: If an experiment is still exploratory (e.g., PyTorch-only evaluation, raw `.switches.json` masks, partial controls, or iterated benchmarks), please split any reusable engine changes into a focused PR here and host the exploratory artifacts/writeup externally (e.g., Hugging Face) with a link in your PR or Discussion.

## Required Checks Before Opening a PR

Run the exact CI suite locally (GitHub Actions runs this on Python 3.11 and 3.12):

```bash
python -m pip install -e ".[test]"
python -m pytest \
  mvp/tests/test_mask_v3_and_builder.py \
  mvp/tests/test_principles_enforcement.py \
  mvp/tests/test_bat_contracts.py \
  -q
# For mask PRs, also run the mechanical mask/receipt/rebuild gate:
chantless verify-mask --mask masks/<your-mask>.json --configs-dir mvp/configs
```

### Config & Test Contracts
- Any YAML/JSON added under `mvp/configs/` is auto-validated by `test_bat_contracts.py`: filenames containing `learn` (e.g., `learn-*.yaml`) are validated as `LearnConfig`; all others are validated as `ExtractConfig`.
- New tests under `mvp/tests/` must collect cleanly under plain `pytest` without requiring manual `PYTHONPATH` overrides.
- Never commit model weights, archives, credentials, or raw run outputs (`runs/`, `.local/`).

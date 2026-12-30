## Summary

<!-- Briefly describe what this PR changes and why. -->

## Type of Change

- [ ] Engine / CLI / Test change (`mvp/`, `scripts/build_toolchain.sh`)
- [ ] Promoted specialist or Apprentice mask (`masks/`, `chantless.mask/v3`)
- [ ] Docs / CI

## Checklist (see `CONTRIBUTING.md`)

- [ ] `core-tests.yml` suite passes locally (`pytest mvp/tests/test_mask_v3_and_builder.py mvp/tests/test_principles_enforcement.py mvp/tests/test_bat_contracts.py -q`)
- [ ] Any new configs under `mvp/configs/` follow naming contracts (`learn-*.yaml` for `LearnConfig`, otherwise `ExtractConfig`) and new fields are declared in `mvp/chantless/config.py`
- [ ] Release root stays clean (`mvp/`, `masks/`, `scripts/`, `assets/`; no weights, archives, credentials, or raw run outputs)

### Additional checks for mask / experiment PRs (skip for engine-only PRs)

- [ ] Mask uses `chantless.mask/v3` with pinned upstream base repo, revision, and SHA-256 (`chantless verify-mask` passes)
- [ ] Verified on the real `Builder` GGUF in `llama.cpp` with bit-exact rebuild (`cli_rebuild_sha256_equal`) — not PyTorch-only or keyword-proxy-only
- [ ] Generative `chantless learn` masks beat all four controls (`base`, `empty`, `flipped`, `shuffled`; `controls_complete=True`) and respect the sealed `exam` split firewall

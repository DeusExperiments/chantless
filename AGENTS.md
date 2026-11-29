# CHANTLESS workspace

Chantless is a capability-extraction system for frozen open-weight LLMs (Deus Experiments). The tracked tree is the release surface: engine, winner masks, receipts, and publication assets. The engine is `mvp/` (package + pinned llama.cpp toolchain), the artifacts are `masks/` (16 verified `chantless.mask/v3` winners with pinned source checkpoints and SHA256 receipts), and the docs are `README.md`, `mvp/README.md`, and `explainer/design-notes.md`.

## Layout

- `mvp/` — `chantless` Python package (`mvp/chantless/`), C++ scorers (`mvp/tools/`), unified llama.cpp patch (`mvp/patches/`), configs, tests.
- `masks/` — 16 shipped winner masks; catalog and receipts in `masks/README.md`.
- `blog/` — in-flight article revision (untracked; commit decision pending). Its `data/claim_ledger.json` is pinned to commit `c8e9286` and must be refreshed before publication.
- `demos/` — static Atlas audio demo snapshot (untracked; its own GitHub-Pages deployment plan in `demos/site/README.md`).
- `scripts/` — `build_toolchain.sh` (tracked) and `serve_blog_review.py` (untracked, local blog review loop).
- `runs/pilot/pod_artifacts/` — single 122 MB tgz from the paused precision-search pilot; no manifest.
- `krishna-writing-data/` — **local-only private research data** (ModelScope prism writing datasets, `prism-private-writing/`). Excluded via `.git/info/exclude` (local-only, not in `.gitignore`). Never stage, force-add, publish, or upload it.
- `.local/` — local-only state: receipts, venvs, caches, blog-review JSON, prior website work (~15 GB). Excluded via `.gitignore`. `.local/current-context-links.md` contains dead links as of 2026-11-30 and is not a reliable navigation doc.

## Git

- Fresh history is intentional, per user instruction; do not import the old OnlySkills commits. The original OnlySkills folder and copied Git metadata backup were removed by explicit user authorization on October 5, 2026 (receipts: `.local/old-folder-removal-receipt.json`, `.local/trash-emptying-receipt.json`); a subsequent authorized Trash emptying made those copies unrecoverable.
- Remotes: `origin` = `git@github.com:tokenbender/chantless.git` (pushable); `upstream` = `git@github.com:DeusExperiments/chantless.git` (no-push).
- The dynamic-quantization working library (`prism-dynquant-work/`, `references/`) was removed by explicit user authorization on November 20, 2026 (receipt: `.local/prism-dynquant-removal-receipt.json`). Its surviving lineage: the imported `qwen38-27b-dynquant-k34/k94` masks (Path B import, original Terminal-Bench 2.1 receipts preserved in `masks/README.md`) and Qwen3.8 run receipts under `.local/stage1-qwen38/` and `.local/deepswe11_qwen38_pi/`.

## Preservation rules

- Preserve retained original receipts, source filenames, schemas, URLs, pinned repository identities, experiment names, and provenance.
- Clearly label curated source subsets and conversation excerpts; never present edited excerpts as verbatim archives.
- Do not infer model results from a successful migration or a renamed explainer.

## Authorization boundaries

- Default push target is `origin` (private) only. Push to `upstream` (public `DeusExperiments/chantless`) only when specifically told in the same message.
- Pushes, publication (website / Hugging Face), paid compute, and promotion of private reference material into tracked release content require explicit authorization.
- Keep `krishna-writing-data/` and `.local/` out of Git. New credentials, archives, and model weights remain ignored.

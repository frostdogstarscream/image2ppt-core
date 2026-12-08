---
name: image2ppt
description: Develop, debug and validate the Native 2.5D Synthesis Engine and fixed SlideIR compiler protocol.
---

# image2ppt

Follow `AGENTS.md`, `services/product/NATIVE_SYNTHESIS.md` and `references/slideir.md`.

The sole automatic mainline is `product.native_synthesis.reconstruct_deck_native` with `product.native_worker` and `/api/v1/jobs`. `opencode` is only a compatibility alias. Historical Gen 0–6 engines are retired under `archive/pre-m7-legacy`; never hand-plan a production deck and report automatic success.

Preserve source wording, geometry, native text ownership per column, solid container interiors, unlocked groups and independent editability evidence. Typed SlideState and EntityLineage carry stage state; the IR emitter only serializes. Use ModelGateway, OfficeHost and svg_ooxml for infrastructure boundaries.

Report visual fidelity separately from quality_hard_gate and Office editing acceptance. Synthetic tests do not establish customer-image or WPS acceptance. Preserve originals, services, credentials and unrelated edits.

Run focused product tests and architecture gates. Protocol/compiler changes require wrapper test, demo, check_demo and actual output previews. Preserve image2ppt.ps1 UTF-8 BOM. Maintain this source, sync via `python exports/sync_codex_skill.py` and `--check`, and validate both export builders. Claude skill sources remain independent.

See `references/native-product.md` for the architecture and `references/slideir.md` for the compiler contract.

Do not hand-author SlideIR for automatic production. Split safe subregions while keeping explicit dependencies. Font sharing is not a pixel dependency. Report visual integrity and editability separately, including actual PowerPoint editing verification.

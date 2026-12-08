# image2PPT: Native 2.5D Synthesis Engine

## Production architecture

The sole automatic screenshot-to-editable-PPT mainline is `product.native_synthesis.reconstruct_deck_native`, `product.native_worker`, and `/api/v1/jobs` through `job_dispatch.py`. The default orchestrator is `native_synthesis`; `opencode` is a compatibility alias to the same engine. Do not hand-author production SlideIR or substitute manual decks for automatic reconstruction.

Gen 0–6 OpenCode SceneGraph/MCP, R12 recovery, parallel_r10 and ObjectClosure pipelines are retired under local Git tag `archive/pre-m7-legacy`. Never reintroduce them. Preserve live GPU services in `services/layerd`, `layout`, `matting`, `segmentation`, `windows` and `vision`. Keep originals, historical outputs, stable asset bytes, credentials, live services and unrelated edits intact.

## Mandatory fidelity and layout invariants

Product module paths below are relative to `services/product/product/`. See `services/product/NATIVE_SYNTHESIS.md` for architecture and launch details.

- Preserve source wording, numbers, hierarchy, proportions and layout. Zero duplicate overlaid text and zero unknown-pixel erasure. Preserve `LOGO_OR_INTRINSIC_TEXT` and `embedded_ui` without duplicate overlays; other source text becomes native editable text.
- Isolate `upper_overlay_claimed` ownership without punching alpha=0 text holes into underlying containers. Ban >=94% transparent ghost PNGs and <14px container slivers at canonical 1080p scale. Solid asset interiors have alpha=255. Emit zero `noGrp="1"` locks. Font sizes use the compiler 0.5pt grid.
- Scale geometric thresholds by `em_h` or `min(W, H) / 1080.0`; ban benchmark-specific pixel magic numbers and CJK character blacklists.
- Preserve unconfirmed colored-pad badge numbers. Strip prefix noise only with confirmed non-text icon ownership or multi-component icon-clutter geometry; split badge-interior numbers from exterior headings.
- One native text block owns one column. Never join horizontally separated cells or captions using spaces. Split rows deterministically into aligned blocks or emit native `<a:tbl>` tables via `native_synthesis/emit/grid_table.py`.
- Stage state flows through typed `SlideState` and transitive `EntityLineage` in `native_synthesis/core/state.py` and `native_synthesis/core/lineage.py`. `native_synthesis/emit/ir_emitter.py` stays below 250 lines and serializes SlideIR 0.1 without side effects.
- Never persist `FALLBACK_DETERMINISTIC` degraded blueprints as valid blueprint cache. Never convert VLM review, calibration, or OOXML audit exceptions into silent `PASS` verdicts.
- All VLM HTTP uses thread-safe `ModelGateway` (`model_gateway.py`), with zero runtime environment mutation and full credential, URL, log and exception-chain redaction. All Node, Office and LibreOffice subprocesses use `OfficeHost` (`office_host.py`), dynamic executable discovery and process-tree termination on timeout. All `<asvg:svgBlip>` attachments use atomic, idempotent `svg_ooxml.py`.
- Every Python module under `native_synthesis/` stays <=750 lines. Zero ad-hoc `sys.path.insert` inside `services/product/product/` outside `repo_bootstrap.py` (standalone CLI entrypoints under `scripts/` may bootstrap repo paths). No personal machine paths or secrets in source or logs. Service adapters live in `adapters/`; preserve durable call reservations across implementation changes and never replay unknown paid calls.

## Compiler and acceptance

Keep SlideIR 0.1 (`scripts/ir.mjs`, `skills/image2ppt/references/slideir.md`), `scripts/capabilities.mjs` and `scripts/pptx_xml.py` synchronized, including native bullets, shapes, gradients and unlocked nested groups. Chart/table support obeys compiler capability flags. Compose packages authored IR; recognition belongs in the product.

Report SSIM, MAE and ΔE2000 p95 separately from editability, `quality_hard_gate`, exploded-view checks and actual Office move/delete/save/reopen verification. Automated PASS is not human or WPS acceptance. Synthetic fixtures prove tool behavior only.

Run focused tests for product changes and all architecture gates. Compiler/protocol changes require `./image2ppt.ps1 test`, demo, `node scripts/check_demo.mjs` and retained actual-file previews. Bash uses `./image2ppt.sh`; preserve the PowerShell wrapper UTF-8 BOM.

Maintain Codex skills in `skills/image2ppt/`; `.agents/skills/image2ppt/` is generated. Run `python exports/sync_codex_skill.py` then `--check`, and validate `exports/build_source_package.py` and `exports/package_skill_entries.py`. Documentation-only work requires reference/sync/package checks, not paid image calls. Claude's independent `skills/image2ppt-claude/` source must never be overwritten or derived from Codex wording.

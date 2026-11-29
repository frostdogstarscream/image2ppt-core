---
name: image2ppt
description: Develop, debug, run and validate the Image2PPT OpenCode 2.5D layered automatic screenshot-to-editable-PPT product and fixed compiler/SlideIR protocol. Use for perception, clean-plate text repair, 2.5D container/asset recovery, SlideIR/OOXML edits, and Scorecard/Office verification.
---

# image2ppt

Follow the active architecture in `AGENTS.md`, `skills/image2ppt-runtime/SKILL.md`, `services/product/OPENCODE_RUNTIME.md`, `references/parallel-product.md`, and `references/slideir.md`.

## Primary 2.5D Automatic Product & Frozen Baseline

- **Primary automatic mainline**: OpenCode runtime (`orchestrator=opencode`, `visual_review_backend=opencode`, `/api/v1/jobs`, `PLANNER_MCP_TOOLS`, `audit_delivery`) built on the 2.5D Layered Editable PPT architecture:
  1. **Text layer**: OCR + single-char icon-OCR guard + optional VLM glyph-verified proofreading (`parse_page_structure`), flowing `wrap` (`allow_wrap` + clamped right slack), container-symmetric centering, sibling bold stroke-density voting, native `<a:buChar>` bullets, and a **global Voronoi clean-plate pass** (`parallel_candidate_stage`) for Pass-1 neighbor/context-blocked non-logo, non-UI text.
  2. **2.5D containers & assets**: never subtract `upper_overlay_claimed` text masks from container graphics (`no text_punch_hole`), preserve `alpha=255` solid cores + 5x5 AA edge rings in `extract_rgba`, ban `>= 94%` ghost PNGs and `< 14px` container slivers, promote clean `hollow_ok` frames and `homePlate`/`adj_px` ribbons to native `Shape`, align isomorphic sibling cards, and assemble unlocked nested `<p:grpSp>` card hierarchies (zero `noGrp="1"`).
  3. **Exploded-view & Office gates**: enforce `exploded_view` checks (`scorecard.py`), `configs/fidelity_tolerance.json`, and actual PowerPoint move/delete/save-reopen checks in `validate_office` / `audit_delivery`.
- **Frozen r10 comparison baseline**: `product.parallel_pipeline.run` (`services/product/run_local.py`) stays frozen for comparisons only. Never substitute manual decks or hand-authored production planning: **Do not hand-author SlideIR** for automatic runs.

## Engineering Invariants

- **Local isolation**: Split safe subregions and keep dependencies explicit; Font sharing is not a pixel dependency.
- **No false overlays**: Never paint editable text on top of uncleared source ink; retain verified brand logos (`LOGO_OR_INTRINSIC_TEXT`) and dense embedded UI panels (`embedded_ui`) safely without duplication.
- **Honest separate reporting**: Always report visual integrity and editability separately alongside `exploded_view` counts, independent reference denominators (or `UNKNOWN`), and actual PowerPoint edit pass rates; automated PASS is never WPS or human acceptance.
- **Compiler & Windows checks**: Preserve UTF-8 BOM on `image2ppt.ps1`, run `./image2ppt.ps1 test` + `./image2ppt.ps1 demo` + `node scripts/check_demo.mjs` for SlideIR/OOXML changes, and keep compiler `buildDir` / workspace temps cleaned up (`--basetemp "$PWD/.build/pytest_tmp"`).

## References & Skill Maintenance

- Compiler & OOXML contract: `references/slideir.md` (covers `homePlate`, `snip1Rect`, `round2SameRect`, `round2DiagRect`, `adj_px`, paragraph `bullet`, nested `groups`, unlocked `noGrp`).
- Parallel product barriers, SceneGraph ownership, and Office/Go receipts: `references/parallel-product.md`.
- Legacy manual Codex restoration instructions (historical fixtures only): `references/legacy-manual-workflow.md`.
- Edit `skills/image2ppt/`, then run `python exports/sync_codex_skill.py` and `--check` to update `.agents/skills/image2ppt/`, plus `exports/build_source_package.py` and `exports/package_skill_entries.py` when packaging exports. Claude's independent source `skills/image2ppt-claude/` is maintained separately and never derived from Codex wording.

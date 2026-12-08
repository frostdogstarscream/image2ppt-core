---
name: image2ppt
description: Reconstruct slide screenshots or images into native editable PPTX, develop or debug product.native_synthesis and product.native_worker, and validate SlideIR 0.1 compilation, OOXML, and quality hard gates. Exclude freeform text-only presentation authoring without a source slide image.
---

# image2ppt

Use the original slide image as the reference for wording, numbers, geometry and visual ownership. In the automatic product, jobs enter through `/api/v1/jobs` and `product.native_worker` runs `product.native_synthesis.reconstruct_deck_native`. Do not hand-author SlideIR for an automatic job. The `opencode` setting selects the same engine. See [native product](references/native-product.md) for launch and debugging.

Keep ordinary text editable, with one block per column. Preserve logos and embedded UI as intact source assets. Split safe subregions at measured pixel boundaries. Font sharing is not a pixel dependency. Maintain opaque container interiors, unlocked groups and one owner for every visible text fragment. Carry stage decisions through typed slide state and entity lineage.

Compile saved [SlideIR 0.1](references/slideir.md) with the project wrapper. Check compiler capabilities before emitting charts or tables. Preserve the PowerShell wrapper’s UTF-8 BOM. For compiler changes run the wrapper tests, demo and demo check, and retain previews of the resulting file.

Report visual integrity and editability separately. Record SSIM, MAE and ΔE2000 p95 separately from the quality hard gate, exploded-view checks and actual PowerPoint or WPS move/delete/save/reopen results. Record the application used and any checks still pending. Preserve original inputs and prior outputs.

Maintain this skill here, sync the generated Codex entry with `python exports/sync_codex_skill.py`, run its `--check` and verify both export packages.

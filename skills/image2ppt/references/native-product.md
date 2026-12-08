# Working with the native synthesis product

Use automatic reconstruction through `product.native_synthesis.reconstruct_deck_native`; use `reconstruct_page_native` for an individual page's first-pass state. Both are exported by `services/product/product/native_synthesis/__init__.py`. Never substitute a hand-authored deck and report automatic reconstruction success. `opencode` is a compatibility alias for the same engine.

## Find the correct implementation

Paths here are relative to `services/product/product/`. Follow the stage flow under `native_synthesis/`:

1. `perception/` builds source-bound OCR/layout/LayerD evidence, anchors and masks.
2. `planning/` produces a validated blueprint and receipt from that evidence.
3. `style_layout/` measures text, geometry, containment and table grids.
4. `canvas/` reconstructs backgrounds without erasing unknown content.
5. `assets/` extracts owned visual regions with alpha and provenance.
6. `emit/` serializes SlideIR 0.1 and stages resources; `emit/grid_table.py` owns native table conversion. `emit/ir_normalize.py` selects a consistent presentation font, and the compile bridge enforces it across the deck.
7. `calibration/` verifies typography against rendered Office evidence.
8. `review/` checks regions, proposed corrections and delivery quality.
9. `orchestration/` coordinates these dependencies and produces the final deck summary. The logical listing does not require canvas processing to precede all asset extraction.

Page and deck runners are `native_synthesis/orchestration/page_runner.py` and `native_synthesis/orchestration/deck_runner.py`; `native_synthesis/pipeline.py` remains the compatible facade. Preserve typed `SlideState` and `EntityLineage` in `native_synthesis/core/`. Shared infrastructure is `model_gateway.py`, `office_host.py`, `svg_ooxml.py`, `repo_bootstrap.py` and `adapters/`. Do not create parallel transport or compiler paths.

## Invoke and inspect

From the repository root, after configuring dependencies and credentials:

```powershell
$env:PYTHONPATH = (Resolve-Path services/product).Path
python -m product.native_synthesis doctor
python scripts/run_native_synthesis.py --inputs path/to/source.png --output outputs/native-run
```

For queued work, start `python -m product.api_server --root outputs/jobs --port 8772` and submit via `/api/v1/jobs`. For the native worker, configure `IMAGE2PPT_WORKER_TOKEN` and mode/backend settings, then run `python services/product/run_native_worker.py` or `python -m product.native_worker`. The deployment wrapper is included in `scripts/sync_to_4090.py`; do not infer remote availability from a local manifest check.

Inspect page `pass1/` snapshots, source hashes, asset receipts and `slideir.json` before changing behavior. A worker's `checkpoint-done.json` binds reuse to source hash and spec digest. Do not reuse degraded `FALLBACK_DETERMINISTIC` plans as valid cache. LaMa unknown receipts remain replay barriers across adapter relocations and cache changes; completed artifacts must verify before reuse.

Read `hard_gate_summary` in the deck result along with render/backend and calibration evidence. Report failure and unavailable evidence explicitly; never convert review or audit exceptions to PASS. Keep fidelity metrics, editability and actual Office/WPS acceptance separate.

For a product change, run focused regressions and architecture gates. Changes to compiler/protocol behavior additionally require the wrapper test, demo and preview checks specified in `AGENTS.md`. Maintain this Codex source, run `python exports/sync_codex_skill.py` and `--check`, and validate both export builders. Never overwrite the independent Claude skill source. See `services/product/NATIVE_SYNTHESIS.md` for the implementation's input/output contracts and operating details, and `references/slideir.md` for the fixed compiler schema.

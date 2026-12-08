# Native 2.5D synthesis: architecture and operations

The automatic image-to-editable-PPT entrypoints are `product.native_synthesis.reconstruct_page_native` and `product.native_synthesis.reconstruct_deck_native`. The former creates one page's first-pass state and SlideIR; the latter coordinates deck style, compilation, rendering, calibration and verified review patches. `product.native_synthesis.pipeline` retains compatible imports and injectable stage hooks. The implementations live in `native_synthesis/orchestration/page_runner.py` and `native_synthesis/orchestration/deck_runner.py`.

All package paths in the table are relative to `services/product/product/native_synthesis/`. This is the logical stage flow; orchestration schedules dependencies and may extract assets before final canvas cleanup so ownership is known.

| Package | Input and responsibility | Output contract |
| --- | --- | --- |
| `perception/` | Source pixels, OCR, layout and LayerD evidence; derive anchors and masks | Source-bound evidence and `CVAnchorPack` |
| `planning/` | Perception and deck context; recognize hierarchy, text roles and native objects | Validated `NativeSlideBlueprint` and planning receipt |
| `style_layout/` | Blueprint, pixels, fonts and anchors; measure typography, containment and grids | Measured geometry/styles with one text owner per column |
| `canvas/` | Owned foreground footprints, source evidence and optional donors | Clean background with unknown pixels preserved |
| `assets/` | Visual regions, ownership masks and optional service results | `AssetBundle`, alpha-correct cutouts and provenance |
| `emit/` | Measured state, clean canvas and staged assets | SlideIR 0.1; native text/shapes/tables, unlocked groups and resource files |
| `calibration/` | Compiled deck, actual render and Office text evidence | Verified layout corrections; errors remain visible |
| `review/` | Source/render comparisons, semantic and regional evidence | Accepted/rejected patches and delivery hard-gate results |
| `orchestration/` | Page/deck state and scoped configuration | Dependency scheduling, first-pass snapshots, final deck and summary |

`core/state.py` carries typed `SlideState`; `core/lineage.py` carries transitive `EntityLineage`. `emit/ir_emitter.py` serializes, `emit/grid_table.py` emits native tables, and `emit/ir_normalize.py` unifies presentation fonts without modifying caller inputs. The compile bridge applies one family across the complete deck, preferring a CJK family when required. Source recognition belongs to the product, not the fixed compiler under `scripts/`.

Infrastructure lives one level above `native_synthesis/`, under `services/product/product/`: `model_gateway.py` owns VLM transport and redaction; `office_host.py` owns executable discovery and bounded subprocess lifetimes; `svg_ooxml.py` attaches SVG media atomically; `adapters/` contains service adapters; `repo_bootstrap.py` centralizes product import bootstrapping. LaMa reservations use a stable source/mask/endpoint/model content barrier in addition to implementation-specific request IDs. Prior unknown reservations block dispatch, and successful artifacts require matching hashes before reuse.

## Running the product

Run these commands from the repository root with dependencies and service configuration installed. The PowerShell `PYTHONPATH` setting applies to this shell; it is not a runtime mutation inside the pipeline.

```powershell
$env:PYTHONPATH = (Resolve-Path services/product).Path
python -m product.native_synthesis doctor
python scripts/run_native_synthesis.py --inputs path/to/slide.png --output outputs/native-run
python -m product.api_server --root outputs/jobs --port 8772
```

The API accepts jobs at `/api/v1/jobs`; `job_dispatch.py` routes `native_synthesis` and the compatibility alias `opencode` to the same native engine. Worker configuration requires `IMAGE2PPT_WORKER_TOKEN` from the deployment's secret configuration. Set `IMAGE2PPT_WORKER_MODE` to `pull`, `push` or `both`; configure backend URL, work root and port through `native_worker/config.py`. Both launcher forms use the same entrypoint:

```powershell
python services/product/run_native_worker.py
# Alternative, with services/product on PYTHONPATH:
python -m product.native_worker
```

`scripts/sync_to_4090.py` includes the wrapper as well as package Python files. Syncing files is not proof that a remote service is running.

## Checkpoints, cache and acceptance

Each page retains `pass1/` snapshots, its `slideir.json`, assets and source-bound receipts. Worker `checkpoint-done.json` records `source_sha256`, `specDigest` and `ir_path`; reuse must satisfy the runner's source/spec checks. Content caches are not blanket authorization to retry transport. Never cache `FALLBACK_DETERMINISTIC` as a valid blueprint, and never replay an unknown reservation after a timeout or upgrade.

The deck summary includes the final PPTX path/hash, render paths/backends, page IR paths, calibration/review evidence and `hard_gate_summary`. A file's existence or successful compilation does not establish hard-gate success. VLM review, calibration and OOXML audit errors must remain explicit. SSIM, MAE and delta-E measurements, editability, hard-gate results, and actual Office move/delete/save/reopen checks are separate evidence. Synthetic tests do not establish customer-image fidelity or WPS acceptance.

The binding engineering rules are in `AGENTS.md`. Gen 0–6 workflows are available only at local tag `archive/pre-m7-legacy`; they are not alternate current production paths.

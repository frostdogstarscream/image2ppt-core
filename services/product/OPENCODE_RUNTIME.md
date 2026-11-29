# OpenCode autonomous runtime

The runtime uses OpenCode 2.1.4, MCP 1.3.0 and Pydantic 2.10.x. It powers the **2.5D Layered Editable PPT Architecture**: semantic classification (`parse_page_structure`), global text inventory & Voronoi clean-plate recovery, intact 2.5D container reconstruction (`homePlate`/`adj_px`, paragraph bullets, isomorphic sibling alignment, nested unlocked `<p:grpSp>` groups), solid-core RGBA asset extraction, actual PowerPoint verification, and exploded-view delivery auditing.

## Host-precomputed uploads

New OpenCode uploads run deterministic perception on up to two pages concurrently, then batch 2.5D reconstruction, candidate validation, commit, compilation and actual Office checks. `host-baseline/manifest.json` identifies the immutable control PPTX, scorecard and state. The 4090 detector configuration uses `IMAGE2PPT_EXPERIMENT_CONFIG`.

`get_job_context` gives a compact issue index per page (spatial blocks up to 30 stable marks) plus semantic structure references. The Agent can refine routes (`plan_marked_page`), re-read uncertain lines (`review_numbered_text`), call `batch_reconstruct_page` / `crop_region`, and deliver via `compose_delivery` + `validate_office` + `audit_delivery` + `record_visual_review` + `finalize_job`.

Both baseline and agent arms share the same immutable source. The regression gate (`host_baseline.regressions`) verifies Office PASS, editable object & native field counts, OCR hits, and local visual fidelity while exempting newly native-verified `shape`/`table`/`chart` upgrades from pixel-diff regressions. `configs/fidelity_tolerance.json` caps structured plate content (`max_succeeded_raster_plate_content_fraction: 0.35` on multi-element pages) and enforces `exploded_view_gate` (zero `text_punch_hole`, zero `ghost_png`, zero `noGrp="1"`, and `min_non_logo_line_recall >= 0.95` outside `embedded_ui`).

Run `services/experiments/evaluate_two_pages.py` or `services/experiments/run_native_benchmark.py` with frozen Holdout/workbench manifests for before/after Office-verified comparisons. Keep evaluation artifacts outside Git.

## Launch

Install `services/product/requirements.txt` in a dedicated environment with `.runtime/parallel-services.json` and the fixed Node/`@oai/artifact-tool` runtime. Use a short jobs root on Windows.

```powershell
$env:PYTHONPATH="$PWD/services/product"
$env:IMAGE2PPT_PRODUCT_TOKEN=[Guid]::NewGuid().ToString('N')
python -m product.runtime.launch --root F:/i2oc/jobs --port 8771 --prompt-key
```

Set `IMAGE2PPT_AGENT_PROVIDER=opencode_go`, `IMAGE2PPT_AGENT_MODEL=qwen3.8-flash` (or configured model) and inject `IMAGE2PPT_AGENT_API_KEY` via host bootstrap or `--prompt-key`. Submit ordered files to `POST /api/v1/jobs` (`orchestrator=opencode`, `visual_review_backend=opencode`) and query `/api/v1/jobs/{id}` / artifacts.

## MCP Tool Profiles & 2.5D Guarantees

- **`tool_profile=planner` (default for bound OpenCode jobs)**: exposes `PLANNER_MCP_TOOLS` (`get_job_context`, `get_evidence`, `prepare_page_evidence`, `parse_page_structure`, `plan_marked_page`, `review_numbered_text`, `batch_reconstruct_page`, `crop_region`, `commit_candidate`, `compose_delivery`, `validate_office`, `audit_delivery`, `record_visual_review`, `finalize_job`), reducing agent turn chatter while keeping all safety gates active.
- **`tool_profile=basic`**: exposes low-level composable primitives (`create_scene`, `complete_text_mask`, `fit_background`, `segment_object`, `unmix_foreground`, etc.) without batch shortcuts.
- **`tool_profile=all`**: exposes the complete `TOOLS` schema catalog for diagnostics and benchmarks.

Core 2.5D runtime guarantees enforced across `ppt-rebuild` + `services/product`:
1. **Global Voronoi Clean-Plate Fallback**: non-logo, non-`embedded_ui` `RESOLVED` texts blocked by neighbor/context failures in Pass 1 are cleanly erased once across pairwise-disjoint Voronoi territories and staged via `parallel_candidate_stage.stage`.
2. **No Text Punch-Holes & Solid Core Unmix**: `container_stage.py` isolates `upper_overlay_claimed` from `surface_only_claimed`, `extract_rgba` preserves `alpha=255` opaque cores over 5x5 local AA projection, clean `hollow_ok` frames promote to native `Shape`, `<14px` slivers and `>= 94%` ghost PNGs are rejected, and `parallel_rebuild.adapt()` sanitizes ghost/buried container PNGs before compilation.
3. **Typography & Editable OOXML**: `parallel_rebuild.py` + `pptx_xml.py` emit flowing wrapped text (`allow_wrap` + right slack), container-symmetric centering, sibling bold stroke-density voting, native `<a:buChar>` bullets, native `homePlate` with `adj_px`, nested `<p:grpSp>` card hierarchies, and zero `noGrp="1"` locks.
4. **Exploded-View Gates & Fast Delivery**: `scorecard.py` reports `exploded_view` (`nogrp_lock_count`, `ghost_png_count`, `washed_out_asset_count`, `text_punch_hole_count`) and `independent_review.run_delivery_audit` blocks critical 2.5D defects before finalization. (`audit_delivery` automatically invokes `compose_delivery` and `validate_office` when stale/missing and auto-signs `visual_review` when both stateless audit and `office` report `PASS`, preventing `AGENT_ENDED_BEFORE_FINALIZATION` fallbacks.) Intermediate `batch` candidate validations use fast `actions=('delete',)` while final `validate_office` runs full `('delete', 'move-scale')`.

## Office worker & Windows host

- `RuntimeService.resolve_office_mode` selects `local` or `remote` from per-job `request.json` (`office_mode`), host `office-mode.json`, or `IMAGE2PPT_OFFICE_MODE` (pass `--office-mode local|remote` on `runtime.client` / `run_native_benchmark.py`).
- Local Office checks dispatch `PowerPoint.Application` and fall back to `KWPP.Application` (WPS Presentation), with `0.12pt` font-size quantization tolerance and standalone `\r` run normalization in `parallel_office.py`. Remote mode uses `python -m product.runtime.office_bridge`.
- Production 4090 deployment uses `product.runtime.windows_host --root F:/i2oc` (port `8772`, OpenCode `14100`, GPU detectors `18840`/`18841`/`18847`), client CLI `services/product/opencode_client.py`, and safe hash-verified code sync via `scripts/sync_to_4090.py`.

## Checks

```powershell
python -m pytest services/product/tests/test_opencode_runtime.py services/product/tests/test_25d_architecture_gates.py -q
./image2ppt.ps1 test
./image2ppt.ps1 demo
node scripts/check_demo.mjs
```

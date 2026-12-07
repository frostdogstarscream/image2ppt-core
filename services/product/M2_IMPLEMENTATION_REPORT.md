# M2 implementation and verification

Implemented native grid-table promotion, offline chart-label measurement and deterministic delivery telemetry on `frostdogstarscream/lumpfish`. No protected compiler files were changed. No remote push was performed.

## Behavior

- `emit/data_graphics.py` reads literal compiler capability flags in Python, retaining the cached Node fallback for an unrecognized declaration format. Chart label extents and original-frame fit checks use offline font metrics; emission no longer imports COM or recursively compiles a presentation.
- `emit/grid_table.py` recognizes text-only grids from table regions or card/header containers, requires at least three columns and three rows, accounts for every overlapping text node, rejects column straddling and image/widget contamination, and emits one native table. Horizontal and vertical divider evidence can bound cells. Empty cells and two vertically stacked text fragments are supported.
- Cell typography preserves measured color, bold and alignment, with conservative half-point font sizes of at least 5.5 points and explicit insets. Unrepresentable grids remain unchanged.
- Ownership verification consumes text evidence in row-major order, skips empty cells and verifies concatenated fragment text against the exact compiled cell name. Table calibration can register a cell backed by two source fragments.
- `review/quality_hard_gate.py` reports blueprint fallback status/error, icon/text coverage, text collisions and invalid ownership per page and per deck. `deck_runner.py` includes the aggregate in both its return value and `summary.json` using final-render text layouts.

## Verification

The requested eight-file pytest command was run with the requested extended-length `.build/m2-verify` basetemp. Result: **148 passed, 1 failed**.

The failure is `test_composition_regressions.py::test_export_keeps_native_chart_labels_table_edges_and_validation_receipt`. The installed presentation finalizer rejects its chart with `PRESENTATION_VALIDATION_FAILED`, validator `chart-data-snapshot`: “Missing chart source for ppt/slides/charts/chart1.xml.” The compiler scripts, compiler bridge and failing test have zero diff against M1 commit `217bfad642d87f30b241843b7f58486603650b74`. This is an unresolved validation incompatibility in the unchanged compilation route; no test was weakened and no protected file was edited. Full output is retained locally at `.build/m2-pytest.log`.

The new M2 tests pass, including an unmocked compiler run with a 1280×720 synthetic enterprise fixture. ZIP/XML inspection confirms one `<a:tbl>`, nine `<a:tr>` rows and seven cells per row; all 63 source text nodes are consumed with no invalid owners. The retained output is `.build/m2-verify/test_dense_enterprise_table_re0/compiled/result.pptx`; its preview was visually inspected. This is synthetic protocol verification, not live AI应用4 reconstruction or actual PowerPoint editing acceptance.

Other checks cover icon and checkbox rejection, legacy two-column tables and horizontal bars, COM/subprocess prohibition during emission, empty and merged cells, calibration acceptance/rejection, container discovery, column-boundary rejection and all four delivery invariants. The modular-structure suite passes; `deck_runner.py` has 675 lines.

## Remaining limitations for coordinator review

- Clean underlying row/header/frame rectangles and divider strokes remain editable shapes beneath transparent cells to preserve their exact appearance. The requested removal of all internal divider and redundant row-shape objects is **not implemented**; removing them without a faithful replacement would erase visible rules or fills. Native table text promotion and ownership are complete for accepted candidates.
- The unchanged chart-data-source validation failure must be resolved before claiming the full required suite is green. No claim of complete M2 acceptance is made.
- Offline chart metrics are conservative estimates. Actual Office rendering and editing remain separate acceptance steps.

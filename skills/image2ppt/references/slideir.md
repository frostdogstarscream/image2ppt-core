# SlideIR 0.1

This protocol is a single-page reconstruction contract. It accepts `text`, `shape`, and `image` nodes, plus real groups; native `table` and `chart` nodes are accepted only in builds whose `doctor` reports `native_tables` / `native_charts` as supported, and are explicit image fallbacks everywhere else. The compiler rejects unsupported types rather than silently skipping them.

```json
{
  "schema_version": "0.1",
  "source_image": "source/page.png",
  "source_sha256": "<sha256 of source/page.png>",
  "canvas": {"source_px": [1920, 1080], "target_px": [1280, 720]},
  "background": {"color": "FFFFFF"},
  "review_status": "needs_review",
  "review_notes": ["字体为候选；请核对关键数值。"],
  "evidence": [
    {"id": "text-001", "kind": "text", "bbox": [120,80,1500,100], "text": "业务规划"}
  ],
  "assets": [],
  "groups": [],
  "nodes": [
    {
      "id": "title", "type": "text", "bbox": [120,80,1500,100], "z": 10,
      "evidence_ids": ["text-001"], "text": "业务规划",
      "font": {"latin": "Microsoft YaHei", "ea": "Microsoft YaHei", "size_pt": 32},
      "bold": true, "color": "222222", "align": "left", "wrap": false
    }
  ]
}
```

## Geometry and text

SlideIR 0.1 describes a font with `{latin, ea, size_pt}`. Current `@oai/artifact-tool` packaging requires one presentation font family for a newly authored design. The product applies this rule in `emit/ir_normalize.py`.

- `bbox` always means `[x, y, width, height]` in source-page pixels. All values must be finite; width and height positive. Nodes must stay within the page. For a horizontal/vertical line, use a thin positive rectangle rather than zero width/height.
- Source and target must have the same aspect ratio within one pixel of rounding. No silent stretching/cropping. Target pixels describe a 96-DPI presentation canvas; the resulting EMU size is `target_px * 9525`.
- Nodes require unique IDs and unique integer `z` values; ascending z means bottom to top. Source evidence can have overlapping bounding boxes.
- Text preserves `\n`. `font.size_pt`, `line_spacing_pt` are target points. `align` is `left`, `center`, or `right`. `wrap` defaults to false. Optional legacy `runs` is a single-line array of `{text, bold?, color?}` with concatenated text exactly equal to `text`.
- A plain single-line text shape can specify `character_spacing_pt` between −10 and 20 target points. The value adjusts native character spacing and is applied to unformatted single-line strings.
- Optional `paragraphs` is a nonempty array of up to 100 entries. Each entry has single-line `text`, full `font: {latin,ea,size_pt}`, `color`, and boolean `bold`. Optional fields are `align`, `line_spacing_pt`, nonnegative `space_before_pt` / `space_after_pt`, nonnegative source-pixel `left_indent_px`, and `bullet` (`{char, color?, size_pct?}`, emitted as native `<a:buChar>` with hanging indent). The entries' texts joined with `\n` must equal the node's `text`. Each entry becomes an actual paragraph inside the same native text box.
- A paragraph may contain `runs: [{text,font?,color?,bold?}]`. Runs concatenate exactly to that paragraph's text. A run font, if present, declares all three font fields. Omitted run styling inherits the paragraph. Node-level legacy `runs` and `paragraphs` are mutually exclusive. Existing nodes without `paragraphs` retain their prior behavior. The compiler font policy includes paragraph and run fonts, and the OOXML adapter preserves these styles after Artifact Tool export.
- Each text node requires a text evidence item whose content equals `text`; changes to content require `text_override_reason`. An override is retained in the quality report and requires review.
- Shape `geometry` accepts `rect`, `roundRect`, `ellipse`, `line`, the flow-diagram, arrow, and connector presets `chevron`, `pentagon`, `rightArrow`, `leftArrow`, `upArrow`, `downArrow`, `homePlate`, `straightConnector1`, `bentConnector3`, `curvedConnector3`, the corner/polygon presets `trapezoid`, `parallelogram`, `hexagon`, `diamond`, `triangle`, `snip1Rect`, `round2SameRect`, `round2DiagRect`, and freeform vector `custom`. That is the whole list: the engine carries many more presets, but this pipeline only accepts what it has compiled and what `doctor` confirms the installed build still provides. Optional `adj_px` specifies geometry tip/corner depth in source pixels (mapped to OOXML `<a:avLst>` guide values). `fill` is a six-digit RGB color or `none`, `fill_opacity` is optional opacity in `[0, 1]`, `line` is `{color,width_pt,opacity?,dash?,head_end?,tail_end?}` (`dash` in `solid`|`dash`|`dot`; arrowheads in `none`|`triangle`|`stealth`|`oval`) or omitted. Optional `shadow` is `{color,opacity,blur_px,offset_x_px,offset_y_px}`. When `geometry` is `custom`, `custom_paths` is required (`1—64` `{width,height,commands}` objects using `moveTo`, `lineTo`, `cubicBezierTo`, `close` commands). Decorations recreated from a source are still evidence-backed shapes.
- Optional `corner_radius_px` is a source-pixel radius, converted with the page geometry. Optional `fill_gradient` is `{angle_deg,stops:[{offset:0,color:"FFF8FA",opacity?:0.8},{offset:100000,color:"FFF0F4"}]}`; offsets are strictly increasing from 0 to 100000. These are native editable shape properties.

## Tables

A `table` node is a native PowerPoint table. It is accepted only where `doctor` reports `native_tables`, and is an image fallback everywhere else.

- `{id,type:"table",bbox,z,evidence_ids,rows,font}` plus optional `column_tracks`, `header_row`, `banded_rows`, `row_heights`, `merges`, `cell_styles`, and uniform cell `borders` (`{color,width_pt}`). `rows` is the whole grid as a 2D array of strings or finite numbers; the row and column counts follow from it. A cell string is at most 2048 characters, the grid at most 2000 rows by 100 columns, and one page may hold at most 100 tables — the same bounds the delivered package is validated against, so an IR that validates here cannot produce a table the finalizer refuses.
- `font` is required and has the same shape as a text node's: `{latin,ea,size_pt}`. The engine would otherwise leave the cells on its own default family, which no build approves; declaring the font is the author's choice, and `ea` / `latin` are applied.
- Optional `column_tracks` is one `{mode:"fr"|"fixed",value}` per column, matching the column count; `fixed` values are target pixels.
- The native table can keep editable row backgrounds, separators, and icons in view with `transparent_cells: true`. Each `cell_styles` record identifies a zero-based `row` and `column`. It may specify `fill`, `color`, `bold`, `font_size_pt`, `align` (left, center, or right), `line_spacing_pt`, and `character_spacing_pt` (extra space between characters in target points, −10 to 20). Optional `insets` are four nonnegative target-pixel offsets in left, right, top, bottom order and anchor the cell text to the top.
- A table owns the original evidence for its cell strings. Individually editable artwork keeps its original evidence.
- A table may be laid out taller than its `bbox`; that is reported as `native_table_overflow`, which is a review diagnostic and does not fail the build.

## Charts

A `chart` node is a native PowerPoint chart. It is accepted only where `doctor` reports `native_charts`, and is an image fallback everywhere else.

- For a measured single-series horizontal chart (`chart_type: "bar"`, `bar_direction: "bar"`), `bar_layout` accepts `plot` (left, top, width, height as frame fractions), positive axis `maximum`, Office `gap_width` (integer 0–500), one RGB `point_colors` entry per category, `category_color`, `label_color`, and `label_size_pt`. Optional fields are `label_bold` and `point_gradients`. Each gradient entry is either `null` for a solid bar or `{angle_deg, colors: [startRGB, endRGB]}` with an angle of 0 or 90 degrees. Category order is top to bottom.
- With this layout, `value_format` applies to the chart's native labels and value axis. An editable 35% value uses `0.35` in the series and `0%` for the format. Its bar and label update from the embedded workbook.

- `{id,type:"chart",bbox,z,evidence_ids,chart_type,font,categories,series}` plus optional `title`, `has_legend`, `legend_position`, `show_data_labels`, `value_format` (Excel/OOXML number format string such as `0%` or `#,##0`), `bar_direction` (`column`|`bar`), and `bar_grouping` (`clustered`|`stacked`|`percentStacked`). `chart_type` is one of `bar`, `line`, `area`, `pie`, `doughnut`. `categories` is 1—1000 strings, `series` is 1—128 entries of `{name,values,color?}`, and every series has exactly one value per category.
- `font` is required, for the same reason as a table: the chart's title, axis and legend text would otherwise inherit the theme's family, which no build approves. `ea` is the one applied.
- `title` is optional. An absent title produces no title element, which the delivered package accepts; but when a title is given it must be a real one — an empty string, or the engine's own placeholder, fails the build's title gate.
- Data is literal. The compiler declares the chart's owning slide to the finalizer and enables the literal-workbook snapshot, so the delivered file carries an engine-generated embedded workbook whose values reconcile exactly with the chart's caches. That workbook is a **snapshot of the values**: no source formulas are recovered or claimed, and the review notes should say so.
- Prefer `title` when the source chart shows one, and a review note when it does not — an untitled chart that came from a titled source is a silent fidelity loss.

## Evidence ownership and assets

- Inventory source content in `evidence`. Each item needs one owner: a node's `evidence_ids`, an image asset's `contains_evidence_ids` through its node, or `unresolved_evidence_ids`. Duplicate ownership and omitted evidence fail validation. An unresolved item requires `needs_review`; it is not permission to omit it from a delivered result.
- A text node cannot silently change source evidence wording. Native text plus an image that still contains that evidence is prohibited. This rule is not mechanically enforced: validation compares evidence IDs, never overlapping pixels, so a crop whose pixels still show a text a sibling native node re-emits will pass every check. Honouring it is the author's responsibility, and the quality report will not detect a violation.
- Image node: `{id,type:"image",bbox,z,asset_id,evidence_ids:[]}`, plus optional `corner_radius_px`, `clip_geometry` (`rect`|`roundRect`|`ellipse`), and normalized `crop: [left, top, right, bottom]` (each in `[0, 1)`). Asset: `{id,path,contains_evidence_ids:[],purpose:"module"|"cleaned_background",sha256}`. Paths are local relative paths confined to the run directory; URLs and absolute/traversal paths are rejected. SHA-256 is checked before embedding. A decomposed region is still `purpose:"module"`; its reduced extent is expressed by `contains_evidence_ids`, not by a new purpose.
- `background.asset_id` may reference a cleaned background. It is compiled beneath all nodes. Retained content ownership is validated. Declaring a background clean does not establish that it was successfully repaired; compare source and perturbation previews.
- Rebuilding natively must never bake body/title text into `source-plate` or punch `alpha=0` text holes into lower container PNGs. Visual fidelity and native editability are evaluated under two-tier native-first tolerance (`configs/fidelity_tolerance.json`) plus exploded-view checks (`scorecard.py`), so minor pixel drift from local font substitution does not force fallback to flat crops.
- Every asset must be used once (`purpose: "module"` or `"cleaned_background"`), keep solid cores opaque (`alpha=255`) with clean anti-aliased boundaries, and avoid `>=94%`-transparent ghost frames or slivers (`<14px` at canonical 1080p scale). Crop from the preserved page; do not redraw logos or photos.
- Only PNG and JPEG are embedded. Convert other formats during preparation.

## Groups and review

- Group: `{id,member_ids:["card-background","card-title","card-body"]}` (where inner sub-groups listed earlier in `groups` may also be referenced as members of an outer group for nested `<p:grpSp>`). Flattened leaf nodes must be consecutive in sorted z-order, each node or sub-group in at most one parent group. Members retain absolute source coordinates; the OOXML adapter strips `noGrp="1"` locks so users can also group/ungroup freely in PowerPoint/WPS, and writes group transforms preserving positions.
- `review_status` is `needs_review` or `source_checked`. `source_checked` records an agent source comparison; it does not mean human acceptance or PowerPoint/WPS acceptance.
- A generated quality report records package checks, native object counts, image fallbacks, warnings, source hash, renderer identity and a separate `human_acceptance: false`.
- Do not store model-generated code in the IR. The compiler runs only the fixed project code and local asset processing.


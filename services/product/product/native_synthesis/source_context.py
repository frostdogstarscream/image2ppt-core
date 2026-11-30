"""Describe source UI and scenery before the layout solver changes any bounds."""
from .contracts import NativeSlideBlueprint


def embedded_panel_bounds(plan: NativeSlideBlueprint) -> dict[str, list[float]]:
    children = {}
    for item in (*plan.shapes, *plan.visual_assets, *plan.text_blocks):
        children.setdefault(item.parent_id, []).append(item)
    panels = {}
    for frame in plan.shapes:
        if frame.role != 'outer_group_frame' or frame.parent_id:
            continue
        pending = list(children.get(frame.id, []))
        family = {}
        while pending:
            item = pending.pop()
            if item.id not in family and item.id != frame.id:
                family[item.id] = item
                pending.extend(children.get(item.id, []))
        if not any(getattr(item, 'role', '') == 'dropdown_box' for item in family.values()):
            continue
        if not any(getattr(item, 'asset_kind', '') == 'photo' for item in family.values()):
            continue
        if len({key for item in family.values() for key in getattr(item, 'ocr_ids', [])}) < 10:
            continue
        x = min(item.bbox[0] for item in family.values())
        y = min(item.bbox[1] for item in family.values())
        right = max(item.bbox[0] + item.bbox[2] for item in family.values())
        bottom = max(item.bbox[1] + item.bbox[3] for item in family.values())
        fx, fy, fw, fh = frame.bbox
        if fx <= x < right <= fx + fw and fy <= y < bottom <= fy + fh:
            panels[frame.id] = [x, y, right - x, bottom - y]
    return panels


def source_scene_context(plan: NativeSlideBlueprint, source_sha256: str) -> dict:
    ui = [list(a.bbox) for a in plan.visual_assets if a.asset_kind == 'embedded_ui']
    panels = embedded_panel_bounds(plan)
    ui.extend(panels.values())
    # A dense business page can also contain a photo background. It does not
    # establish that the content inside that region is decorative scenery.
    sparse_title = (len(plan.text_blocks) <= 10 and any(t.role == 'main_title' for t in plan.text_blocks)
                    and not any(s.role in ('card', 'subcard', 'outer_group_frame') for s in plan.shapes))
    scenery = plan.background.scenery_keep_bboxes if sparse_title and plan.background.mode == 'scenery_cleanplate' else []
    return {'source_sha256': source_sha256, 'embedded_ui': ui, 'panel_ids': list(panels), 'scenery': scenery}

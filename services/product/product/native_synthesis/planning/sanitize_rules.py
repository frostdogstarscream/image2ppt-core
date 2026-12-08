"""planning / sanitize_rules implementation."""
from __future__ import annotations
from ..core.color_lab import delta_e_cie2000
from ..core.color_lab import rgb_to_lab
from ..perception.canvas_field import measure_boundary_de2000
from ..perception.ridge_outline import _ridge_outline
from ..contracts import CleanedOCRLine, NativeShapeSpec, TextBlockSpec
from ..core.geometry import center_in as _center_in
from ..core.geometry import clip_box_preserve_size as _clip_box
from ..core.geometry import inter_area as _inter_area
from ..core.geometry import iou as _iou
from ..core.geometry import union_boxes as _union_boxes
from collections import Counter
from difflib import SequenceMatcher
import cv2
import numpy as np
import re


def _release_sibling_anchor_collisions(shapes):
    claimed = set()
    for shape in shapes:
        ids = ([shape.anchor_id] if shape.anchor_id else []) + list(shape.merge_anchor_ids)
        keys = {(shape.parent_id, shape.role, aid) for aid in ids}
        if keys & claimed:
            shape.anchor_id = None
            shape.merge_anchor_ids = []
            shape.bbox_source = 'vlm_fallback'
        else:
            claimed.update(keys)

def _correct_domain_ocr(text: str) -> str:
    """Historical compatibility export: preserve source wording verbatim."""
    return text

def _is_valid_ocr_typo_fix(raw_text: str, new_text: str, *, score: float = 0.0) -> bool:
    """Allow localized 1-2 character OCR typo corrections & single glued bar digit strips ('103'->'03', '021'->'02')
    while blocking numeric hallucinations."""
    r = re.sub(r'\s+', '', raw_text or '')
    n = re.sub(r'\s+', '', new_text or '')
    if not n or n == r:
        return False
    if abs(len(n) - len(r)) > 2:
        return False
    r_nums = re.findall(r'[\d%‰]+', r)
    n_nums = re.findall(r'[\d%‰]+', n)
    # Permit stripping a single glued vertical-bar misread digit ('1'/'I' prefix on '103' or suffix on '021')
    if r_nums != n_nums and not (re.fullmatch(r'0[1-9]', n) and r in ('1' + n, n + '1')):
        return False
    if len(r) == len(n) + 1 and (r[1:] == n and r[0] in '1Il|丨｜' or r[:-1] == n and r[-1] in '1Il|丨｜'):
        return True
    if r_nums != n_nums:
        return False
    # A language-model suggestion alone is weak evidence against clear OCR ink.
    if score >= 0.995:
        if len(r) != len(n) or len(r) < 4:
            return False
        changed = [(a, b) for a, b in zip(r, n) if a != b]
        return len(changed) == 1 and all('\u4e00' <= char <= '\u9fff' for char in changed[0])
    changes = SequenceMatcher(None, r, n, autojunk=False).get_opcodes()
    return sum(max(j-i, v-u) for op, i, j, u, v in changes if op != 'equal') <= 2

def has_visible_ellipse_surface(
    src_lab: np.ndarray, bbox: list[float], fg_excl_mask: np.ndarray | None = None,
) -> bool:
    """Require a consistent inner/outer color step around a low-contrast disc."""
    x, y, width, height = bbox
    if min(width, height) < 16:
        return False
    cx, cy = x + width / 2, y + height / 2
    x0, y0 = max(0, int(cx - width * .63)), max(0, int(cy - height * .63))
    x1 = min(src_lab.shape[1], int(cx + width * .63) + 1)
    y1 = min(src_lab.shape[0], int(cy + height * .63) + 1)
    yy, xx = np.mgrid[y0:y1, x0:x1]
    dx, dy = (xx - cx) / (width / 2), (yy - cy) / (height / 2)
    radius = np.hypot(dx, dy)
    usable = ~fg_excl_mask[y0:y1, x0:x1] if fg_excl_mask is not None else np.ones(radius.shape, bool)
    inner = usable & (radius >= .78) & (radius <= .91)
    outer = usable & (radius >= 1.06) & (radius <= 1.20)
    local = src_lab[y0:y1, x0:x1]
    steps = []
    for quadrant in ((dx < 0) & (dy < 0), (dx >= 0) & (dy < 0), (dx < 0) & (dy >= 0), (dx >= 0) & (dy >= 0)):
        inside, outside = local[quadrant & inner], local[quadrant & outer]
        if min(len(inside), len(outside)) < 8:
            return False
        a, b = np.median(inside, axis=0), np.median(outside, axis=0)
        if delta_e_cie2000(a, b) < 1.8:
            return False
        steps.append(a-b)
    direction = np.mean(steps, axis=0)
    return all(np.dot(step, direction) > .6 * np.linalg.norm(step) * np.linalg.norm(direction) for step in steps)

def _is_clean_overlay_card_surface(src_lab: np.ndarray | None, bbox: list[float], ink_mask: np.ndarray | None) -> bool:
    """Return True only if non-ink interior pixels form a smooth uniform/linear-plane card surface
    (`iqr_L <= 26.0` AND 2D linear CIELAB plane residual `p90 <= 10.5`, `p97 <= 18.0`),
    rejecting textured charts, dark device bezels, and dense smartphone mockups."""
    if src_lab is None:
        return False
    h, w = src_lab.shape[:2]
    x0, y0 = max(0, int(round(bbox[0])) + 4), max(0, int(round(bbox[1])) + 4)
    x1, y1 = min(w, int(round(bbox[0] + bbox[2])) - 4), min(h, int(round(bbox[1] + bbox[3])) - 4)
    if x1 - x0 < 16 or y1 - y0 < 12:
        return False
    sub = src_lab[y0:y1, x0:x1]
    sh_s, sw_s = sub.shape[:2]
    if ink_mask is not None:
        non_ink = ~ink_mask[y0:y1, x0:x1]
        use_m = non_ink if int(non_ink.sum()) >= 24 else np.ones((sh_s, sw_s), dtype=bool)
    else:
        use_m = np.ones((sh_s, sw_s), dtype=bool)
    yy, xx = np.nonzero(use_m)
    pts = sub[yy, xx]
    if len(pts) < 24:
        return False
    iqr_L = float(np.percentile(pts[:, 0], 82) - np.percentile(pts[:, 0], 18))
    if iqr_L > 26.0:
        return False
    ny = (yy.astype(np.float32) / max(1.0, float(sh_s))) - 0.5
    nx = (xx.astype(np.float32) / max(1.0, float(sw_s))) - 0.5
    A = np.column_stack([np.ones_like(nx), nx, ny])
    coefs, *_ = np.linalg.lstsq(A, pts.astype(np.float32), rcond=None)
    pred_lab = A @ coefs
    de_res = delta_e_cie2000(pts.astype(np.float32), pred_lab.astype(np.float32))
    if np.percentile(de_res, 90) > 10.5 or np.percentile(de_res, 97) > 18.0:
        return False
    # A thin plot trace can cover less than 3% of the region but still encode
    # its main content. Keep large connected marks left after removing glyph ink.
    residual = np.zeros(use_m.shape, dtype=np.uint8)
    residual[yy, xx] = de_res > 18.0
    _, _, components, _ = cv2.connectedComponentsWithStats(residual, connectivity=8)
    for _, _, width, height, area in components[1:]:
        if width >= max(24, sw_s * 0.35) and height >= max(5, sh_s * 0.06) and area >= width:
            return False
    return True

def _trim_text_bbox_against_obstacles(
    tb_bbox: list[float],
    icon_boxes: list[list[float]],
    bar_boxes: list[list[float]],
    w: int,
    h: int,
) -> list[float]:
    """Trim left edge of a text bbox past same-row overlapping icons, vertical accent bars, and inline dividers."""
    cur = list(tb_bbox)
    for ib in icon_boxes:
        ic_cx = ib[0] + ib[2] * 0.5
        ic_cy = ib[1] + ib[3] * 0.5
        cur_cy = cur[1] + cur[3] * 0.5
        ov_y = min(cur[1] + cur[3], ib[1] + ib[3]) - max(cur[1], ib[1])
        same_row = ov_y >= 0.52 * min(cur[3], ib[3]) and abs(ic_cy - cur_cy) <= 0.55 * max(cur[3], ib[3])
        if (
            same_row
            and ib[0] + ib[2] <= tb_bbox[0] + min(1.8 * ib[2] + 24 * min(w, h) / 1080, .35 * tb_bbox[2])
            and ic_cx < cur[0] + cur[2] * 0.58
            and _inter_area(ib, cur) >= 0.25 * max(1.0, min(ib[2] * ib[3], cur[2] * cur[3]))
            and (cur[0] + cur[2]) > (ib[0] + ib[2] + 12.0)
        ):
            nx0 = min(cur[0] + cur[2] - 14.0, ib[0] + ib[2] + 4.0)
            if nx0 > cur[0] and cur[0] + cur[2] - nx0 >= .65 * tb_bbox[2]:
                cur = _clip_box([nx0, cur[1], (cur[0] + cur[2]) - nx0, cur[3]], w, h)

    for bb in bar_boxes:
        if bb[2] > 26.0 or bb[3] < max(12.0, bb[2] * 1.4):
            continue
        b_cx = bb[0] + bb[2] * 0.5
        ov_y = min(cur[1] + cur[3], bb[1] + bb[3]) - max(cur[1], bb[1])
        if (
            b_cx < cur[0] + cur[2] * 0.45
            and ov_y >= 0.35 * min(cur[3], bb[3])
            and (bb[0] + bb[2]) > (cur[0] - 4.0)
            and (cur[0] + cur[2]) > (bb[0] + bb[2] + 16.0)
        ):
            gap = 4.0 if bb[2] <= 4.0 else 8.0
            nx0 = bb[0] + bb[2] + gap
            rem_w = (cur[0] + cur[2]) - nx0
            if nx0 > cur[0] and rem_w >= max(28.0, tb_bbox[2] * 0.65):
                cur = _clip_box([nx0, cur[1], rem_w, cur[3]], w, h)
    return cur

def _ground_compact_children(bp, anchor_by_id, w, h, locked_fields=None):
    """Keep an explicitly owned widget glyph inside its compact host before anchor expansion."""
    compact_hosts = {
        s.id: s
        for s in bp.shapes
        if max(s.bbox[2:]) <= 180
        and s.role in ('subcard', 'circle_badge', 'header_pill', 'section_tag', 'arrow_tag')
    }
    for child in (*bp.shapes, *bp.visual_assets):
        host = compact_hosts.get(child.parent_id)
        if host is None or 'bbox' in (locked_fields or {}).get(child.id, ()):
            continue
        anchors = [
            anchor_by_id[key].source_bbox
            for key in [child.anchor_id, *child.merge_anchor_ids]
            if key in anchor_by_id
        ]
        resolved = _union_boxes(anchors, w, h) if anchors else child.bbox
        if _inter_area(resolved, host.bbox) >= 0.20 * resolved[2] * resolved[3]:
            if anchors and _inter_area(child.bbox, host.bbox) < 0.20 * child.bbox[2] * child.bbox[3]:
                child.bbox = list(resolved)
            continue
        child.anchor_id = None
        child.merge_anchor_ids = []
        child.bbox_source = 'vlm_fallback'
        if _inter_area(child.bbox, host.bbox) < 0.20 * child.bbox[2] * child.bbox[3]:
            x, y, width, height = host.bbox
            cw, ch = min(0.7 * width, child.bbox[2]), min(0.7 * height, child.bbox[3])
            child.bbox = [x + (width - cw) / 2, y + (height - ch) / 2, cw, ch]
    return compact_hosts

def rejects_anchor_geometry(shape, original, candidate, child_boxes, peers):
    """Reject anchors that cut existing children or merge separate round badges.

    Peers are immutable (id, role, bbox) observations from before anchor binding.
    """
    expanded = [candidate[0] - 4, candidate[1] - 4, candidate[2] + 8, candidate[3] + 8]
    for child in child_boxes:
        if not _center_in(child, original):
            continue
        if not _center_in(child, expanded):
            return True
        area = max(1.0, child[2] * child[3])
        if _inter_area(child, original) < .85 * area:
            continue
        if _inter_area(child, expanded) < .80 * area:
            return True
        for axis in (0, 1):
            size = axis + 2
            old_start = original[axis] - child[axis]
            new_start = expanded[axis] - child[axis]
            old_end = child[axis] + child[size] - original[axis] - original[size]
            new_end = child[axis] + child[size] - expanded[axis] - expanded[size]
            if (old_start <= 12 and new_start > 20) or (old_end <= 12 and new_end > 20):
                return True
    if shape.role == 'circle_badge' and shape.geometry == 'ellipse':
        if min(candidate[2:]) / max(1.0, max(candidate[2:])) < .75:
            return True
        if candidate[2] * candidate[3] > 1.65 * max(1.0, original[2] * original[3]):
            return True
        return any(ident != shape.id and role == 'circle_badge'
                   and _center_in(box, candidate) and not _center_in(box, original)
                   for ident, role, box in peers)
    return False

def _is_ocr_covered_by_clean_texts(
    lbb: list[float],
    txt: str,
    clean_texts: list[TextBlockSpec],
    ocr_by_id: dict[str, CleanedOCRLine],
) -> bool:
    """Return True if `lbb`/`txt` is already represented by one or more `clean_texts`
    (including VLM-split multi-block lines such as `'安全应急丨从发现告警向辅助处置延伸'`)."""
    l_area = max(1.0, lbb[2] * lbb[3])
    lx0, ly0, lw_l, lh_l = lbb
    lx1, ly1 = lx0 + lw_l, ly0 + lh_l

    x_intervals: list[tuple[float, float]] = []
    inter_sum = 0.0
    row_texts: list[str] = []

    for tb in clean_texts:
        tb_txt = (tb.explicit_text or '').strip()
        if not tb_txt and tb.ocr_ids:
            tb_txt = ' '.join(ocr_by_id[o].text for o in tb.ocr_ids if o in ocr_by_id).strip()
        if not tb_txt and not tb.ocr_ids:
            continue

        if _iou(tb.bbox, lbb) >= 0.40 or _inter_area(tb.bbox, lbb) >= 0.60 * l_area:
            return True

        ov_y = min(ly1, tb.bbox[1] + tb.bbox[3]) - max(ly0, tb.bbox[1])
        min_h = max(1.0, min(lh_l, tb.bbox[3]))
        if ov_y >= 0.40 * min_h:
            ix0 = max(lx0, tb.bbox[0])
            ix1 = min(lx1, tb.bbox[0] + tb.bbox[2])
            if ix1 > ix0:
                x_intervals.append((ix0, ix1))
                inter_sum += (ix1 - ix0) * ov_y
            if tb_txt and tb.bbox[0] <= lx1 + 24.0 and (tb.bbox[0] + tb.bbox[2]) >= lx0 - 24.0:
                row_texts.append(tb_txt)

    if x_intervals:
        x_intervals.sort()
        merged_w = 0.0
        cur_s, cur_e = x_intervals[0]
        for s_x, e_x in x_intervals[1:]:
            if s_x <= cur_e + 1.0:
                cur_e = max(cur_e, e_x)
            else:
                merged_w += cur_e - cur_s
                cur_s, cur_e = s_x, e_x
        merged_w += cur_e - cur_s
        if merged_w >= 0.50 * max(1.0, lw_l) or inter_sum >= 0.50 * l_area:
            return True

    if row_texts:
        ln_chars = re.findall(r'[\u4e00-\u9fffA-Za-z0-9]', txt)
        if ln_chars:
            ln_cnt = Counter(ln_chars)
            tb_cnt = Counter(re.findall(r'[\u4e00-\u9fffA-Za-z0-9]', ''.join(row_texts)))
            covered = sum((ln_cnt & tb_cnt).values())
            if covered >= 0.65 * len(ln_chars):
                return True

    return False

def _rescue_visual_surfaces(_uniq, anchor_by_id, bp, fg_ink_mask, h, local_ocr_list, logo_ocr_ids, ocr_by_id, src_lab, src_rgb, w):
    rescued_va_ids: set[str] = set()
    rescued_shapes: list[NativeShapeSpec] = []
    photo_assets = [a for a in bp.visual_assets if a.asset_kind == 'photo']
    for va in bp.visual_assets:
        if va.asset_kind != 'embedded_ui':
            continue
        va_area = va.bbox[2] * va.bbox[3]
        in_lines = [
            ln for ln in local_ocr_list
            if not ln.suspect_icon_ocr
            and _inter_area(ln.clean_bbox, va.bbox) >= 0.50 * max(1.0, ln.clean_bbox[2] * ln.clean_bbox[3])
        ]
        # True smartphone/browser mockups and chart screenshots are dense/textured even with <=6 OCR lines.
        # Small compact overlay cards (`<= 6` lines, height `<= 38%` slide) require BOTH clean smooth surface
        # AND absence of horizontal isomorphic `embedded_ui` row siblings!
        anchor_cat = anchor_by_id[va.anchor_id].category_hint if (va.anchor_id and va.anchor_id in anchor_by_id) else None
        if anchor_cat == 'chart_or_table':
            continue
        has_ui_sibling = any(
            u.asset_kind == 'embedded_ui'
            and u.id != va.id
            and abs(u.bbox[1] - va.bbox[1]) <= 48.0
            and 0.65 <= (u.bbox[2] / max(1.0, va.bbox[2])) <= 1.55
            for u in bp.visual_assets
        )
        surface_ok = (
            _is_clean_overlay_card_surface(src_lab, va.bbox, fg_ink_mask)
            if src_lab is not None
            else (anchor_cat in ('container', 'pill_or_banner', 'circle_or_pad'))
        )
        can_rescue = (
            1 <= len(in_lines) <= 6
            and va_area <= 0.14 * float(w * h)
            and va.bbox[3] <= 0.38 * float(h)
            and not has_ui_sibling
            and surface_ok
        )
        if can_rescue:
            rescued_va_ids.add(va.id)
            host_ph = next(
                (ph.id for ph in photo_assets if _center_in(va.bbox, ph.bbox) and _inter_area(va.bbox, ph.bbox) >= 0.50 * va_area),
                None,
            )
            new_sid = _uniq('sh_rescued', f'sh_rescued_{va.id}')
            rescued_shapes.append(NativeShapeSpec(
                id=new_sid,
                role='subcard',
                geometry='roundRect',
                bbox=list(va.bbox),
                anchor_id=va.anchor_id,
                bbox_source=va.bbox_source,
                parent_id=va.parent_id or host_ph,
                host_id=host_ph,
                grid_group=va.grid_group,
                fill_mode='semi_transparent',
            ))

    if rescued_va_ids:
        bp.visual_assets = [a for a in bp.visual_assets if a.id not in rescued_va_ids]
        bp.shapes.extend(rescued_shapes)

    # 4. Drop VLM-fallback phantom `icon_pad` / `circle_badge` / thin-bar shapes with `boundary_de2000 < 4.5`
    _rescue_continuous_surfaces(src_lab, fg_ink_mask, h, w, bp, src_rgb)

    # Collapse redundant inner `subcard` wrappers filling >= 85% of an enclosing `banner` (`P09` inner hairline)
    banners = [s for s in bp.shapes if s.role == 'banner']
    collapse_map: dict[str, str] = {}
    if banners:
        for s in bp.shapes:
            if s.role != 'subcard':
                continue
            s_area_c = max(1.0, s.bbox[2] * s.bbox[3])
            for ban in banners:
                if (
                    s.bbox[2] >= 0.65 * ban.bbox[2]
                    and s.bbox[3] >= 0.55 * ban.bbox[3]
                    and _inter_area(s.bbox, ban.bbox) >= 0.85 * s_area_c
                ):
                    colors = np.array([[list(bytes.fromhex(s.fill_color)), list(bytes.fromhex(ban.fill_color))]], dtype=np.uint8)
                    labs = rgb_to_lab(colors)[0]
                    if float(delta_e_cie2000(labs[0], labs[1])) >= 4.5:
                        continue
                    if src_rgb is not None:
                        sx, sy, sw, sh = map(int, s.bbox)
                        bx, by, bw, bh = map(int, ban.bbox)
                        inside = src_rgb[max(0, sy):max(0, sy + sh), max(0, sx):max(0, sx + sw)]
                        border = src_rgb[max(0, by):max(0, by + bh), max(0, bx):max(0, bx + bw)]
                        if inside.size and border.size:
                            ring = np.ones(border.shape[:2], bool)
                            ring[max(0, sy-by):max(0, sy+sh-by), max(0, sx-bx):max(0, sx+sw-bx)] = False
                            if ring.any():
                                samples = np.array([[np.median(inside.reshape(-1, 3), axis=0), np.median(border[ring], axis=0)]], dtype=np.uint8)
                                sampled = rgb_to_lab(samples)[0]
                                if float(delta_e_cie2000(sampled[0], sampled[1])) >= 4.5:
                                    continue
                    collapse_map[s.id] = ban.id
                    break
        if collapse_map:
            bp.shapes = [s for s in bp.shapes if s.id not in collapse_map]
            for item_c in [*bp.shapes, *bp.visual_assets, *bp.text_blocks]:
                while getattr(item_c, 'parent_id', None) in collapse_map:
                    item_c.parent_id = collapse_map[item_c.parent_id]  # type: ignore[index]

    # 5. Purge interior shapes/icons/texts sitting inside `embedded_ui` or `logo` (protect top straddling headers)
    ui_logo_boxes = [
        a.bbox for a in bp.visual_assets
        if a.asset_kind in ('embedded_ui', 'logo')
    ]
    ui_only_boxes = [a.bbox for a in bp.visual_assets if a.asset_kind == 'embedded_ui']
    logo_only_boxes = [a.bbox for a in bp.visual_assets if a.asset_kind == 'logo']
    bp.shapes = [
        s for s in bp.shapes
        if not any(
            _center_in(s.bbox, pb)
            and _inter_area(s.bbox, pb) >= 0.70 * max(1.0, s.bbox[2] * s.bbox[3])
            and not (s.role in ('header_pill', 'section_tag') and s.bbox[1] <= pb[1] + 20.0)
            for pb in ui_logo_boxes
        )
    ]
    protected_ui_header_shapes = [
        s for s in bp.shapes
        if s.role in ('header_pill', 'section_tag')
        and any(_inter_area(s.bbox, ub) > 0.0 for ub in ui_only_boxes)
    ]

    def _in_protected_ui_header(box: list[float]) -> NativeShapeSpec | None:
        b_area = max(1.0, box[2] * box[3])
        for hs in protected_ui_header_shapes:
            if _center_in(box, hs.bbox) and _inter_area(box, hs.bbox) >= 0.45 * b_area:
                return hs
        return None

    def _blocked_by_ui_or_logo(box: list[float], *, min_frac: float = 0.60) -> bool:
        b_area = max(1.0, box[2] * box[3])
        if any(_center_in(box, lb) and _inter_area(box, lb) >= min_frac * b_area for lb in logo_only_boxes):
            return True
        if _in_protected_ui_header(box) is not None:
            return False
        return any(_center_in(box, ub) and _inter_area(box, ub) >= min_frac * b_area for ub in ui_only_boxes)

    bp.visual_assets = [
        a for a in bp.visual_assets
        if a.asset_kind in ('embedded_ui', 'logo')
        or not any(
            _center_in(a.bbox, pb) and _inter_area(a.bbox, pb) >= 0.70 * max(1.0, a.bbox[2] * a.bbox[3])
            for pb in ui_logo_boxes
        )
    ]

    # 6. Enforce `icon` vs `badge_symbol` mutual exclusion on `circle_badge` / small icon pads
    suppressed_tb_ids: set[str] = set()
    suppressed_va_ids: set[str] = set()
    claimed_ocr_ids: set[str] = set(logo_ocr_ids)

    badge_shapes = [
        s for s in bp.shapes
        if s.role == 'circle_badge'
        or (s.role == 'subcard' and max(s.bbox[2], s.bbox[3]) <= 110.0 and 0.65 <= (s.bbox[2] / max(1.0, s.bbox[3])) <= 1.55)
    ]
    for b_sh in badge_shapes:
        b_icons = [
            va for va in bp.visual_assets
            if va.asset_kind == 'icon' and (va.parent_id == b_sh.id or _center_in(va.bbox, b_sh.bbox))
        ]
        def _tb_eff_text(tb_cand: TextBlockSpec) -> str:
            t_s = (tb_cand.explicit_text or '').strip()
            if not t_s and tb_cand.ocr_ids:
                t_s = ' '.join(ocr_by_id[o].text for o in tb_cand.ocr_ids if o in ocr_by_id).strip()
            return t_s

        b_texts = [
            tb for tb in bp.text_blocks
            if (
                tb.role == 'badge_symbol'
                or (b_sh.role == 'circle_badge' and 0 < len(_tb_eff_text(tb)) <= 2)
            )
            and (tb.parent_id == b_sh.id or _center_in(tb.bbox, b_sh.bbox))
            and _inter_area(tb.bbox, b_sh.bbox) >= 0.40 * max(1.0, tb.bbox[2] * tb.bbox[3])
        ]
        if b_icons and b_texts:
            # Check if sibling badges in the same grid_group use plain sequence numbers/letters without icons
            sib_badges = [s for s in badge_shapes if b_sh.grid_group and s.grid_group == b_sh.grid_group and s.id != b_sh.id]
            sib_has_seq_text = any(
                any((tb.parent_id == sb.id or _center_in(tb.bbox, sb.bbox)) and tb.role == 'badge_symbol' for tb in bp.text_blocks)
                and not any(va.asset_kind == 'icon' and (va.parent_id == sb.id or _center_in(va.bbox, sb.bbox)) for va in bp.visual_assets)
                for sb in sib_badges
            )
            tb0 = b_texts[0]
            txt0 = (tb0.explicit_text or '').strip()
            if not txt0 and tb0.ocr_ids and tb0.ocr_ids[0] in ocr_by_id:
                txt0 = ocr_by_id[tb0.ocr_ids[0]].text.strip()
            is_seq_token = bool(re.fullmatch(r'(?:\d{1,2}|[A-Za-z])', txt0)) and sib_has_seq_text
            if is_seq_token:
                for va in b_icons:
                    suppressed_va_ids.add(va.id)
            else:
                for tb in b_texts:
                    suppressed_tb_ids.add(tb.id)
                    claimed_ocr_ids.update(tb.ocr_ids)

    if suppressed_va_ids:
        bp.visual_assets = [a for a in bp.visual_assets if a.id not in suppressed_va_ids]
    return _blocked_by_ui_or_logo, _in_protected_ui_header, claimed_ocr_ids, logo_only_boxes, suppressed_tb_ids, ui_logo_boxes, ui_only_boxes


def shrinks_continuous_pill_surface(src_lab, shape, original, candidate, ink):
    """Reject OCR-sized anchors that discard visible continuous pill end caps."""
    if src_lab is None or shape.role not in ('header_pill', 'section_tag', 'banner', 'subcard'):
        return False
    area = candidate[2] * candidate[3]
    if area >= .85 * original[2] * original[3] or _inter_area(candidate, original) < .88 * area:
        return False
    boundary = measure_boundary_de2000(src_lab, original, ink)
    anchor_edge = measure_boundary_de2000(src_lab, candidate, ink)
    if boundary >= 8 and boundary >= anchor_edge + 5:
        return True
    if boundary < 3:
        return False
    height, width = src_lab.shape[:2]
    def samples(box):
        x, y, w, h = map(round, box)
        sl = np.s_[max(0, y+3):max(0, min(height, y+h-3)), max(0, x+3):max(0, min(width, x+w-3))]
        return src_lab[sl].reshape(-1, 3) if ink is None else src_lab[sl][~ink[sl]]
    center = samples(candidate)
    if len(center) < 12:
        return False
    x, y, w, h = original
    wings = [[x, y, candidate[0]-x, h], [candidate[0]+candidate[2], y, x+w-candidate[0]-candidate[2], h]]
    exterior = []
    for bx, by, bw, bh in ([x-12,y,8,h], [x+w+4,y,8,h], [x,y-10,w,6], [x,y+h+4,w,6]):
        bx, by, bw, bh = map(round, (bx, by, bw, bh))
        sl = np.s_[max(0,by):max(0,min(height,by+bh)), max(0,bx):max(0,min(width,bx+bw))]
        exterior.append(src_lab[sl].reshape(-1,3) if ink is None else src_lab[sl][~ink[sl]])
    ext_samples = np.concatenate(exterior)
    center_med = np.median(center, axis=0)
    ext_med = np.median(ext_samples, axis=0) if len(ext_samples) >= 12 else None
    de_ce = float(delta_e_cie2000(center_med, ext_med)) if ext_med is not None else 0
    for wing in wings:
        values = samples(wing)
        if wing[2] < 14 or len(values) < 12:
            continue
        wing_med = np.median(values, axis=0)
        de_wc = float(delta_e_cie2000(wing_med, center_med))
        if ext_med is None:
            if de_wc <= 3.5:
                return True
        else:
            de_we = float(delta_e_cie2000(wing_med, ext_med))
            if de_wc <= 5 and de_we >= max(2.2, .55 * de_ce) and de_wc < de_we:
                return True
    return False


def _rescue_continuous_surfaces(src_lab, fg_ink_mask, h, w, bp, src_rgb):
    if src_lab is not None:
        excl_for_pads = fg_ink_mask.copy() if fg_ink_mask is not None else np.zeros((h, w), dtype=bool)
        for va in bp.visual_assets:
            if va.asset_kind == 'icon':
                ix0 = max(0, int(round(va.bbox[0])))
                iy0 = max(0, int(round(va.bbox[1])))
                ix1 = min(w, int(round(va.bbox[0] + va.bbox[2])))
                iy1 = min(h, int(round(va.bbox[1] + va.bbox[3])))
                if ix1 > ix0 and iy1 > iy0:
                    # Mask actual icon stroke pixels inside the icon bbox (never blinding true pad background around it)
                    ic_sub = src_lab[iy0:iy1, ix0:ix1]
                    bdr_ic = np.concatenate([ic_sub[0, :], ic_sub[-1, :], ic_sub[:, 0], ic_sub[:, -1]], axis=0)
                    bg_ic = np.median(bdr_ic, axis=0)
                    excl_for_pads[iy0:iy1, ix0:ix1] |= delta_e_cie2000(ic_sub, bg_ic) >= 10.0

        dropped_parent_map: dict[str, str | None] = {}
        kept_shapes: list[NativeShapeSpec] = []
        for s in bp.shapes:
            sw, sh_s = s.bbox[2], s.bbox[3]
            if (
                s.role in ('card', 'subcard', 'header_pill')
                and s.fill_mode == 'none'
                and not s.stroke_color
                and bp.background.mode == 'scenery_cleanplate'
                and measure_boundary_de2000(src_lab, s.bbox, excl_for_pads) < 5.5
            ):

                if not _ridge_outline(src_rgb, excl_for_pads, s):
                    dropped_parent_map[s.id] = s.parent_id
                    continue
            is_small_pad = (
                s.role == 'circle_badge'
                or (s.role == 'subcard' and max(sw, sh_s) <= 115.0 and 0.62 <= (sw / max(1.0, sh_s)) <= 1.60)
                or (s.role in ('section_tag', 'accent_bar') and min(sw, sh_s) <= 18.0)
            )
            if (
                (
                    (s.bbox_source == 'vlm_fallback' and not s.anchor_id)
                    or (s.fill_mode == 'none' and bp.background.mode == 'scenery_cleanplate')
                )
                and not s.stroke_color
                and s.role in ('subcard', 'header_pill')
            ):
                area = sw * sh_s
                containers = [
                    outer
                    for outer in bp.shapes
                    if outer.id != s.id
                    and outer.role in ('card', 'banner', 'subcard', 'outer_group_frame')
                    and outer.bbox[2] * outer.bbox[3] > area
                    and _inter_area(s.bbox, outer.bbox) >= 0.80 * area
                ]
                wraps_text = any(tb.parent_id == s.id or _center_in(tb.bbox, s.bbox) for tb in bp.text_blocks)
                if wraps_text and s.fill_mode == 'none' and bp.background.mode == 'scenery_cleanplate':

                    if not _ridge_outline(src_rgb, excl_for_pads, s):
                        dropped_parent_map[s.id] = s.parent_id
                        continue
                siblings = s.fill_mode != 'none' and measure_boundary_de2000(src_lab, s.bbox, excl_for_pads) >= 1.8 and any(
                    peer.id != s.id and peer.role == s.role and peer.id not in dropped_parent_map
                    and (peer.anchor_id is not None or measure_boundary_de2000(src_lab, peer.bbox, excl_for_pads) >= 1.8)
                    and (abs(peer.bbox[0]-s.bbox[0]) <= 18 or abs(peer.bbox[1]-s.bbox[1]) <= 18)
                    and .68 <= peer.bbox[2]/max(1, sw) <= 1.48 and .68 <= peer.bbox[3]/max(1, sh_s) <= 1.48
                    for peer in bp.shapes)
                if wraps_text and not siblings and (containers or bp.background.mode == 'scenery_cleanplate'):
                    x, y, bw, bh = (round(v) for v in s.bbox)

                    def samples(box):
                        bx, by, ww, hh = (round(v) for v in box)
                        roi = np.s_[max(0, by) : max(0, min(h, by + hh)), max(0, bx) : max(0, min(w, bx + ww))]
                        return src_lab[roi][~excl_for_pads[roi]]

                    interior = samples(s.bbox)
                    strips = [
                        [x - 12, y, 8, bh],
                        [x + bw + 4, y, 8, bh],
                        [x, y - 12, bw, 8],
                        [x, y + bh + 4, bw, 8],
                    ]
                    exterior = np.concatenate([samples(r) for r in strips])
                    if min(len(interior), len(exterior)) >= 12:
                        step = measure_boundary_de2000(src_lab, s.bbox, excl_for_pads)
                        inside = np.median(interior, axis=0)
                        parent = min(containers, key=lambda q: q.bbox[2] * q.bbox[3], default=None)
                        redundant = False
                        if s.role == 'subcard' and parent and parent.role == 'card' and step < 2.2:
                            card_pixels = samples(parent.bbox)
                            redundant = (
                                len(card_pixels) >= 12
                                and delta_e_cie2000(inside, np.median(card_pixels, axis=0)) <= 2.4
                            )
                        tinted = np.linalg.norm(inside[1:]) >= 4.5 and delta_e_cie2000(inside, np.median(exterior, axis=0)) >= 2.5
                        if not tinted and (redundant or (step < 2.2 and delta_e_cie2000(inside, np.median(exterior, axis=0)) <= 2.4)):
                            dropped_parent_map[s.id] = s.parent_id or (parent.id if parent else None)
                            continue
            if s.bbox_source == 'vlm_fallback' and not s.anchor_id and is_small_pad:
                bde = measure_boundary_de2000(src_lab, s.bbox, excl_for_pads, is_ellipse=(s.geometry == 'ellipse'))
                if bde < 4.5 and not (s.geometry == 'ellipse' and has_visible_ellipse_surface(src_lab, s.bbox, excl_for_pads)):
                    dropped_parent_map[s.id] = s.parent_id
                    continue
            kept_shapes.append(s)

        if dropped_parent_map:
            bp.shapes = kept_shapes
            for s in bp.shapes:
                while s.parent_id in dropped_parent_map:
                    s.parent_id = dropped_parent_map[s.parent_id]
            for va in bp.visual_assets:
                while va.parent_id in dropped_parent_map:
                    va.parent_id = dropped_parent_map[va.parent_id]
            for tb in bp.text_blocks:
                while tb.parent_id in dropped_parent_map:
                    tb.parent_id = dropped_parent_map[tb.parent_id]

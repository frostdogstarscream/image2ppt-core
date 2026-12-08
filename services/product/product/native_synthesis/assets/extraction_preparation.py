"""Prepare source geometry, clean OCR and scoped ownership decisions."""
from __future__ import annotations
from ..perception.ocr_hygiene import clean_ocr_lines
from ..contracts import AssetPatch, CleanedOCRLine
from PIL import Image
from ..contracts import VisualAssetSpec
from collections.abc import Sequence
from ..core.geometry import inter_area as _inter_area_box
from ..core.geometry import union_box as _union_box
import numpy as np
from .post_alignment import _build_decoupled_text_excl
from .photo_clean import _discover_photo_white_icons_readonly
from .photo_clean import _homologous_row_slots
from .alpha_unmix import _is_multi_cjk_word
from .photo_clean import _trim_photo_border_bands
from .photo_clean import _unify_photo_grid_bboxes


def _prepare_asset_sources(
    measured, source_bboxes, shape_recon_suspect, host_of, blueprint, parent_of, shape_styles,
    anchor_pack, asset_patches, out_root, save_dir, h_img, w_img,
):
    if isinstance(measured, dict):
        for k, v in (measured.get('source_bboxes') or {}).items():
            if isinstance(v, (list, tuple)) and len(v) == 4:
                source_bboxes[str(k)] = [float(x) for x in v]
        raw_susp = measured.get('shape_recon_suspect')
        if isinstance(raw_susp, dict):
            shape_recon_suspect = {str(k) for k, v in raw_susp.items() if v}
        elif isinstance(raw_susp, (set, list, tuple)):
            shape_recon_suspect = {str(x) for x in raw_susp}
        if isinstance(measured.get('host_of'), dict):
            host_of = {str(k): str(v) for k, v in measured['host_of'].items() if v is not None}
    # Deep-copy working structures to guarantee 100% caller immutability
    work_bp = blueprint.model_copy(deep=True)
    work_parent_of = dict(parent_of or {})
    work_styles = {str(k): dict(v) for k, v in (shape_styles or {}).items()}
    anchor_by_id = {a.id: a for a in (anchor_pack.anchors if anchor_pack is not None else [])}
    # Normalize AssetPatch entries
    patch_by_id: dict[str, AssetPatch] = {}
    for raw_p in (asset_patches or ()):
        ap = raw_p if isinstance(raw_p, AssetPatch) else AssetPatch.model_validate(raw_p)
        patch_by_id[ap.id] = ap
        if ap.id.startswith('svec-'):
            patch_by_id.setdefault(ap.id[5:], ap)
        if ap.anchor_id:
            patch_by_id.setdefault(f'anchor:{ap.anchor_id}', ap)
    # Load clean background plate if already rendered in out_root (or pass1/)
    bg_clean_rgb: np.ndarray | None = None
    for cand_bg in (out_root / 'bg-clean.png', out_root / 'pass1' / 'bg-clean.png', save_dir.parent / 'bg-clean.png'):
        if cand_bg.is_file():
            try:
                with Image.open(cand_bg) as im_bg:
                    arr_bg = np.asarray(im_bg.convert('RGB'))
                if arr_bg.shape == (h_img, w_img, 3):
                    bg_clean_rgb = arr_bg
                    break
            except Exception:
                pass
    return shape_recon_suspect, host_of, work_bp, work_parent_of, work_styles, anchor_by_id, patch_by_id, bg_clean_rgb


def _prepare_text_exclusions(
    anchor_pack, ocr_lines, merged_masks, source_rgb, work_bp, w_img, h_img, work_parent_of,
    source_lab,
):
    if anchor_pack is not None and anchor_pack.ocr_lines:
        cleaned_ocr: list[CleanedOCRLine] = list(anchor_pack.ocr_lines)
        if not any(k.startswith('ink:') for k in merged_masks) and ocr_lines:
            _, _, local_inks = clean_ocr_lines(source_rgb, ocr_lines)
            merged_masks.update(local_inks)
    elif ocr_lines:
        cleaned_ocr, _, local_inks = clean_ocr_lines(source_rgb, ocr_lines)
        merged_masks.update(local_inks)
    else:
        cleaned_ocr = []
    native_ocr_ids = {oid for t in work_bp.text_blocks if not t.intrinsic for oid in t.ocr_ids}
    icon_seeds = {v.id: list(v.bbox) for v in work_bp.visual_assets if v.asset_kind == 'icon'}
    # OCR printed inside an extracted icon belongs to its pixels unless claimed by editable text.
    icon_print = {
        ln.id for ln in cleaned_ocr if ln.id not in native_ocr_ids
        and any(_inter_area_box(ln.clean_bbox, box) >= 0.8 * ln.clean_bbox[2] * ln.clean_bbox[3]
                for box in icon_seeds.values())
    }
    regular_text_boxes = [
        ln.clean_bbox
        for ln in cleaned_ocr
        if ln.id not in icon_print and not ln.suspect_icon_ocr and not ln.intrinsic_hint and len(ln.text.strip()) > 1
    ]
    regular_text_boxes += [
        t.bbox
        for t in work_bp.text_blocks
        if not t.intrinsic
        and t.role != 'badge_symbol'
        and not t.ocr_ids
        and len((t.explicit_text or '').strip()) > 1
    ]
    # Trim pale inter-photo border bands on `work_bp` ONLY, unify photo grids, and clamp inside parent cards
    card_shapes = [s for s in work_bp.shapes if s.role == 'card']
    photo_slots = _homologous_row_slots(work_bp, 'photo', 0.12)
    icon_slots = _homologous_row_slots(work_bp, 'icon', 0.20)
    original_photos = [v.model_copy(deep=True) for v in work_bp.visual_assets if v.asset_kind == 'photo']
    for va in work_bp.visual_assets:
        if va.asset_kind == 'photo' and va.photo_clip not in ('parallelogram_right', 'parallelogram_left'):
            px0 = max(0, int(round(va.bbox[0])))
            py0 = max(0, int(round(va.bbox[1])))
            px1 = min(w_img, int(round(va.bbox[0] + va.bbox[2])))
            py1 = min(h_img, int(round(va.bbox[1] + va.bbox[3])))
            if px1 > px0 + 40 and py1 > py0 + 40:
                _, dx0, dy0, nw, nh = _trim_photo_border_bands(source_rgb[py0:py1, px0:px1])
                peers = [
                    v
                    for v in original_photos
                    if v.id != va.id
                    and abs(v.bbox[1] - py0) <= 0.12 * va.bbox[3]
                    and abs(v.bbox[2] - va.bbox[2]) <= 0.12 * va.bbox[2]
                    and abs(v.bbox[3] - va.bbox[3]) <= 0.12 * va.bbox[3]
                ]
                slot = photo_slots.get(va.id)
                if slot and (dx0 > 16 or slot[3] - nh > 16) and abs(slot[2] - va.bbox[2]) <= 0.12 * slot[2]:
                    va.bbox = list(slot)
                    continue
                if len(peers) >= 2 and (dx0 > 16 or va.bbox[3] - nh > 16):
                    continue
                va.bbox = [float(px0 + dx0), float(py0 + dy0), float(nw), float(nh)]
    _unify_photo_grid_bboxes(work_bp)
    for va in work_bp.visual_assets:
        if va.asset_kind == 'photo':
            v_area = max(1.0, va.bbox[2] * va.bbox[3])
            for cs in card_shapes:
                c_area = cs.bbox[2] * cs.bbox[3]
                if c_area > v_area * 1.08 and _inter_area_box(va.bbox, cs.bbox) >= 0.78 * v_area:
                    cx0 = max(va.bbox[0], cs.bbox[0])
                    cy0 = max(va.bbox[1], cs.bbox[1])
                    cx1 = min(va.bbox[0] + va.bbox[2], cs.bbox[0] + cs.bbox[2])
                    cy1 = min(va.bbox[1] + va.bbox[3], cs.bbox[1] + cs.bbox[3])
                    if cx1 - cx0 >= 40.0 and cy1 - cy0 >= 40.0:
                        va.bbox = [round(cx0, 1), round(cy0, 1), round(cx1 - cx0, 1), round(cy1 - cy0, 1)]
                    break
    _discover_photo_white_icons_readonly(source_rgb, work_bp, work_parent_of)
    shape_by_id = {s.id: s for s in work_bp.shapes}
    photo_boxes = [a.bbox for a in work_bp.visual_assets if a.asset_kind == 'photo']
    # Photo analysis can discover additional icon seeds after OCR ownership is resolved.
    icon_seeds.update({a.id: list(a.bbox) for a in work_bp.visual_assets if a.asset_kind == 'icon'})
    icon_boxes = list(icon_seeds.values())
    text_excl = _build_decoupled_text_excl(source_rgb, source_lab, work_bp,
                                          [ln for ln in cleaned_ocr if ln.id not in icon_print], merged_masks, icon_boxes)
    return cleaned_ocr, icon_seeds, icon_print, regular_text_boxes, icon_slots, photo_boxes, text_excl


def _build_asset_ownership_rules(
    use_matting, matting_mod, patch_by_id, source_bboxes, anchor_by_id, suppressed_text_ids,
    work_bp, cleaned_ocr, work_parent_of,
):
    if use_matting:
        try:
            from ... import matting as _m
            if _m.available():
                matting_mod = _m
        except Exception:
            matting_mod = None
    def _resolve_asset_patch(va: VisualAssetSpec) -> AssetPatch | None:
        if va.id in patch_by_id:
            return patch_by_id[va.id]
        if va.anchor_id and f'anchor:{va.anchor_id}' in patch_by_id:
            return patch_by_id[f'anchor:{va.anchor_id}']
        return None
    def _resolve_seed_bbox(obj_id: str, layout_box: Sequence[float], anchor_id: str | None = None, merge_ids: Sequence[str] = ()) -> list[float]:
        sb = [float(v) for v in layout_box[:4]]
        if obj_id in source_bboxes:
            sb = _union_box(sb, source_bboxes[obj_id])
        if anchor_id and anchor_id in anchor_by_id:
            sb = _union_box(sb, anchor_by_id[anchor_id].source_bbox)
        for mid in (merge_ids or ()):
            if mid in anchor_by_id:
                sb = _union_box(sb, anchor_by_id[mid].source_bbox)
        return sb
    icon_text_owners = {}
    initial_suppressed_text_ids = set(suppressed_text_ids)
    def _suppress_icon_duplicate_texts(icon_box: Sequence[float], asset_id: str) -> None:
        for tb in work_bp.text_blocks:
            t_txt = str(tb.explicit_text or '').strip()
            if not t_txt and tb.ocr_ids:
                t_txt = ''.join(ln.text for ln in cleaned_ocr if ln.id in tb.ocr_ids).strip()
            has_suspect_ocr = any(ln.id in (tb.ocr_ids or ()) and ln.suspect_icon_ocr for ln in cleaned_ocr)
            is_badge_or_glyph = tb.role == 'badge_symbol' or has_suspect_ocr or (len(t_txt) == 1 and not ('\u4e00' <= t_txt <= '\u9fff'))
            if (
                is_badge_or_glyph
                and len(t_txt) <= 2
                and not _is_multi_cjk_word(t_txt)
                and _inter_area_box(tb.bbox, icon_box) >= 0.45 * max(1.0, tb.bbox[2] * tb.bbox[3])
            ):
                icon_text_owners.setdefault(tb.id, set()).add(asset_id)
                if tb.id not in suppressed_text_ids:
                    suppressed_text_ids.append(tb.id)
    def _has_regular_child_text(sh_id: str, sh_box: Sequence[float], *, has_icon_asset: bool = False) -> bool:
        for tb in work_bp.text_blocks:
            if tb.id in suppressed_text_ids or getattr(tb, 'intrinsic', False):
                continue
            is_child = (work_parent_of.get(tb.id) == sh_id) or (
                _inter_area_box(tb.bbox, sh_box) >= 0.65 * max(1.0, tb.bbox[2] * tb.bbox[3])
            )
            if not is_child:
                continue
            t_txt = str(tb.explicit_text or '').strip()
            if not t_txt and tb.ocr_ids:
                t_txt = ''.join(ln.text for ln in cleaned_ocr if ln.id in tb.ocr_ids).strip()
            if has_icon_asset and tb.role == 'badge_symbol' and len(t_txt) <= 2 and not _is_multi_cjk_word(t_txt):
                continue
            return True
        return False
    return matting_mod, _resolve_asset_patch, _resolve_seed_bbox, icon_text_owners, initial_suppressed_text_ids, _suppress_icon_duplicate_texts, _has_regular_child_text

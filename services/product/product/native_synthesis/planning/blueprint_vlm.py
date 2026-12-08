"""planning / blueprint_vlm implementation."""
from __future__ import annotations
from ...vlm_provider import vision_actor
from ..perception.cv_discovery import build_cv_anchor_pack
from ...materialize import digest, write
from ...artifact_store import key
from ...vlm_reservation import cached_vlm_request
from ...vlm_provider import format_vlm_error
from ..contracts import BackgroundSpec, CVAnchorPack, NativeShapeSpec, NativeSlideBlueprint, TextBlockSpec, VisualAssetSpec, _unwrap_blueprint_dict
from ..core.geometry import clip_box_preserve_size as _clip_box
from ..core.geometry import inter_area as _inter_area
from ..planning.blueprint_sanitize import sanitize_blueprint
from ..planning.guide_render import _compact_anchor_pack_context
from ..planning.guide_render import _compact_ocr_context
from ..planning.guide_render import render_guide_image
from PIL import Image
from pathlib import Path
import inspect
import json
import numpy as np

from .guide_render import BLUEPRINT_SYSTEM_PROMPT

def _unwrap_blueprint_payload(payload):
    """Unwrap VLM list or arbitrary nested dict wrappers and key aliases before validation."""
    return _unwrap_blueprint_dict(payload)

def _is_empty_blueprint(bp: NativeSlideBlueprint) -> bool:
    return not bp.shapes and not bp.visual_assets and not bp.text_blocks

def _build_deterministic_fallback_blueprint(anchor_pack: CVAnchorPack, w: int, h: int) -> NativeSlideBlueprint:
    """Build a deterministic `NativeSlideBlueprint` directly from Stage 0 `CVAnchorPack`
    if VLM returns an empty blueprint after retry."""
    scenery_bbs = [_clip_box(a.source_bbox, w, h) for a in anchor_pack.anchors if a.category_hint == 'scenery']
    bg = BackgroundSpec(
        mode='scenery_cleanplate' if scenery_bbs else 'solid',
        primary_color=anchor_pack.theme.canvas_primary_hex,
        scenery_keep_bboxes=scenery_bbs,
    )
    valid_geoms = {
        'rect', 'roundRect', 'ellipse', 'parallelogram', 'homePlate', 'chevron',
        'upArrow', 'downArrow', 'rightArrow', 'leftArrow', 'line', 'snip1Rect',
        'round2SameRect', 'round2DiagRect',
    }
    shape_aid_to_id: dict[str, str] = {}
    photo_aid_to_id: dict[str, str] = {}
    for a in anchor_pack.anchors:
        if a.category_hint == 'scenery':
            continue
        if a.id.startswith('c'):
            shape_aid_to_id[a.id] = f'sh_{a.id}'
        elif a.category_hint == 'photo':
            photo_aid_to_id[a.id] = f'va_{a.id}'

    shapes: list[NativeShapeSpec] = []
    visual_assets: list[VisualAssetSpec] = []
    for a in anchor_pack.anchors:
        if a.category_hint == 'scenery':
            continue
        bb = _clip_box(a.source_bbox, w, h)
        p_sh = shape_aid_to_id.get(a.parent_anchor_id or '')
        p_ph = photo_aid_to_id.get(a.parent_anchor_id or '')
        if a.id.startswith('c'):
            cat = a.category_hint
            if cat != 'divider_line' and min(bb[2], bb[3]) < 14.0:
                continue
            if (cat in ('container', 'pill_or_banner', 'accent_bar') and bb[3] <= 22.0
                    and a.boundary_de2000 < 12.0 and (a.ocr_line_count >= 1 or any(
                        not ln.suspect_icon_ocr and _inter_area(bb, ln.clean_bbox) >= 0.40 * bb[2] * bb[3]
                        for ln in anchor_pack.ocr_lines))):
                continue
            geom = a.geometry_hint if a.geometry_hint in valid_geoms else 'roundRect'
            if cat == 'divider_line':
                role, geom, fmode = 'divider_line', 'line', 'none'
            elif cat == 'accent_bar':
                role, fmode = 'section_tag', 'linear_gradient'
            elif cat == 'circle_or_pad':
                role = 'circle_badge' if geom == 'ellipse' else 'subcard'
                fmode = 'solid'
            elif cat == 'pill_or_banner':
                role = 'banner' if bb[2] >= 0.45 * w else 'header_pill'
                fmode = 'linear_gradient'
            elif cat == 'connector_arrow':
                role, geom, fmode = 'connector_arrow', 'rightArrow', 'solid'
            else:
                role = 'subcard' if p_sh else 'card'
                fmode = 'semi_transparent' if a.surface_polarity == 'translucent' else 'solid'
            shapes.append(NativeShapeSpec(
                id=shape_aid_to_id[a.id],
                role=role,  # type: ignore[arg-type]
                geometry=geom,  # type: ignore[arg-type]
                bbox=bb,
                anchor_id=a.id,
                bbox_source='cv_anchor',
                parent_id=p_sh or p_ph,
                host_id=p_ph,
                grid_group=a.cv_grid_group,
                fill_mode=fmode,  # type: ignore[arg-type]
                corner_radius_px=a.corner_radius_px,
                adj_px=a.slant_adj_px,
                stroke_width_pt=1.5 if role == 'divider_line' else 0.0,
            ))
        else:
            kind = a.category_hint if a.category_hint in ('embedded_ui', 'photo', 'logo', 'icon') else 'icon'
            visual_assets.append(VisualAssetSpec(
                id=f'va_{a.id}',
                asset_kind=kind,  # type: ignore[arg-type]
                bbox=bb,
                anchor_id=a.id,
                bbox_source='cv_anchor',
                parent_id=p_sh or p_ph,
                grid_group=a.cv_grid_group,
            ))

    kept = {shape.id for shape in shapes}
    shape_aid_to_id = {aid: sid for aid, sid in shape_aid_to_id.items() if sid in kept}
    for item in [*shapes, *visual_assets]:
        if item.parent_id and item.parent_id.startswith('sh_') and item.parent_id not in kept:
            item.parent_id = None
    text_blocks: list[TextBlockSpec] = []
    for idx_t, ln in enumerate(anchor_pack.ocr_lines, 1):
        if ln.suspect_icon_ocr or ln.intrinsic_hint or not ln.text.strip():
            continue
        p_id = shape_aid_to_id.get(ln.host_anchor_id or '') or photo_aid_to_id.get(ln.host_anchor_id or '')
        lbb = _clip_box(ln.clean_bbox, w, h)
        role_t = 'main_title' if (lbb[3] >= 38.0 and lbb[1] < 0.22 * h) else ('footer' if lbb[1] >= 0.86 * h else 'body')
        text_blocks.append(TextBlockSpec(
            id=f'tb_fb_{idx_t:03d}',
            ocr_ids=[ln.id],
            bbox=lbb,
            parent_id=p_id,
            role=role_t,  # type: ignore[arg-type]
            bold=lbb[3] >= 34.0,
        ))

    return NativeSlideBlueprint(
        background=bg,
        shapes=shapes[:160],
        visual_assets=visual_assets[:120],
        text_blocks=text_blocks[:180],
    )

def _ask_blueprint(actor, prompt, context, images):
    prompt += "\nNever merge horizontally separated columns, table cells, KPI columns or multi-icon captions into one space-separated text_block. Emit one block per column or cell; wrap only within that column."
    if 'max_tokens' in inspect.signature(actor.ask).parameters:
        return actor.ask(prompt, context, images, NativeSlideBlueprint, max_tokens=32768)
    return actor.ask(prompt, context, images, NativeSlideBlueprint)


def extract_blueprint(
    source_path: str | Path,
    ocr_data: dict,
    layout_data: dict | None,
    cache_dir: str | Path,
    *,
    deck_style: dict | None = None,
    anchor_pack: CVAnchorPack | None = None,
    masks: dict[str, np.ndarray] | None = None,
    layer_dir: str | Path | None = None,
    deck_master: dict | None = None,
    job=None,
) -> tuple[NativeSlideBlueprint, dict]:
    """Call multimodal vision model once (cached by content key) with Stage 0 `CVAnchorPack`
    grounding and return deterministically sanitized `NativeSlideBlueprint`."""
    src_p = Path(source_path)
    cache_root = Path(cache_dir)
    cache_root.mkdir(parents=True, exist_ok=True)

    with Image.open(src_p) as im:
        src_rgb = np.asarray(im.convert('RGB'))
    h, w = src_rgb.shape[:2]
    src_sha = digest(src_p)

    raw_ocr_lines = _compact_ocr_context((ocr_data or {}).get('lines', []))
    layout_boxes = ((layout_data or {}).get('regions') or (layout_data or {}).get('boxes') or []) if isinstance(layout_data, dict) else []

    anchor_masks: dict[str, np.ndarray] | None = masks
    if anchor_pack is None:
        anchor_pack, anchor_masks = build_cv_anchor_pack(
            src_rgb,
            ocr_data,
            cache_dir=cache_root,
            source_sha256=src_sha,
            layer_dir=layer_dir,
            layout_data=layout_data,
            deck_master=deck_master or deck_style,
        )

    slide_has_content = bool(raw_ocr_lines) or any(a.category_hint != 'scenery' for a in anchor_pack.anchors)
    pack_ctx = _compact_anchor_pack_context(anchor_pack)
    actor_factory = vision_actor
    if 'role' in inspect.signature(actor_factory).parameters:
        actor = actor_factory(job, role='blueprint')
    else:
        actor = actor_factory(job)
    request_inputs = {
        'model': actor.model,
        'source_sha256': src_sha,
        'anchor_pack_sha256': key(pack_ctx),
        'deck_style': deck_style or {},
    }
    cache_key = key({'version': 'native-blueprint/v7', **request_inputs})
    reservation_key = key({'stage': 'blueprint', **request_inputs})
    receipt_file = cache_root / f'blueprint-{cache_key[:16]}.json'
    with cached_vlm_request(receipt_file, reservation_key) as dispatch:
        if receipt_file.is_file():
            saved = json.loads(receipt_file.read_text('utf-8'))
            if saved.get('status') == 'READY' and saved.get('blueprint'):
                raw_bp = NativeSlideBlueprint.model_validate(_unwrap_blueprint_payload(saved['blueprint']))
                if not (slide_has_content and _is_empty_blueprint(raw_bp)):
                    return sanitize_blueprint(raw_bp, raw_ocr_lines, (w, h), src_rgb=src_rgb, anchor_pack=anchor_pack, masks=anchor_masks), saved

        guide_path = cache_root / f'guide-{cache_key[:16]}.png'
        render_guide_image(src_rgb, raw_ocr_lines, layout_boxes, guide_path, anchor_pack=anchor_pack)
        context = {
            'image_size': [w, h],
            'source_sha256': src_sha,
            'image_order': ['1_source_slide', '2_coordinate_anchor_ocr_guide'],
            **pack_ctx,
            'deck_style_hint': deck_style or {},
        }
        retry_prompt = (
            BLUEPRINT_SYSTEM_PROMPT
            + '\nCRITICAL: Output top-level JSON keys `background`, `shapes`, `visual_assets`, `text_blocks` '
            'directly (non-empty); omit ALL null/default/empty fields, group multi-line cells/paragraphs into single text_blocks, and keep JSON concise so it completes well within token limits.'
        )
        last_error: str | None = None
        try:
            for prompt in (BLUEPRINT_SYSTEM_PROMPT, retry_prompt):
                try:
                    raw_reply = dispatch(_ask_blueprint, actor, prompt, context, [str(src_p), str(guide_path)])
                    raw_bp = NativeSlideBlueprint.model_validate(_unwrap_blueprint_payload(raw_reply))
                except Exception as exc:
                    if getattr(exc, 'outcome_unknown', False) or not slide_has_content:
                        raise
                    last_error = format_vlm_error(exc)
                    raw_bp = NativeSlideBlueprint()
                if not slide_has_content or not _is_empty_blueprint(raw_bp):
                    break

            if slide_has_content and _is_empty_blueprint(raw_bp):
                fb_bp = _build_deterministic_fallback_blueprint(anchor_pack, w, h)
                record = {
                    'status': 'FALLBACK_DETERMINISTIC',
                    'model': actor.reported_model or actor.model,
                    'usage': actor.last_usage,
                    'source_sha256': src_sha,
                    'blueprint': fb_bp.model_dump(),
                }
                if last_error:
                    record['error'] = last_error
                write(receipt_file, record)
                return sanitize_blueprint(fb_bp, raw_ocr_lines, (w, h), src_rgb=src_rgb, anchor_pack=anchor_pack, masks=anchor_masks), record

            record = {
                'status': 'READY',
                'model': actor.reported_model or actor.model,
                'usage': actor.last_usage,
                'source_sha256': src_sha,
                'blueprint': raw_bp.model_dump(),
            }
            write(receipt_file, record)
            return sanitize_blueprint(raw_bp, raw_ocr_lines, (w, h), src_rgb=src_rgb, anchor_pack=anchor_pack, masks=anchor_masks), record
        except Exception as exc:
            err_msg = format_vlm_error(exc)
            status = 'UNKNOWN_IN_FLIGHT' if getattr(exc, 'outcome_unknown', False) else 'FAILED'
            write(receipt_file, {'status': status, 'error': err_msg, 'source_sha256': src_sha,
                                 'request_hash': reservation_key})
            raise

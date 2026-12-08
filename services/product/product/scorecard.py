"""Independent page scorecard for delivered PPTX files.

The scorecard inspects the delivered OOXML package directly (no SlideIR or
SceneGraph trust), optionally compares an actual Office render with the source
image, and optionally measures native text against an independent OCR
inventory. It produces measurements only; it never grants erase authority or
changes any product decision.

Ownership classes per visible pixel (top-most object in z order wins, transparent
picture pixels fall through):
  text        native text frame (frame area, not ink)
  shape       native non-text shape
  table/chart native graphic frame
  asset       picture with meaningful transparency (movable graphic)
  opaque_picture opaque picture smaller than the page (region crop or opaque container layer)
  duplicate_picture opaque picture whose pixels still exist unchanged in the plate beneath
              (e.g. MOVE_UNSAFE region crop); visually faithful but not counted as editable
  plate       page-sized picture (source-plate / raster backing)
  background  slide background only
"""
from __future__ import annotations

from difflib import SequenceMatcher
import hashlib
import io
import json
import math
from pathlib import Path
import posixpath
import re
import xml.etree.ElementTree as ET
import zipfile

import cv2
import numpy as np
from PIL import Image
from .scorecard_ooxml import (
    _q, _resolve, _slide_parts, _slide_size, _part_rels, _xfrm, _text_of, _table_fields,
    _bar_chart_labels, _walk, _picture_pixels, _shape_is_opaque_occluder,
    read_office_text_layout, text_layout_conflicts, _duplicate_backing, inspect_pptx, SCHEMA,
    NS, CLASSES, EDITABLE, NATIVE_EDITABLE, MOVABLE_RASTER, PLATE_AREA_FRACTION,
    TRANSPARENT_FRACTION,
)
from .scorecard_fidelity import (
    _native_fields, content_mask, ssim, _lab, ciede2000, fidelity, _norm, _overlap,
    _is_logo_ocr_line, text_metrics, NUMERIC_FIELD,
)

def score_page(source_path: str | Path, pptx_path: str | Path, *, render_path: str | Path | None = None,
               ocr: dict | None = None, slide: int = 1, checks: dict | None = None,
               ui_boxes: list[list[float]] | None = None,
               scenery_mask_boxes: list[list[float]] | None = None,
               protect_boxes: list[list[float]] | None = None) -> dict:
    source = np.asarray(Image.open(source_path).convert('RGB'))
    height, width = source.shape[:2]
    office_lines = None
    if render_path and (Path(render_path).parent / f'page-{slide:02d}-text.json').is_file():
        office_lines = read_office_text_layout(
            render_path, slide, (width, height), hashlib.sha256(Path(pptx_path).read_bytes()).hexdigest()
        )
    inspected = inspect_pptx(pptx_path, (width, height), slide, office_lines=office_lines, source=source)
    owner = inspected['owner']
    raw_content = content_mask(source)
    content = raw_content
    raw_plate_frac: float | None = None
    scenery_excluded_frac: float | None = None
    if scenery_mask_boxes:
        scenery_m = np.zeros((height, width), dtype=bool)
        for sb in scenery_mask_boxes:
            if not sb or len(sb) != 4:
                continue
            sx0 = max(0, int(round(float(sb[0]))))
            sy0 = max(0, int(round(float(sb[1]))))
            sx1 = min(width, int(round(float(sb[0]) + float(sb[2]))))
            sy1 = min(height, int(round(float(sb[1]) + float(sb[3]))))
            if sx1 > sx0 and sy1 > sy0:
                scenery_m[sy0:sy1, sx0:sx1] = True
        protect_m = np.zeros((height, width), dtype=bool)
        for pb in (protect_boxes or ()):
            if not pb or len(pb) != 4:
                continue
            px0 = max(0, int(round(float(pb[0]))) - 4)
            py0 = max(0, int(round(float(pb[1]))) - 4)
            px1 = min(width, int(round(float(pb[0]) + float(pb[2]))) + 4)
            py1 = min(height, int(round(float(pb[1]) + float(pb[3]))) + 4)
            if px1 > px0 and py1 > py0:
                protect_m[py0:py1, px0:px1] = True
        effective_scenery = scenery_m & (~protect_m)
        raw_total = float(max(1, raw_content.sum()))
        plate_cls_idx = CLASSES.index('plate')
        raw_plate_frac = round(float(((owner == plate_cls_idx) & raw_content).sum()) / raw_total, 4)
        scenery_excluded_frac = round(float((raw_content & effective_scenery).sum()) / raw_total, 4)
        content = raw_content & (~effective_scenery)
    total = float(width * height)
    content_total = float(max(1, content.sum()))
    area = {c: round(float((owner == i).sum()) / total, 4) for i, c in enumerate(CLASSES)}
    content_share = {c: round(float(((owner == i) & content).sum()) / content_total, 4)
                     for i, c in enumerate(CLASSES)}
    counts: dict[str, int] = {}
    for obj in inspected['objects']:
        counts[obj['class']] = counts.get(obj['class'], 0) + 1
    native_editable = round(sum(content_share[c] for c in NATIVE_EDITABLE), 4)
    movable_raster = round(sum(content_share[c] for c in MOVABLE_RASTER), 4)
    result = {
        'schema': SCHEMA,
        'source': str(source_path),
        'pptx': str(pptx_path),
        'slide': slide,
        'image_size': [width, height],
        'object_counts': counts,
        'visible_area_fraction': area,
        'content_fraction': content_share,
        'native_editable_content_fraction': native_editable,
        'editable_content_fraction': native_editable,
        'native_content_fraction': native_editable,
        'movable_raster_content_fraction': movable_raster,
        'duplicate_raster_content_fraction': content_share['duplicate_picture'],
        'picture_content_fraction': round(content_share['opaque_picture'] + content_share['asset'], 4),
        'duplicate_picture_fraction': content_share['duplicate_picture'],
        'native_editable_fraction': round(sum(content_share[c] for c in ('shape','table','chart','text')), 4),
        'raster_plate_content_fraction': content_share['plate'],
        'notes': [
            'content_fraction is measured on source pixels with local structure; text is frame area, not ink.',
            'editable_content_fraction includes native editable primitives only (shape/table/chart/text); movable raster graphics and duplicate crops are reported separately.',
            'Measurements only: not human, WPS or publication acceptance.',
        ],
    }
    if raw_plate_frac is not None:
        result['raster_plate_content_fraction_raw'] = raw_plate_frac
        result['scenery_excluded_content_fraction'] = scenery_excluded_frac
    result['movable_asset_fraction'] = None
    if checks is not None:
        digest = hashlib.sha256(Path(pptx_path).read_bytes()).hexdigest()
        office = checks.get('office', {})
        if checks.get('pptx_sha256') != digest or office.get('pptx_sha256') != digest:
            raise ValueError('Office checks refer to another PPTX')
        pages = checks.get('residuals', [])
        if office.get('status') == 'PASS_APP_AUTOMATED' and len(pages) >= slide:
            passed = {r['id'] for r in pages[slide - 1] if r.get('residual_check_status') == 'PASS'
                      and r.get('residual_pixels_confirmed') == 0}
            actions = {}
            for row in office.get('records', []):
                if row.get('page') == slide and row.get('saved_reopened') and row.get('outside_pixels') == 0:
                    actions.setdefault(row['id'], set()).add(row['action'])
            verified = [obj['z'] for obj in inspected['objects'] if obj['class'] in ('opaque_picture', 'asset')
                        and obj['name'] in passed and {'move-scale', 'delete'} <= actions.get(obj['name'], set())]
            pixels = np.isin(inspected['owner_z'], verified) & content
            result['movable_asset_fraction'] = round(float(pixels.sum()) / content_total, 4)
    if render_path is not None:
        render = np.asarray(Image.open(render_path).convert('RGB'))
        result['fidelity'] = fidelity(source, render)
        result['render'] = str(render_path)
        # A later object may overlap empty margins of a perfectly legible label.
        # Confirm a loss of visible strokes in the Office render before failing delivery.
        overlap_names = set(inspected['exploded_view']['occluded_text_names'])
        if overlap_names:
            if render.shape != source.shape:
                render = cv2.resize(render, (width, height), interpolation=cv2.INTER_AREA)
            rendered_content = content_mask(render)
            hidden = []
            for obj in inspected['objects']:
                if obj['class'] != 'text' or obj['name'] not in overlap_names:
                    continue
                x, y, w, h = obj['bbox']
                roi = np.s_[max(0, y):max(0, min(height, y+h)), max(0, x):max(0, min(width, x+w))]
                source_strokes = int(raw_content[roi].sum())
                if source_strokes >= 12 and rendered_content[roi].sum() < 0.15 * source_strokes:
                    hidden.append(obj['name'])
            inspected['exploded_view']['render_hidden_text_names'] = hidden
    result['non_logo_native_line_recall'] = None
    if ocr is not None and ocr.get('scope')=='independent_non_logo_editable_lines':
        lines = ocr.get('lines', [])
        native = _native_fields(inspected['objects'])
        hits = sum(any(_norm(line['text']) in _norm(obj['text'])
                       and _overlap(line['bbox'],obj['bbox']) > 0.5*line['bbox'][2]*line['bbox'][3]
                       for obj in native) for line in lines if _norm(line['text']))
        count = sum(bool(_norm(line['text'])) for line in lines)
        result.update(non_logo_reference_lines=count, non_logo_matched_lines=hits,
                      non_logo_native_line_recall=round(hits/count,4) if count else None)
    if ocr is not None:
        result['text'] = text_metrics(inspected['objects'], ocr.get('lines', []), image_size=(width, height), ui_boxes=ui_boxes)
    result['exploded_view'] = inspected['exploded_view']
    result['objects'] = inspected['objects']
    return result


def save_owner_preview(source_path: str | Path, pptx_path: str | Path, out_png: str | Path, slide: int = 1) -> None:
    """Colour-coded ownership overlay for human inspection."""
    source = np.asarray(Image.open(source_path).convert('RGB'))
    owner = inspect_pptx(pptx_path, (source.shape[1], source.shape[0]), slide)['owner']
    palette = np.array([[255, 255, 255], [220, 40, 40], [255, 160, 0], [250, 220, 60], [40, 170, 60],
                        [60, 120, 230], [150, 80, 200], [0, 170, 170], [30, 30, 30]], np.float32)
    overlay = (0.45 * source.astype(np.float32) + 0.55 * palette[owner]).clip(0, 255).astype(np.uint8)
    Image.fromarray(overlay).save(out_png)


def write_json(path: str | Path, payload: dict) -> None:
    Path(path).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')

from . import scorecard_ooxml, scorecard_fidelity
from .facade import install_facade
install_facade(__name__, (scorecard_ooxml, scorecard_fidelity))

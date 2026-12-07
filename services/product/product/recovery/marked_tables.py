"""Stage fully ruled tables with source-grid and OCR cell ownership evidence."""

import json
import shutil
import subprocess

import cv2
import numpy as np
from PIL import Image

from ..contracts import intersection
from ..materialize import digest, write
from ..object_contracts import ClosedObject
from ..object_unmix import backing_from_evidence
from ..parallel_contracts import SceneGraph
from ..parallel_fusion import fuse_incremental_scene
from ..parallel_rebuild import adapt, array_sha
from ..parallel_store import key
from ..office_host import ROOT, compiler_runtime
from .container_stage import _hex
from .marked_ownership import record_claims


def _lines(tile, axis):
    diff = np.abs(np.diff(tile.astype(float), axis=axis)).max(2)
    hits = np.flatnonzero((diff > 15).mean(axis=1 - axis) > 0.54)
    groups = np.split(hits, np.flatnonzero(np.diff(hits) > 4) + 1)
    return [int(round(float(np.median(g)))) + 1 for g in groups if len(g)]


def _infer_whitespace_gutters(
    enclosed_ocr: list[dict],
    x_lo: int,
    x_hi: int,
    min_gutter_px: int = 12,
) -> list[int] | None:
    """Infer column boundary xs from clean vertical whitespace gutters separating >=2 aligned text columns."""
    if x_hi - x_lo < 80 or len(enclosed_ocr) < 6:
        return None
    occ = np.zeros(x_hi - x_lo, dtype=bool)
    for ln in enclosed_ocr:
        lx, _, lw, _ = [int(round(float(v))) for v in ln['bbox']]
        sx0 = max(0, lx - x_lo)
        sx1 = min(x_hi - x_lo, lx + lw - x_lo)
        if sx1 > sx0:
            occ[sx0:sx1] = True
    # Find internal empty runs >= min_gutter_px (ignore leading/trailing margins)
    first_ink = int(np.argmax(occ)) if occ.any() else 0
    last_ink = len(occ) - int(np.argmax(occ[::-1])) if occ.any() else 0
    if last_ink <= first_ink + 40:
        return None
    gutters: list[int] = []
    run_s = None
    for idx in range(first_ink, last_ink):
        if not occ[idx]:
            if run_s is None:
                run_s = idx
        elif run_s is not None:
            if idx - run_s >= min_gutter_px:
                gutters.append(x_lo + (run_s + idx) // 2)
            run_s = None
    if not gutters:
        return None
    return [x_lo, *gutters, x_hi]


def _detect_flat_ruled_rows_tables(image: np.ndarray, ocr_lines: list[dict]) -> list[dict]:
    """Detect borderless-column horizontal-rule tables (>=4 uniform width horizontal dividers + >=2 column gutters)."""
    h_img, w_img = image.shape[:2]
    valid_ocr = [ln for ln in ocr_lines if ln.get('score', 0) >= 0.85 and len(ln.get('bbox', [])) == 4]
    if len(valid_ocr) < 6 or h_img < 90 or w_img < 220:
        return []
    img_f = image.astype(np.float32)
    h_diff = np.abs(img_f[1:, :, :] - img_f[:-1, :, :]).max(axis=2) > 6.5
    h_kern = cv2.getStructuringElement(cv2.MORPH_RECT, (max(120, w_img // 6), 1))
    h_runs = cv2.morphologyEx(h_diff.astype(np.uint8), cv2.MORPH_OPEN, h_kern)
    n_c, _, stats, _ = cv2.connectedComponentsWithStats(h_runs, connectivity=8)
    horiz_segs: list[tuple[int, int, int]] = []
    for cid in range(1, n_c):
        sx, sy, sw, sh, _ = [int(v) for v in stats[cid]]
        if sw >= 220 and sh <= 4 and sw <= 0.92 * w_img:
            horiz_segs.append((sy, sx, sx + sw))
    if len(horiz_segs) < 4:
        return []
    # Cluster horizontal segments with matching [x0, x1] within 14px
    horiz_segs.sort()
    used_s: set[int] = set()
    candidates: list[dict] = []
    for i_s, (y0_s, x0_s, x1_s) in enumerate(horiz_segs):
        if i_s in used_s:
            continue
        grp = [(y0_s, x0_s, x1_s)]
        for j_s in range(i_s + 1, len(horiz_segs)):
            y_j, x0_j, x1_j = horiz_segs[j_s]
            if abs(x0_j - x0_s) <= 14 and abs(x1_j - x1_s) <= 14:
                grp.append((y_j, x0_j, x1_j))
        # Deduplicate close parallel rule lines within 6px
        ys_sorted = sorted(g[0] for g in grp)
        ys_u: list[int] = []
        for yv in ys_sorted:
            if not ys_u or yv - ys_u[-1] >= 18:
                ys_u.append(yv)
        if len(ys_u) < 4:
            continue
        gaps = np.diff(ys_u)
        if np.any(gaps > 110):
            continue
        bx0 = max(0, int(round(np.median([g[1] for g in grp]))) - 2)
        bx1 = min(w_img, int(round(np.median([g[2] for g in grp]))) + 2)
        box = [bx0, max(0, ys_u[0] - 2), bx1 - bx0, min(h_img - max(0, ys_u[0] - 2), ys_u[-1] - ys_u[0] + 4)]
        enclosed = [ln for ln in valid_ocr if intersection(ln['bbox'], box) >= 0.75 * max(1.0, ln['bbox'][2] * ln['bbox'][3])]
        if len(enclosed) < 6:
            continue
        xs = _infer_whitespace_gutters(enclosed, box[0], box[0] + box[2])
        if not xs or len(xs) < 3:
            continue
        # Verify at least 80% of grid cells contain OCR text
        n_rows = len(ys_u) - 1
        n_cols = len(xs) - 1
        hits_cell = 0
        for r_idx in range(n_rows):
            rt, rb = ys_u[r_idx], ys_u[r_idx + 1]
            for c_idx in range(n_cols):
                cl, cr = xs[c_idx], xs[c_idx + 1]
                cell_b = [cl, rt, cr - cl, rb - rt]
                if any(intersection(ln['bbox'], cell_b) >= 0.50 * max(1.0, ln['bbox'][2] * ln['bbox'][3]) for ln in enclosed):
                    hits_cell += 1
        if hits_cell >= int(0.80 * n_rows * n_cols):
            for j_s in range(i_s, len(horiz_segs)):
                if abs(horiz_segs[j_s][1] - x0_s) <= 14 and abs(horiz_segs[j_s][2] - x1_s) <= 14:
                    used_s.add(j_s)
            candidates.append({'id': f'auto-flat-tbl-{len(candidates) + 1}', 'route': 'table', 'bbox': box})
    return candidates


def detect_candidate_tables(image: np.ndarray, ocr_lines: list[dict]) -> list[dict]:
    """Deterministically detect ruled grid tables (closed cross-grid or horizontal-rule + column-gutter tables)."""
    h_img, w_img = image.shape[:2]
    if h_img < 80 or w_img < 120 or len(ocr_lines) < 6:
        return []
    img_i = image.astype(np.int16)
    h_edge = np.zeros((h_img, w_img), dtype=np.uint8)
    v_edge = np.zeros((h_img, w_img), dtype=np.uint8)
    h_edge[:-1, :] = (np.abs(img_i[1:, :, :] - img_i[:-1, :, :]).max(axis=2) > 18).astype(np.uint8)
    v_edge[:, :-1] = (np.abs(img_i[:, 1:, :] - img_i[:, :-1, :]).max(axis=2) > 18).astype(np.uint8)

    h_kern = cv2.getStructuringElement(cv2.MORPH_RECT, (max(80, w_img // 10), 1))
    v_kern = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(45, h_img // 12)))
    h_long = cv2.morphologyEx(h_edge, cv2.MORPH_OPEN, h_kern)
    v_long = cv2.morphologyEx(v_edge, cv2.MORPH_OPEN, v_kern)
    grid = cv2.dilate(h_long, np.ones((3, 3), np.uint8)) | cv2.dilate(v_long, np.ones((3, 3), np.uint8))
    cross = (cv2.dilate(h_long, np.ones((5, 5), np.uint8)) > 0) & (cv2.dilate(v_long, np.ones((5, 5), np.uint8)) > 0)

    valid_ocr = [ln for ln in ocr_lines if ln.get('score', 0) >= 0.85 and len(ln.get('bbox', [])) == 4]
    n_c, lbl, stats, _ = cv2.connectedComponentsWithStats(grid.astype(np.uint8), connectivity=8)
    candidates: list[dict] = []
    for cid in range(1, n_c):
        gx, gy, gw, gh, _ = [int(v) for v in stats[cid]]
        if gw < 120 or gh < 60 or gw * gh > 0.72 * w_img * h_img:
            continue
        comp_cross = cross[gy:gy + gh, gx:gx + gw] & (lbl[gy:gy + gh, gx:gx + gw] == cid)
        nc_x, _, _, _ = cv2.connectedComponentsWithStats(comp_cross.astype(np.uint8), connectivity=8)
        if nc_x - 1 < 6:
            continue
        ys = _lines(image[gy:gy + gh, gx:gx + gw], 0)
        xs = _lines(image[gy:gy + gh, gx:gx + gw], 1)
        if len(ys) < 3 or len(xs) < 3:
            continue
        box = [max(0, gx - 2), max(0, gy - 2), min(w_img - max(0, gx - 2), gw + 4), min(h_img - max(0, gy - 2), gh + 4)]
        enclosed = [ln for ln in valid_ocr if intersection(ln['bbox'], box) >= 0.75 * max(1.0, ln['bbox'][2] * ln['bbox'][3])]
        if len(enclosed) < 6:
            continue
        candidates.append({'id': f'auto-det-tbl-{len(candidates) + 1}', 'route': 'table', 'bbox': box})
    for ft in _detect_flat_ruled_rows_tables(image, ocr_lines):
        if not any(intersection(ft['bbox'], ex['bbox']) >= 0.50 * min(ft['bbox'][2] * ft['bbox'][3], ex['bbox'][2] * ex['bbox'][3]) for ex in candidates):
            candidates.append(ft)
    return candidates


def table_from_mark(image, mark, lines, fonts):
    from image2ppt_vision.table_reconstruction import verify_table
    from image2ppt_vision.plans import PlanValidationError
    from image2ppt_vision.layers import contains

    x, y, w, h = map(round, mark['bbox'])
    l, t = max(0, x - 9), max(0, y - 9)
    tile = image[t : y + h + 10, l : x + w + 10]
    ys = [t + i for i in _lines(tile, 0)]
    if len(ys) < 3:
        diff_h = np.abs(np.diff(tile.astype(float), axis=0)).max(2)
        hits_h = np.flatnonzero((diff_h > 6.5).mean(axis=1) > 0.68)
        groups_h = np.split(hits_h, np.flatnonzero(np.diff(hits_h) > 4) + 1)
        ys = [t + int(round(float(np.median(g)))) + 1 for g in groups_h if len(g)]
    if len(ys) < 3 or len(ys) > 100:
        return None
    xs = [l + i for i in _lines(tile[ys[1] - t + 2 : ys[-1] - t - 2], 1)]
    if len(xs) < 3:
        in_lines = [ln for ln in lines if ln.get('score', 0) >= 0.85 and intersection(ln['bbox'], [x, y, w, h]) >= 0.75 * max(1.0, ln['bbox'][2] * ln['bbox'][3])]
        xs = _infer_whitespace_gutters(in_lines, x, x + w) or []
    if len(xs) < 3 or len(xs) > 32 or min(np.diff(ys)) < 14 or min(np.diff(xs)) < 22:
        return None
    box = [xs[0] - 2, ys[0] - 2, xs[-1] - xs[0] + 5, ys[-1] - ys[0] + 5]
    if min(box[:2]) < 0 or box[0] + box[2] > image.shape[1] or box[1] + box[3] > image.shape[0]:
        return None
    from ..runtime.marked_routes import iou

    if iou(box, mark['bbox']) < 0.85:
        return None
    xs[0], xs[-1] = box[0], box[0] + box[2]
    ys[0], ys[-1] = box[1], box[1] + box[3]
    owned = [v for v in lines if intersection(v['bbox'], box)]
    if any(not contains(box, v['bbox']) or v.get('score', 0) < 0.85 for v in owned):
        return None
    rows, styles = [], []
    for r, (top, bottom) in enumerate(zip(ys, ys[1:])):
        row = []
        for c, (left, right) in enumerate(zip(xs, xs[1:])):
            cell = [left, top, right - left, bottom - top]
            words = sorted(
                (v for v in owned if contains(cell, v['bbox'])), key=lambda v: (v['bbox'][1], v['bbox'][0])
            )
            if not words:
                return None
            patch = image[top:bottom, left:right].astype(float)
            support = np.ones(patch.shape[:2], bool)
            support[:6] = False
            support[-6:] = False
            support[:, :6] = False
            support[:, -6:] = False
            glyphs = []
            for v in words:
                a, b, w, h = map(round, v['bbox'])
                a -= left
                b -= top
                support[max(0, b - 2) : b + h + 2, max(0, a - 2) : a + w + 2] = False
                glyphs.append(patch[b : b + h, a : a + w].reshape(-1, 3))
            if support.sum() < 15:
                return None
            fill = np.median(patch[support], axis=0)
            unknown = support & (abs(patch - fill).max(2) > 24)
            _, _, stats, _ = cv2.connectedComponentsWithStats(unknown.astype('uint8'), 8)
            if any(area > 12 for area in stats[1:, -1]):
                return None
            pixels = np.concatenate(glyphs)
            contrast = abs(pixels - fill).max(1)
            fg = np.median(pixels[contrast >= np.percentile(contrast, 94)], axis=0)
            row.append(''.join(v['text'] for v in words))
            styles.append({'row': r, 'column': c, 'fill': _hex(fill), 'color': _hex(fg), 'bold': r == 0})
        rows.append(row)
    widths, heights = np.diff(xs).tolist(), np.diff(ys).tolist()
    plan = {
        'bbox': box,
        'rows': rows,
        'merges': [],
        'row_heights': heights,
        'column_widths': widths,
        'ocr_ids': [v['id'] for v in owned],
    }
    try:
        verify_table(plan, lines, {})
    except PlanValidationError:
        return None
    size = float(np.median([v['bbox'][3] for v in owned])) * 0.72 * 0.75
    return (
        box,
        owned,
        {
            'rows': rows,
            'column_tracks': [{'mode': 'fr', 'value': w} for w in widths],
            'row_heights': heights,
            'merges': [],
            'cell_styles': styles,
            'header_row': False,
            'banded_rows': False,
            'font': {'ea': fonts.ea, 'latin': fonts.latin, 'size_pt': size},
        },
    )


def stage_tables(baseline, output, fields, skip):
    _, node = compiler_runtime()
    check = subprocess.run(
        [
            str(node),
            '--input-type=module',
            '-e',
            "import {COMPILER} from './scripts/capabilities.mjs';console.log(COMPILER.native_tables)",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=20,
        check=True,
    )
    if check.stdout.strip() != 'true':
        return baseline, [], set()
    graph = SceneGraph.model_validate_json((baseline / 'scene.json').read_text(encoding='utf8'))
    inv = json.loads((baseline / 'runtime-ocr-protection.json').read_text(encoding='utf8'))
    rb = graph.raster_backing
    source = baseline / 'source.png'
    backing = baseline / rb['path']
    if (
        digest(source) != graph.source_sha256
        or inv['source_sha256'] != graph.source_sha256
        or digest(backing) != rb['sha256']
    ):
        raise ValueError('stale table evidence')
    image = np.array(Image.open(source).convert('RGB'))
    plate = np.array(Image.open(backing).convert('RGBA'))
    staged = []
    members = set()
    for field in fields:
        tid = 'tbl-' + key([graph.source_sha256, field['id']])[:16]
        if tid in skip or field['id'] in skip or tid in graph.selected or not graph.text.styles:
            continue
        data = table_from_mark(image, field, inv['lines'], graph.text.styles[0])
        if not data:
            continue
        box, owned, payload = data
        if any(intersection(box, r['bbox']) for r in graph.selected.values()):
            continue
        x, y, w, h = box
        mask = np.zeros(image.shape[:2], bool)
        mask[y : y + h, x : x + w] = True
        bg, err, _ = backing_from_evidence(plate[..., :3], box, np.zeros_like(mask), graph.surface)
        if not np.isfinite(err) or err > 4:
            continue
        obj = ClosedObject(
            id=tid,
            kind='illustration',
            bbox=box,
            layers=['source-plate.png'],
            components=['table'],
            parts=[{'name': 'table', 'bbox': box, 'layers': ['source-plate.png']}],
            text_policy='exclude_independent_text',
            description='Source-verified table grid',
            prompt_en='independent native table',
        )
        fused = fuse_incremental_scene(baseline, base_graph=graph, added_assets=[obj])
        if fused.ownership[tid] != 'RESOLVED':
            continue
        if not staged:
            shutil.copytree(baseline, output)
        graph = fused
        proof = output / (tid + '-owner.npz')
        bg = np.rint(bg).clip(0, 255).astype(np.uint8)
        np.savez_compressed(proof, mask=mask, restore_bbox=box, backing_patch=bg)
        lids = {v['id'] for v in owned}
        covered = [k for k, v in graph.text.members.items() if v and set(v) <= lids]
        rec = {
            'id': tid,
            'kind': 'table',
            'bbox': box,
            'restore_bbox': box,
            'payload': payload,
            'mark_id': field['id'],
            'covered_text_ids': covered,
            'cell_evidence': owned,
            'source_sha256': graph.source_sha256,
            'method': 'ocr-verified-grid/1',
            'state': 'STAGED',
            'quality': 'REVIEW_REQUIRED',
            'human_acceptance': False,
            'complete_owner_scope': True,
            'original_owner': 'source-plate',
            'mask_sha256': array_sha(mask.astype('uint8')),
            'owner_evidence': {
                'file': proof.name,
                'sha256': digest(proof),
                'method': 'source-grid-and-lateral-backing',
            },
        }
        graph.selected[tid] = rec
        graph.transactions.append(rec)
        staged.append(tid)
        members.update(covered)
        plate[y : y + h, x : x + w, :3] = bg
    if staged:
        Image.fromarray(plate).save(output / backing.name)
        graph.raster_backing = {**rb, 'sha256': digest(output / backing.name)}
        record_claims(output, (graph.selected[k] for k in staged))
        write(output / 'scene.json', graph.model_dump())
        write(output / 'transactions.json', graph.transactions)
        write(output / 'slideir.json', adapt(graph, output))
    return output if staged else baseline, staged, members

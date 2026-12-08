"""Pixel fidelity and OCR evidence metrics."""
from difflib import SequenceMatcher
import re
import cv2
import numpy as np

NUMERIC_FIELD = re.compile(r'[+-]?\d+(?:[.,]\d+)*[%％]?')
def _native_fields(objects):
    return [o for o in objects if o['class']=='text'] + [
        cell for o in objects if o['class']=='table' for cell in o.get('cells',())] + [
        label for o in objects if o['class']=='chart' for label in o.get('chart_labels', ())]


def content_mask(source: np.ndarray, std_threshold: float = 6.0) -> np.ndarray:
    """Pixels carrying visible structure (edges, ink, texture) rather than flat fill."""
    gray = cv2.cvtColor(source, cv2.COLOR_RGB2GRAY).astype(np.float32)
    mean = cv2.blur(gray, (5, 5))
    var = cv2.blur(gray * gray, (5, 5)) - mean * mean
    return np.sqrt(np.maximum(var, 0)) > std_threshold


def ssim(a: np.ndarray, b: np.ndarray) -> float:
    x = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY).astype(np.float64)
    y = cv2.cvtColor(b, cv2.COLOR_RGB2GRAY).astype(np.float64)
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    blur = lambda v: cv2.GaussianBlur(v, (11, 11), 1.5)
    mx, my = blur(x), blur(y)
    sxx, syy, sxy = blur(x * x) - mx * mx, blur(y * y) - my * my, blur(x * y) - mx * my
    value = ((2 * mx * my + c1) * (2 * sxy + c2)) / ((mx * mx + my * my + c1) * (sxx + syy + c2))
    return float(value.mean())


def _lab(rgb: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(rgb.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(np.float64)


def ciede2000(lab1: np.ndarray, lab2: np.ndarray) -> np.ndarray:
    """Vectorised CIEDE2000 (kL=kC=kH=1) for (N,3) Lab arrays."""
    L1, a1, b1 = lab1.T
    L2, a2, b2 = lab2.T
    c1, c2 = np.hypot(a1, b1), np.hypot(a2, b2)
    cbar = (c1 + c2) / 2
    g = 0.5 * (1 - np.sqrt(cbar ** 7 / (cbar ** 7 + 25.0 ** 7)))
    a1p, a2p = (1 + g) * a1, (1 + g) * a2
    c1p, c2p = np.hypot(a1p, b1), np.hypot(a2p, b2)
    h1p = np.degrees(np.arctan2(b1, a1p)) % 360
    h2p = np.degrees(np.arctan2(b2, a2p)) % 360
    dLp, dCp = L2 - L1, c2p - c1p
    dh = h2p - h1p
    dh = np.where(dh > 180, dh - 360, np.where(dh < -180, dh + 360, dh))
    dh = np.where(c1p * c2p == 0, 0, dh)
    dHp = 2 * np.sqrt(c1p * c2p) * np.sin(np.radians(dh) / 2)
    Lbar, Cbar = (L1 + L2) / 2, (c1p + c2p) / 2
    hsum = h1p + h2p
    hbar = np.where(np.abs(h1p - h2p) > 180, np.where(hsum < 360, (hsum + 360) / 2, (hsum - 360) / 2), hsum / 2)
    hbar = np.where(c1p * c2p == 0, hsum, hbar)
    t = (1 - 0.17 * np.cos(np.radians(hbar - 30)) + 0.24 * np.cos(np.radians(2 * hbar))
         + 0.32 * np.cos(np.radians(3 * hbar + 6)) - 0.20 * np.cos(np.radians(4 * hbar - 63)))
    sl = 1 + 0.015 * (Lbar - 50) ** 2 / np.sqrt(20 + (Lbar - 50) ** 2)
    sc, sh = 1 + 0.045 * Cbar, 1 + 0.015 * Cbar * t
    rt = (-2 * np.sqrt(Cbar ** 7 / (Cbar ** 7 + 25.0 ** 7))
          * np.sin(np.radians(60 * np.exp(-(((hbar - 275) / 25) ** 2)))))
    return np.sqrt((dLp / sl) ** 2 + (dCp / sc) ** 2 + (dHp / sh) ** 2 + rt * (dCp / sc) * (dHp / sh))


def fidelity(source: np.ndarray, render: np.ndarray, *, max_pixels: int = 400_000) -> dict:
    if render.shape != source.shape:
        render = cv2.resize(render, (source.shape[1], source.shape[0]), interpolation=cv2.INTER_AREA)
    diff = np.abs(source.astype(np.int16) - render.astype(np.int16))
    step = max(1, int(np.ceil(np.sqrt(source.shape[0] * source.shape[1] / max_pixels))))
    de = ciede2000(_lab(source[::step, ::step]), _lab(render[::step, ::step]))
    return {
        'mae_rgb': round(float(diff.mean()), 3),
        'p95_abs_rgb': round(float(np.percentile(diff.max(2), 95)), 3),
        'ssim': round(ssim(source, render), 4),
        'delta_e2000_mean': round(float(de.mean()), 3),
        'delta_e2000_p95': round(float(np.percentile(de, 95)), 3),
        'delta_e2000_gt10_fraction': round(float((de > 10).mean()), 4),
        'delta_e_sample_step': step,
    }


def _norm(text: str) -> str:
    return re.sub(r'\s+', '', text or '')


def _overlap(a, b) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    w = min(ax + aw, bx + bw) - max(ax, bx)
    h = min(ay + ah, by + bh) - max(ay, by)
    return max(0.0, w) * max(0.0, h)


def _is_logo_ocr_line(ln: dict, lb: list[float], image_size: tuple[int, int] | None) -> bool:
    if ln.get('is_logo'):
        return True
    if image_size is not None and len(lb) == 4:
        w_img, h_img = image_size
        if w_img > 0 and h_img > 0 and lb[0] >= 0.80 * w_img and lb[1] <= 0.16 * h_img and lb[2] <= 0.18 * w_img:
            return True
    return False


def text_metrics(objects: list[dict], ocr_lines: list[dict], min_score: float = 0.5, *,
                 image_size: tuple[int, int] | None = None,
                 ui_boxes: list[list[float]] | None = None) -> dict:
    """Match independent OCR lines to native text frames by spatial overlap and wording."""
    natives = _native_fields(objects)
    compact_icon_boxes = [
        o['bbox'] for o in objects
        if o.get('class') in ('asset', 'image')
        and len(o.get('bbox') or []) == 4
        and float(o['bbox'][2]) <= 220.0
        and float(o['bbox'][3]) <= 220.0
        and not any(k in str(o.get('name') or '').lower() for k in ('source-plate', 'bg-clean', 'clean-plate', 'background'))
    ]
    lines = [ln for ln in ocr_lines if _norm(ln.get('text')) and ln.get('score', 1.0) >= min_score]
    total_chars = sum(len(_norm(ln['text'])) for ln in lines)
    matched_chars = 0.0
    matched_lines = 0
    non_logo_total = 0
    non_logo_matched = 0
    non_logo_chars = 0
    non_logo_matched_chars = 0.0
    short_total = 0
    short_exact_matched = 0
    truncated_short_texts = []
    ious = []
    rows = []
    for ln in lines:
        ref = _norm(ln['text'])
        lb = [float(v) for v in ln['bbox']]
        is_logo = _is_logo_ocr_line(ln, lb, image_size)
        in_embedded_ui = bool(ui_boxes) and any(
            _overlap(lb, ub) >= 0.70 * max(1.0, lb[2] * lb[3]) for ub in ui_boxes
        )
        in_icon_glyph = bool(compact_icon_boxes) and any(
            _overlap(lb, ib) >= 0.55 * max(1.0, lb[2] * lb[3]) for ib in compact_icon_boxes
        )
        excluded_from_non_logo = is_logo or in_embedded_ui
        if not excluded_from_non_logo:
            non_logo_total += 1
            non_logo_chars += len(ref)
        ref_core = ref.strip('•·●▪◆▶➤|丨｜')
        numeric_field = NUMERIC_FIELD.fullmatch(ref_core) is not None
        is_short_core = (
            (not excluded_from_non_logo)
            and not (in_icon_glyph and len(ref_core) <= 3)
            and (2 <= len(ref_core) <= 6 or (numeric_field and len(ref_core) == 1))
            and any(c.isalnum() for c in ref_core)
        )
        if is_short_core:
            short_total += 1
        best, best_ratio, best_iou = None, 0.0, 0.0
        # OCR can join neighboring labels and their vertical divider into one
        # line. Credit only a complete, spatially ordered set of exact labels.
        segments = [s for s in re.split(r'[|丨｜]', ref) if s]
        if len(segments) > 1:
            neighbors = sorted(
                (n for n in natives if _norm(n['text']) in segments
                 and _overlap(lb, n['bbox']) >= 0.45 * max(1, n['bbox'][2] * n['bbox'][3])
                 and lb[1] <= n['bbox'][1] + n['bbox'][3] / 2 <= lb[1] + lb[3]),
                key=lambda n: n['bbox'][0],
            )
            if [_norm(n['text']) for n in neighbors] == segments:
                best = {'name': ' + '.join(n['name'] for n in neighbors), 'text': ref}
                best_ratio = 1.0
                best_iou = min(1.0, sum(_overlap(lb, n['bbox']) for n in neighbors) / max(1.0, lb[2]*lb[3]))
        exact_short_hit = is_short_core and best is not None
        best_short_exact = exact_short_hit
        for nat in natives:
            ov = _overlap(lb, nat['bbox'])
            if ov <= 0.25 * lb[2] * lb[3]:
                continue
            cand = _norm(nat['text'])
            if nat.get('exact_only') and cand != ref_core:
                continue
            short_hit = is_short_core and (
                ref_core in NUMERIC_FIELD.findall(cand) if numeric_field else ref_core in cand
            )
            if short_hit:
                exact_short_hit = True
            if ov <= 0.3 * lb[2] * lb[3]:
                continue
            # Partial match: a merged paragraph frame contains this OCR line.
            matcher = SequenceMatcher(None, ref, cand, autojunk=False)
            ratio = sum(block.size for block in matcher.get_matching_blocks()) / max(1, len(ref))
            if ratio > 0 and (short_hit, ratio) > (best_short_exact, best_ratio):
                union = lb[2] * lb[3] + nat['bbox'][2] * nat['bbox'][3] - ov
                best, best_ratio, best_iou = nat, ratio, ov / max(1.0, union)
                best_short_exact = short_hit
        if is_short_core:
            if exact_short_hit:
                short_exact_matched += 1
            else:
                truncated_short_texts.append({'ocr_text': ln['text'], 'matched_text': best['text'] if best else None, 'bbox': lb})
        matched = best is not None and best_ratio >= 0.5 and (not is_short_core or best_short_exact)
        if matched:
            matched_lines += 1
            matched_chars += best_ratio * len(ref)
            ious.append(best_iou)
            if not excluded_from_non_logo:
                non_logo_matched += 1
                non_logo_matched_chars += best_ratio * len(ref)
        rows.append({'ocr_text': ln['text'], 'bbox': lb, 'matched_object': best['name'] if matched else None,
                     'char_ratio': round(best_ratio, 3), 'is_logo': is_logo, 'in_embedded_ui': in_embedded_ui})
    return {
        'reference': 'independent OCR lines (not a human inventory)',
        'ocr_lines': len(lines),
        'ocr_chars': total_chars,
        'native_text_objects': sum(o['class']=='text' for o in objects),
        'native_table_cells_with_text': sum(len(o.get('cells',())) for o in objects),
        'matched_lines': matched_lines,
        'line_recall': round(matched_lines / len(lines), 4) if lines else None,
        'char_recall': round(matched_chars / total_chars, 4) if total_chars else None,
        'non_logo_ocr_lines': non_logo_total,
        'non_logo_matched_lines': non_logo_matched,
        'non_logo_line_recall': round(non_logo_matched / non_logo_total, 4) if non_logo_total else None,
        'non_logo_char_recall': round(non_logo_matched_chars / non_logo_chars, 4) if non_logo_chars else None,
        'short_text_count': short_total,
        'short_text_exact_matched': short_exact_matched,
        'short_text_exact_recall': round(short_exact_matched / short_total, 4) if short_total else None,
        'truncated_short_texts': truncated_short_texts[:30],
        'mean_frame_iou': round(float(np.mean(ious)), 4) if ious else None,
        'unmatched': [r for r in rows if r['matched_object'] is None and not r['in_embedded_ui']][:50],
    }

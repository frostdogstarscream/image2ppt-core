"""perception / theme_master implementation."""
from __future__ import annotations
from ...materialize import digest
from ..contracts import ThemePaletteSpec
from ..core.color_lab import delta_e_cie2000
from ..core.color_lab import lab_chroma
from ..core.color_lab import rgb_to_hex
from ..core.color_lab import rgb_to_lab
from ..core.geometry import box_mask as _box_mask
from ..core.geometry import clip_box as _clip_box
from ..perception.canvas_field import _estimate_canvas_field_lab
from ..perception.canvas_field import expand_logo_bbox_cc
from PIL import Image
from collections.abc import Sequence
from pathlib import Path
import cv2
import math
import numpy as np
import warnings


def _fit_channel_affine(ref_rgb: np.ndarray, src_rgb: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fit robust per-channel gain & offset aligning `src_rgb` onto `ref_rgb` over `mask`."""
    gains = np.ones(3, dtype=np.float32)
    offsets = np.zeros(3, dtype=np.float32)
    if int(mask.sum()) < 64:
        return gains, offsets
    r_pts = ref_rgb[mask].astype(np.float32)
    s_pts = src_rgb[mask].astype(np.float32)
    for c in range(3):
        rq25, rq50, rq75 = np.percentile(r_pts[:, c], [25, 50, 75])
        sq25, sq50, sq75 = np.percentile(s_pts[:, c], [25, 50, 75])
        siqr = float(sq75 - sq25)
        riqr = float(rq75 - rq25)
        g = float(np.clip(riqr / siqr, 0.92, 1.08)) if siqr >= 6.0 else 1.0
        off = float(np.clip(rq50 - g * sq50, -12.0, 12.0))
        gains[c] = g
        offsets[c] = off
    return gains, offsets

def _apply_affine(img_rgb: np.ndarray, gains: np.ndarray, offsets: np.ndarray) -> np.ndarray:
    out = img_rgb.astype(np.float32) * gains[None, None, :] + offsets[None, None, :]
    return np.clip(np.rint(out), 0.0, 255.0).astype(np.uint8)

def _geometric_median_stack(samples_f32: np.ndarray, valid_mask: np.ndarray, n_iter: int = 3) -> np.ndarray:
    """Vectorized Weiszfeld temporal geometric median over `(K, H, W, 3)` with `(K, H, W)` bool mask."""
    masked = np.where(valid_mask[..., None], samples_f32, np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        est = np.nanmedian(masked, axis=0).astype(np.float32)
    est = np.nan_to_num(est, nan=255.0)
    for _ in range(n_iter):
        diff = samples_f32 - est[None, ...]
        dist = np.sqrt((diff * diff).sum(axis=-1))
        wgt = np.where(valid_mask, 1.0 / np.maximum(dist, 0.5), 0.0).astype(np.float32)
        wsum = wgt.sum(axis=0)
        valid_any = wsum > 0.0
        num = (wgt[..., None] * samples_f32).sum(axis=0)
        est = np.where(valid_any[..., None], num / np.maximum(wsum[..., None], 1e-6), est)
    return np.clip(np.rint(est), 0.0, 255.0).astype(np.uint8)

def _measure_slide_theme(
    src_rgb: np.ndarray,
    src_lab: np.ndarray,
    raw_ocr_lines: Sequence[dict] | None = None,
    *,
    master_cluster_id: str | None = None,
    master_logo_bbox: list[float] | None = None,
) -> ThemePaletteSpec:
    """Measure polarity, primary canvas hex, dark/light text inks, and accent colors on one slide."""
    h, w = src_rgb.shape[:2]
    _, f_lab, primary_hex, _, _ = _estimate_canvas_field_lab(src_rgb, src_lab)
    canvas_L = float(np.median(f_lab[..., 0]))
    slide_L = src_lab[..., 0]
    dark_frac = float((slide_L < 38.0).mean())
    light_frac = float((slide_L > 72.0).mean())

    if canvas_L < 42.0:
        polarity = 'mixed' if light_frac >= 0.35 else 'dark'
    elif canvas_L >= 62.0:
        polarity = 'mixed' if dark_frac >= 0.25 else 'light'
    else:
        polarity = 'mixed'

    dark_inks: list[np.ndarray] = []
    light_inks: list[np.ndarray] = []
    for ln in (raw_ocr_lines or []):
        bb = ln.get('bbox') if isinstance(ln, dict) else getattr(ln, 'clean_bbox', None)
        if not bb or len(bb) != 4:
            continue
        x0, y0 = max(0, int(round(float(bb[0])))), max(0, int(round(float(bb[1]))))
        x1, y1 = min(w, int(round(float(bb[0]) + float(bb[2])))), min(h, int(round(float(bb[1]) + float(bb[3]))))
        if x1 - x0 < 6 or y1 - y0 < 6:
            continue
        crop_lab = src_lab[y0:y1, x0:x1]
        crop_rgb = src_rgb[y0:y1, x0:x1]
        bdr = np.concatenate([crop_lab[0, :], crop_lab[-1, :]], axis=0)
        bg_l = np.median(bdr, axis=0)
        ink_m = delta_e_cie2000(crop_lab, bg_l) >= 12.0
        if int(ink_m.sum()) < 6:
            continue
        ink_lab_pts = crop_lab[ink_m]
        ink_rgb_pts = crop_rgb[ink_m]
        ink_lab_med = np.median(ink_lab_pts, axis=0)
        ink_rgb_med = np.median(ink_rgb_pts, axis=0)
        if ink_lab_med[0] < bg_l[0] - 12.0 and ink_lab_med[0] < 48.0:
            dark_inks.append(ink_rgb_med)
        elif ink_lab_med[0] > bg_l[0] + 12.0 and ink_lab_med[0] > 75.0:
            hi_L = ink_lab_pts[:, 0] >= float(np.percentile(ink_lab_pts[:, 0], 80))
            hi_rgb_med = np.median(ink_rgb_pts[hi_L] if int(hi_L.sum()) >= 3 else ink_rgb_pts, axis=0)
            hi_lab = rgb_to_lab(hi_rgb_med)
            if float(hi_lab[0]) < 92.0 or float(lab_chroma(hi_lab)) > 10.0:
                hi_rgb_med = np.array([255.0, 255.0, 255.0], dtype=np.float32)
            light_inks.append(hi_rgb_med)

    dark_hex = rgb_to_hex(np.median(np.stack(dark_inks, axis=0), axis=0)) if dark_inks else '1F2937'
    if light_inks:
        cand_light_rgb = np.median(np.stack(light_inks, axis=0), axis=0)
        cand_light_lab = rgb_to_lab(cand_light_rgb)
        light_hex = rgb_to_hex(cand_light_rgb) if (float(cand_light_lab[0]) >= 92.0 and float(lab_chroma(cand_light_lab)) <= 10.0) else 'FFFFFF'
    else:
        light_hex = 'FFFFFF'

    # Sample top vivid accent hues
    step = max(1, int(math.sqrt((h * w) / 40000.0)))
    sub_lab = src_lab[::step, ::step].reshape(-1, 3)
    sub_rgb = src_rgb[::step, ::step].reshape(-1, 3)
    chroma = lab_chroma(sub_lab)
    vivid = chroma >= 28.0
    accents: list[str] = []
    if int(vivid.sum()) >= 20:
        v_rgb = sub_rgb[vivid]
        q_rgb = (v_rgb // 16) * 16 + 8
        u_vals, u_cnts = np.unique(q_rgb, axis=0, return_counts=True)
        order = np.argsort(-u_cnts)
        picked_labs: list[np.ndarray] = []
        for idx in order[:24]:
            cand_rgb = u_vals[idx]
            cand_lab = rgb_to_lab(cand_rgb)
            if all(float(delta_e_cie2000(cand_lab, pl)) >= 18.0 for pl in picked_labs):
                picked_labs.append(cand_lab)
                accents.append(rgb_to_hex(cand_rgb))
                if len(accents) >= 4:
                    break

    return ThemePaletteSpec(
        theme_polarity=polarity,
        canvas_primary_hex=primary_hex,
        measured_dark_ink=dark_hex,
        measured_light_ink=light_hex,
        accent_colors=accents,
        master_cluster_id=master_cluster_id,
        master_logo_bbox=master_logo_bbox,
    )

def _quick_interior_fg_mask(src_rgb: np.ndarray, src_lab: np.ndarray, ocr_lines: Sequence[dict] | None) -> np.ndarray:
    """Build foreground mask of OCR boxes + bounded interior cards/photos (leaving perimeter
    and edge-connected static master artwork unmasked for temporal median extraction)."""
    h, w = src_rgb.shape[:2]
    fg = np.zeros((h, w), dtype=bool)
    for ln in (ocr_lines or []):
        bb = ln.get('bbox') if isinstance(ln, dict) else getattr(ln, 'raw_bbox', None)
        if bb and len(bb) == 4:
            # Keep top-right header area unmasked during raw logo discovery, mask body OCR
            fg |= _box_mask(bb, h, w, pad=6)

    _, f_lab, _, scenery_guard, _ = _estimate_canvas_field_lab(src_rgb, src_lab, excluded_mask=fg)
    de_c = delta_e_cie2000(src_lab, f_lab)
    cand = (de_c >= 7.5) & (~scenery_guard)
    n_cc, lbl, stats, _ = cv2.connectedComponentsWithStats(cand.astype(np.uint8), 8)
    for cid in range(1, n_cc):
        bx, by, bw, bh, area = [int(v) for v in stats[cid]]
        if area < 120:
            continue
        touches_bottom_or_sides = (by + bh >= h - 3) or (bx <= 2 and bx + bw >= w - 3)
        interior = src_rgb[by+1:by+bh-1, bx+1:bx+bw-1]
        has_text = fg[by:by+bh, bx:bx+bw].any()
        cc_sub = lbl[by:by+bh, bx:bx+bw] == cid
        rect_bar = (bw / max(1, bh) >= 3.0 and area / max(1, bw*bh) >= .82
                    and float(cc_sub[0, :].mean()) >= .85)
        fg_in = fg[by+1:by+bh-1, bx+1:bx+bw-1]
        unm_in = interior[~fg_in] if interior.size and fg_in.shape == interior.shape[:2] else interior.reshape(-1, 3)
        flat_banner = bool(rect_bar and unm_in.size and np.max(np.std(unm_in.astype(float), axis=0)) < 18.0)
        if touches_bottom_or_sides and by >= int(0.75 * h) and not (flat_banner or (rect_bar and has_text)):
            continue
        border_count = sum((bx < 4, by < 4, bx + bw > w - 4, by + bh > h - 4))
        if bw * bh <= (0.88 if border_count < 3 else 0.72) * (w * h):
            fg[lbl == cid] = True
    return fg

def extract_deck_master_and_theme(
    image_paths: Sequence[str | Path],
    cache_dir: str | Path | None = None,
    ocr_per_page: Sequence[dict | list[dict]] | None = None,
) -> dict:
    """Cluster sibling slides by unmasked `Q_0.25(||I_i - I_j||_1) <= 5.0` (with per-channel affine
    normalization), extract temporal geometric-median `master_plate` WITHOUT any Laplacian/std cap,
    compute `static_master_mask`, cross-slide `master_logo_bbox`, and `ThemePaletteSpec`."""
    paths = [Path(p) for p in image_paths]
    n = len(paths)
    if n == 0:
        default_theme = ThemePaletteSpec()
        return {'theme': default_theme, 'clusters': {}, 'per_page': []}

    cache_root = Path(cache_dir) if cache_dir is not None else None
    if cache_root is not None:
        cache_root.mkdir(parents=True, exist_ok=True)

    imgs_rgb: list[np.ndarray] = []
    imgs_lab: list[np.ndarray] = []
    shas: list[str] = []
    ocr_lists: list[list[dict]] = []
    for i, p in enumerate(paths):
        with Image.open(p) as im:
            rgb = np.asarray(im.convert('RGB'))
        imgs_rgb.append(rgb)
        imgs_lab.append(rgb_to_lab(rgb))
        shas.append(digest(p) if p.is_file() else f'mem-{i:03d}')
        if ocr_per_page is not None and i < len(ocr_per_page) and ocr_per_page[i] is not None:
            raw_o = ocr_per_page[i]
            ocr_lists.append(list(raw_o.get('lines', [])) if isinstance(raw_o, dict) else list(raw_o))
        else:
            ocr_lists.append([])

    fg_masks = [_quick_interior_fg_mask(imgs_rgb[i], imgs_lab[i], ocr_lists[i]) for i in range(n)]

    # Downsample to <= 480px width for fast pairwise affine + Q_0.25 L1 clustering
    parent = list(range(n))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(a: int, b: int) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    small_rgb: list[np.ndarray] = []
    small_fg: list[np.ndarray] = []
    for i in range(n):
        hi, wi = imgs_rgb[i].shape[:2]
        sw = min(wi, 480)
        sh = max(8, int(round(hi * (sw / max(1.0, float(wi))))))
        small_rgb.append(cv2.resize(imgs_rgb[i], (sw, sh), interpolation=cv2.INTER_AREA))
        small_fg.append(cv2.resize(fg_masks[i].astype(np.uint8), (sw, sh), interpolation=cv2.INTER_NEAREST) > 0)

    for i in range(n):
        for j in range(i + 1, n):
            if imgs_rgb[i].shape != imgs_rgb[j].shape:
                continue
            unmasked = (~small_fg[i]) & (~small_fg[j])
            if int(unmasked.sum()) < 120:
                unmasked = np.ones(small_fg[i].shape, dtype=bool)
            gains, offsets = _fit_channel_affine(small_rgb[i], small_rgb[j], unmasked)
            j_aligned = _apply_affine(small_rgb[j], gains, offsets)
            l1_sum = np.abs(small_rgb[i].astype(np.float32) - j_aligned.astype(np.float32)).sum(axis=2)
            q25 = float(np.percentile(l1_sum[unmasked], 25))
            if q25 <= 5.0:
                _union(i, j)

    groups_map: dict[int, list[int]] = {}
    for i in range(n):
        groups_map.setdefault(_find(i), []).append(i)

    clusters_out: dict[str, dict] = {}
    per_page: list[dict] = [{} for _ in range(n)]

    for c_idx, (_, members) in enumerate(sorted(groups_map.items(), key=lambda kv: (-len(kv[1]), kv[0]))):
        cid = f'cluster-{c_idx:02d}'
        ref_i = members[0]
        h, w = imgs_rgb[ref_i].shape[:2]

        if len(members) >= 2:
            aligned_list: list[np.ndarray] = []
            inv_affines: list[tuple[np.ndarray, np.ndarray]] = []
            for m_i in members:
                if m_i == ref_i:
                    aligned_list.append(imgs_rgb[m_i])
                    inv_affines.append((np.ones(3, dtype=np.float32), np.zeros(3, dtype=np.float32)))
                else:
                    unm = (~fg_masks[ref_i]) & (~fg_masks[m_i])
                    if int(unm.sum()) < 256:
                        unm = np.ones((h, w), dtype=bool)
                    g, off = _fit_channel_affine(imgs_rgb[ref_i], imgs_rgb[m_i], unm)
                    aligned_list.append(_apply_affine(imgs_rgb[m_i], g, off))
                    inv_g = 1.0 / np.maximum(g, 1e-4)
                    inv_off = -off * inv_g
                    inv_affines.append((inv_g.astype(np.float32), inv_off.astype(np.float32)))

            stack_f32 = np.stack(aligned_list, axis=0).astype(np.float32)  # (K, H, W, 3)
            unmasked_stack = np.stack([~fg_masks[m_i] for m_i in members], axis=0)  # (K, H, W)
            k_cnt = len(members)
            min_static_agree = max(2, int(math.ceil(0.4 * k_cnt)))

            # 1. Raw cross-slide pixel agreement (catches static waves/mountains/grids; exclude foreground at every slide height!)
            raw_med = np.median(stack_f32, axis=0)
            raw_agree = np.abs(stack_f32 - raw_med[None, ...]).max(axis=-1) <= 6.5
            foreground_agree_count = raw_agree.sum(axis=0)
            raw_agree &= unmasked_stack
            raw_agree_cnt = raw_agree.sum(axis=0)

            # 2. Unmasked clean background samples (recovers background behind cards where >=2 siblings expose it)
            unm_cnt = unmasked_stack.sum(axis=0)
            masked_vals = np.where(unmasked_stack[..., None], stack_f32, np.nan)
            with np.errstate(all='ignore'), warnings.catch_warnings():
                warnings.simplefilter('ignore', RuntimeWarning)
                unm_med = np.nanmedian(masked_vals, axis=0)
                unm_mad = np.nanmedian(np.abs(masked_vals - unm_med[None, ...]), axis=0).max(axis=-1)
            unm_valid = (unm_cnt >= 2) & np.isfinite(unm_mad) & (unm_mad <= 4.5)

            use_samples = np.where(unm_valid[None, ...], unmasked_stack, raw_agree)
            master_valid_mask = unm_valid | (raw_agree_cnt >= min_static_agree)
            master_plate = _geometric_median_stack(stack_f32, use_samples, n_iter=3)

            # Fill any remaining uncovered pixels from smooth canvas field of master_plate
            if not master_valid_mask.all():
                f_rgb, _, _, _, _ = _estimate_canvas_field_lab(master_plate, excluded_mask=~master_valid_mask)
                master_plate = np.where(master_valid_mask[..., None], master_plate, np.clip(np.rint(f_rgb), 0, 255).astype(np.uint8))

            # Cross-slide invariant header brand logo detection via connected-component clustering (never quadrant min..max!)
            hdr_h = max(16, int(0.14 * h))
            master_logo_bbox = None
            master_logo_boxes = []
            ocr_mask = np.zeros((h, w), dtype=bool)
            for member in members:
                for line in ocr_lists[member]:
                    box = line.get('bbox') if isinstance(line, dict) else getattr(line, 'raw_bbox', None)
                    if box and len(box) == 4:
                        ocr_mask |= _box_mask(box, h, w, pad=6)
            non_ocr_agree = np.where(ocr_mask, 0, foreground_agree_count)
            raw_med_u8 = np.clip(np.rint(raw_med), 0, 255).astype(np.uint8)
            left_header_artifacts = np.zeros((h, w), dtype=bool)
            for hdr_x0, hdr_x1 in ((int(.62*w), w), (0, int(.28*w))):
                if hdr_x1 - hdr_x0 >= 24:
                    left_corner = hdr_x0 == 0
                    hdr_plate_lab = rgb_to_lab(np.clip(np.rint(raw_med[:hdr_h, hdr_x0:hdr_x1]), 0, 255).astype(np.uint8))
                    outer_border = hdr_plate_lab[:, :2] if left_corner else hdr_plate_lab[:, -2:]
                    bdr_h = np.concatenate([hdr_plate_lab[:2, :].reshape(-1, 3), outer_border.reshape(-1, 3)], axis=0)
                    hdr_bg_lab = np.median(bdr_h, axis=0)
                    graphic_agreement = non_ocr_agree if left_corner else foreground_agree_count
                    hdr_fg_agree = (graphic_agreement[:hdr_h, hdr_x0:hdr_x1] >= min_static_agree) & (
                        delta_e_cie2000(hdr_plate_lab, hdr_bg_lab) >= 8.5
                    )
                    if left_corner:
                        # Even tiny rejected graphics must not survive as master scenery.
                        left_header_artifacts[:hdr_h, hdr_x0:hdr_x1] = hdr_fg_agree
                    if int(hdr_fg_agree.sum()) >= 24:
                        n_lcc, _, st_lcc, _ = cv2.connectedComponentsWithStats(hdr_fg_agree.astype(np.uint8), 8)
                        lcc_boxes = [
                            [float(hdr_x0 + st_lcc[k, 0]), float(st_lcc[k, 1]), float(st_lcc[k, 2]), float(st_lcc[k, 3]), float(st_lcc[k, 4])]
                            for k in range(1, n_lcc)
                            if int(st_lcc[k, 4]) >= 12
                        ]
                        seeds = [b for b in lcc_boxes if b[0] <= int(.12*w) and b[2] >= 10 and b[3] >= 10
                                 and .35 <= b[2] / max(1.0, b[3]) <= 4.0] if left_corner else lcc_boxes
                        if seeds:
                            # Seed at the outer corner; left candidates contain only non-OCR agreement.
                            # Merge nearby components within a bounded logo width.
                            seed_cc = min(seeds, key=lambda b: (b[0] + b[2]*.5, -b[4])) if left_corner else max(seeds, key=lambda b: (b[0] + b[2]*.5, b[4]))
                            cluster = [seed_cc[:4]]
                            changed_c = True
                            while changed_c:
                                changed_c = False
                                ux0_c = min(b[0] for b in cluster)
                                uy0_c = min(b[1] for b in cluster)
                                ux1_c = max(b[0] + b[2] for b in cluster)
                                uy1_c = max(b[1] + b[3] for b in cluster)
                                for cb_c in lcc_boxes:
                                    bb4 = cb_c[:4]
                                    if bb4 in cluster:
                                        continue
                                    gx_gap = max(0.0, max(bb4[0] - ux1_c, ux0_c - (bb4[0] + bb4[2])))
                                    gy_gap = max(0.0, max(bb4[1] - uy1_c, uy0_c - (bb4[1] + bb4[3])))
                                    cand_w = max(ux1_c, bb4[0] + bb4[2]) - min(ux0_c, bb4[0])
                                    if gx_gap <= 28.0 and gy_gap <= 18.0 and cand_w <= 0.28 * w:
                                        cluster.append(bb4)
                                        changed_c = True
                            seed_logo = [
                                min(b[0] for b in cluster),
                                min(b[1] for b in cluster),
                                max(b[0] + b[2] for b in cluster) - min(b[0] for b in cluster),
                                max(b[1] + b[3] for b in cluster) - min(b[1] for b in cluster),
                            ]
                            union_boxes = ([expand_logo_bbox_cc(raw_med_u8, seed_logo)] if left_corner else
                                           [expand_logo_bbox_cc(aligned_list[idx_m], seed_logo) for idx_m in range(k_cnt)])
                            ux0 = min(b[0] for b in union_boxes)
                            uy0 = min(b[1] for b in union_boxes)
                            ux1 = max(b[0] + b[2] for b in union_boxes)
                            uy1 = max(b[1] + b[3] for b in union_boxes)
                            if (ux1 - ux0) <= 0.30 * w:
                                logo_box = _clip_box([ux0, uy0, ux1 - ux0, uy1 - uy0], w, h)
                                master_logo_boxes.append(logo_box)
                                if master_logo_bbox is None:
                                    master_logo_bbox = logo_box

            # Static master scenery mask: invariant non-OCR, non-logo pixels that carry master graphics/scenery
            master_lab = rgb_to_lab(master_plate)
            _, smooth_f_lab, _, _, _ = _estimate_canvas_field_lab(master_plate, master_lab)
            L_m = master_lab[..., 0]
            mean5_m = cv2.blur(L_m, (5, 5))
            std5_m = np.sqrt(np.maximum(cv2.blur(L_m * L_m, (5, 5)) - mean5_m * mean5_m, 0.0))
            scenic_or_textured = (delta_e_cie2000(master_lab, smooth_f_lab) >= 5.0) | (std5_m >= 2.8)
            static_master_mask = (raw_agree_cnt >= min_static_agree) & scenic_or_textured
            if left_header_artifacts.any():
                static_master_mask &= ~left_header_artifacts
                master_valid_mask &= ~left_header_artifacts
                field, _, _, _, _ = _estimate_canvas_field_lab(master_plate, excluded_mask=~master_valid_mask)
                master_plate[left_header_artifacts] = np.clip(np.rint(field[left_header_artifacts]), 0, 255).astype(np.uint8)
            for logo_box in master_logo_boxes:
                logo_mask = _box_mask(logo_box, h, w, pad=12)
                static_master_mask &= ~logo_mask
                master_valid_mask &= ~logo_mask
                field, _, _, _, _ = _estimate_canvas_field_lab(master_plate, excluded_mask=~master_valid_mask)
                master_plate[logo_mask] = np.clip(np.rint(field[logo_mask]), 0, 255).astype(np.uint8)

            plate_path_str: str | None = None
            static_path_str: str | None = None
            if cache_root is not None:
                pp = cache_root / f'master-plate-{cid}.png'
                sp = cache_root / f'static-master-mask-{cid}.png'
                Image.fromarray(master_plate).save(pp)
                Image.fromarray((static_master_mask.astype(np.uint8) * 255)).save(sp)
                plate_path_str = str(pp)
                static_path_str = str(sp)

            all_cluster_ocr = [ln for m_i in members for ln in ocr_lists[m_i]]
            c_theme = _measure_slide_theme(
                master_plate,
                master_lab,
                all_cluster_ocr,
                master_cluster_id=cid,
                master_logo_bbox=master_logo_bbox,
            )
            clusters_out[cid] = {
                'indices': members,
                'theme': c_theme,
                'master_plate': master_plate,
                'master_valid_mask': master_valid_mask,
                'static_master_mask': static_master_mask,
                'master_logo_bbox': master_logo_bbox,
                'master_plate_path': plate_path_str,
                'static_master_mask_path': static_path_str,
            }
            for local_k, m_i in enumerate(members):
                inv_g, inv_off = inv_affines[local_k]
                page_plate = _apply_affine(master_plate, inv_g, inv_off)
                p_theme = _measure_slide_theme(
                    imgs_rgb[m_i],
                    imgs_lab[m_i],
                    ocr_lists[m_i],
                    master_cluster_id=cid,
                    master_logo_bbox=master_logo_bbox,
                )
                per_page[m_i] = {
                    'source_sha256': shas[m_i],
                    'cluster_id': cid,
                    'theme': p_theme,
                    'master_plate': page_plate,
                    'master_valid_mask': master_valid_mask,
                    'static_master_mask': static_master_mask,
                    'master_logo_bbox': master_logo_bbox,
                    'master_plate_ref': plate_path_str or 'master_plate',
                    'static_master_mask_ref': static_path_str or 'static_master_mask',
                }
        else:
            m_i = members[0]
            _, _, _, scenery_guard, _ = _estimate_canvas_field_lab(imgs_rgb[m_i], imgs_lab[m_i], excluded_mask=fg_masks[m_i])
            p_theme = _measure_slide_theme(imgs_rgb[m_i], imgs_lab[m_i], ocr_lists[m_i], master_cluster_id=cid)
            static_path_str = None
            if cache_root is not None and scenery_guard.any():
                sp = cache_root / f'static-master-mask-{cid}.png'
                Image.fromarray((scenery_guard.astype(np.uint8) * 255)).save(sp)
                static_path_str = str(sp)
            clusters_out[cid] = {
                'indices': [m_i],
                'theme': p_theme,
                'master_plate': None,
                'master_valid_mask': None,
                'static_master_mask': scenery_guard if scenery_guard.any() else None,
                'master_logo_bbox': None,
                'master_plate_path': None,
                'static_master_mask_path': static_path_str,
            }
            per_page[m_i] = {
                'source_sha256': shas[m_i],
                'cluster_id': cid,
                'theme': p_theme,
                'master_plate': None,
                'master_valid_mask': None,
                'static_master_mask': scenery_guard if scenery_guard.any() else None,
                'master_logo_bbox': None,
                'master_plate_ref': None,
                'static_master_mask_ref': (static_path_str or 'static_master_mask') if scenery_guard.any() else None,
            }

    largest_cid = next(iter(clusters_out))
    return {
        'theme': clusters_out[largest_cid]['theme'],
        'clusters': clusters_out,
        'per_page': per_page,
    }

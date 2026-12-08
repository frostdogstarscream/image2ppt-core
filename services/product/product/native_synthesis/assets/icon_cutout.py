"""Zero-clip icon recovery and annular asset extraction."""
from __future__ import annotations
from ..core.color_lab import delta_e_cie2000
from ..core.color_lab import rgb_to_lab
from ..perception.canvas_field import measure_boundary_de2000
from ..contracts import NativeShapeSpec
from ..contracts import NativeSlideBlueprint
from ..contracts import VisualAssetSpec
from ..core.geometry import inter_area as _inter_area_box
from ..core.planar_fit import fit_planar_rgb, render_planar_rgb
import cv2
import math
import numpy as np
from .sphere_disc_icons import _container_inner_mask
from .alpha_unmix import _count_raw_cut_edge_px
from .sphere_disc_icons import _extract_light_disc_icon
from .sphere_disc_icons import _extract_sphere_white_icon
from .sphere_disc_icons import _is_dark_or_vivid_surface
from .alpha_unmix import _is_displaced_icon_scrap
from .sphere_disc_icons import _is_vivid_or_dark_stroke
from .alpha_unmix import _pad_transparent
from .photo_clean import _select_seed_components
from .alpha_unmix import measure_icon_cutout_quality


def _extract_icon_zero_clip(
    source_rgb: np.ndarray,
    source_lab: np.ndarray,
    va: VisualAssetSpec,
    blueprint: NativeSlideBlueprint,
    parent_of: dict[str, str],
    shape_by_id: dict[str, NativeShapeSpec],
    shape_styles: dict[str, dict],
    text_excl: np.ndarray,
    photo_boxes: list[list[float]],
    discovered_dividers: list[tuple[list[float], str | None]],
    *,
    bg_clean_rgb: np.ndarray | None = None,
    extra_cc_pad: int = 0,
    sibling_limits: dict | None = None,
) -> tuple[np.ndarray, tuple[int, int, int, int], int] | None:
    """Zero-clip icon extractor returning `(padded_rgba, final_bbox, pre_pad_raw_cut_edge_px)`."""
    h_img, w_img = source_rgb.shape[:2]
    bx, by, bw, bh = [float(v) for v in va.bbox]
    cx, cy = bx + bw * 0.5, by + bh * 0.5

    def confirmed_local_bounds(origin_x: int, origin_y: int) -> tuple[float, float, float, float] | None:
        if not (va.anchor_id or va.merge_anchor_ids):
            return None
        return (bx - origin_x - 2, by - origin_y - 2, bx + bw - origin_x + 2, by + bh - origin_y + 2)

    enclosing, parent, is_dark_parent = _resolve_cutout_parent(
        blueprint, cx, cy, parent_of, va, shape_by_id, source_rgb, source_lab, shape_styles, text_excl,
    )

    # Branch A: White icon inside saturated dark/blue circle_badge sphere (fall through to C/D if None!)
    if parent is not None and parent.role == 'circle_badge' and parent.geometry == 'ellipse' and is_dark_parent and parent.bbox[2] < 200.0:
        res_sph = _extract_sphere_white_icon(source_rgb, parent, w_img, h_img)
        if res_sph is not None and not _is_displaced_icon_scrap(res_sph[1], va.bbox):
            rgba, box, raw_cut = res_sph
            rgba, box = _pad_transparent(rgba, box, (w_img, h_img), text_excl=text_excl)
            return rgba, box, raw_cut

    va_box, matched_pb = _match_photo_icon_region(bx, by, bw, bh, photo_boxes, cx, cy, parent)
    result = _extract_photo_backed_icon(
        matched_pb, bx, extra_cc_pad, by, w_img, bw, h_img, bh, source_rgb, text_excl, cx, cy,
    )
    if result is not None:
        return result

    # Branch C: Icon inside dark/blue banner / header_pill / oval / subcard
    result = _extract_dark_parent_icon(
        parent, is_dark_parent, bx, extra_cc_pad, by, w_img, bw, h_img, bh, blueprint, parent_of,
        source_lab, text_excl, shape_styles, source_rgb, discovered_dividers, cx, cy,
        confirmed_local_bounds,
    )
    if result is not None:
        return result

    # Branch D: Colored/dark/light icon on card, subcard, dropdown_box, or pad
    if parent is None or parent.geometry != 'ellipse':
        disc = _extract_light_disc_icon(source_rgb, source_lab, va_box, text_excl)
        if disc is not None:
            return disc
    card_parent = next((s for s in enclosing if s.bbox[2] * s.bbox[3] >= 9000.0 and s.role != 'outer_group_frame'), parent)
    last_branch_d_cut = False

    def _run_branch_d(extra_pad: int = 0) -> tuple[np.ndarray, tuple[int, int, int, int], int] | None:
        nonlocal last_branch_d_cut
        last_branch_d_cut = False
        ex0 = max(0, int(math.floor(bx)) - 38 - extra_pad)
        ey0 = max(0, int(math.floor(by)) - 38 - extra_pad)
        ex1 = min(w_img, int(math.ceil(bx + bw)) + 44 + extra_pad)
        ey1 = min(h_img, int(math.ceil(by + bh)) + 44 + extra_pad)
        sib_left_limit: int | None = None
        has_vivid_rim = False
        has_real_card_border = False

        ey0, ey1, ex1, has_real_card_border, has_vivid_rim, ex0 = _constrain_icon_search_to_card(
            card_parent, blueprint, parent_of, parent, bx, bw, cy, sib_left_limit, ey0, ey1, ex1,
            photo_boxes, shape_styles, has_real_card_border, source_lab, text_excl, has_vivid_rim, w_img,
            h_img, source_rgb, ex0, extra_pad, by, cx,
        )

        if ex1 <= ex0 + 4 or ey1 <= ey0 + 4:
            ex0, ey0 = max(0, int(round(bx))), max(0, int(round(by)))
            ex1, ey1 = min(w_img, int(round(bx + bw))), min(h_img, int(round(by + bh)))
        if sibling_limits:
            ex0 = max(ex0, math.ceil(sibling_limits.get('left_limit_x', ex0)))
            ey0 = max(ey0, math.ceil(sibling_limits.get('top_limit_y', ey0)))
            ex1 = min(ex1, math.floor(sibling_limits.get('right_limit_x', ex1)))
            ey1 = min(ey1, math.floor(sibling_limits.get('bottom_limit_y', ey1)))
        if ex1 <= ex0 + 2 or ey1 <= ey0 + 2:
            return None

        sub = source_rgb[ey0:ey1, ex0:ex1].astype(np.float32)
        sub_lab = source_lab[ey0:ey1, ex0:ex1]
        t_sub = text_excl[ey0:ey1, ex0:ex1].copy()
        inner_d: np.ndarray | None = None

        # Keep `inner_d` capsule-arc mask active even when `extra_pad > 0` for dropdowns/pills/vivid-rim containers (fixes P08!)
        inner_d, t_sub = _mask_icon_search_obstacles(
            card_parent, has_vivid_rim, extra_pad, has_real_card_border, shape_styles, inner_d, ex0, ey0,
            ex1, ey1, t_sub, photo_boxes, va_box, bw, bh, enclosing, blueprint, parent, parent_of, bx,
        )

        valid_px = sub[~t_sub]
        valid_lab = sub_lab[~t_sub]
        if len(valid_px) < 16:
            valid_px = sub.reshape(-1, 3)
            valid_lab = sub_lab.reshape(-1, 3)

        # Polarity-agnostic background mode (works on both light cards and dark `#01264E` cyber panels!)
        q_rgb = (valid_px.astype(np.int32) // 8) * 8 + 4
        u_vals, u_cnts = np.unique(q_rgb, axis=0, return_counts=True)
        mode_rgb = u_vals[u_cnts.argmax()].astype(np.float32)
        inliers_bg = np.linalg.norm(valid_px - mode_rgb, axis=1) <= 20.0
        bg_med = np.median(valid_px[inliers_bg], axis=0) if int(inliers_bg.sum()) >= 8 else np.median(valid_px, axis=0)
        bg_med_lab = rgb_to_lab(bg_med)

        dist = np.linalg.norm(sub - bg_med, axis=2)
        de_bg = delta_e_cie2000(sub_lab, bg_med_lab)
        sat_lift = np.abs((sub.max(axis=2) - sub.min(axis=2)) - float(bg_med.max() - bg_med.min()))
        resp = np.maximum(np.maximum(dist, sat_lift * 1.15), de_bg * 2.2)

        max_r = float(resp[~t_sub].max()) if (~t_sub).any() else float(resp.max())
        thr_hi = max(30.0, min(115.0, max_r * 0.42))
        thr_lo = max(22.0, thr_hi * 0.54)
        strong = (resp >= thr_hi) & (~t_sub)
        weak = (resp >= thr_lo) & (~t_sub)
        if not strong.any():
            return None

        min_strong_px = 2 if max(bw, bh) < 24.0 else 4
        n_w, w_labs, w_stats, _ = cv2.connectedComponentsWithStats(weak.astype(np.uint8), 8)
        sub_h, sub_w = weak.shape
        cand_fg = np.zeros_like(weak)
        for k in range(1, n_w):
            xc, yc, wc, hc, ac = [int(v) for v in w_stats[k]]
            if ac < 6:
                continue
            comp = (w_labs == k)
            if int((comp & strong).sum()) < min_strong_px:
                continue
            touches_rim = (xc == 0 or yc == 0 or (xc + wc) >= sub_w or (yc + hc) >= sub_h)
            if touches_rim and ((wc >= 0.58 * sub_w and hc <= 6) or (hc >= 0.58 * sub_h and wc <= 6)):
                continue
            if extra_pad > 0 and touches_rim and hc >= 0.58 * sub_h and (float(ac) / float(max(1, wc * hc))) < 0.28:
                continue
            cand_fg |= comp
        if not cand_fg.any():
            return None

        seed_lx, seed_ly = cx - ex0, cy - ey0
        ys_s, xs_s = np.nonzero(strong & cand_fg)
        if len(xs_s):
            mx_s, my_s = float(np.median(xs_s)), float(np.median(ys_s))
            if math.hypot(mx_s - seed_lx, my_s - seed_ly) <= 46.0:
                seed_lx, seed_ly = mx_s, my_s
        kept = _select_seed_components(cand_fg, (seed_lx, seed_ly), max_gap=18.0, min_area=5,
                                       confirmed_box=confirmed_local_bounds(ex0, ey0))
        if not kept.any():
            return None

        cut_ring_mask: np.ndarray | None = None
        if inner_d is not None and inner_d.any():
            cut_ring_mask = cv2.dilate((~inner_d).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
            if extra_pad == 0 and (int((kept & cut_ring_mask).sum()) >= 4 or (ex0 > 0 and kept[:, :2].any())):
                last_branch_d_cut = True
        elif extra_pad == 0 and (kept[0, :].any() or kept[-1, :].any() or kept[:, 0].any() or kept[:, -1].any()):
            last_branch_d_cut = True

        ys, xs = np.nonzero(kept)
        kx0 = max(0, int(xs.min()) - 4)
        ky0 = max(0, int(ys.min()) - 4)
        kx1 = min(ex1 - ex0, int(xs.max()) + 5)
        ky1 = min(ey1 - ey0, int(ys.max()) + 5)
        crop_fg = source_rgb[ey0 + ky0:ey0 + ky1, ex0 + kx0:ex0 + kx1].astype(np.float32)
        r_crop = resp[ky0:ky1, kx0:kx1]
        kept_crop = kept[ky0:ky1, kx0:kx1]
        core_k = cv2.erode(kept_crop.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0

        a_resp = np.clip((r_crop - thr_lo * 0.72) / max(14.0, thr_hi - thr_lo * 0.72), 0.0, 1.0)
        dil_k = cv2.dilate(kept_crop.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        a_resp[~dil_k] = 0.0
        a_resp[a_resp < 0.06] = 0.0
        a_resp[core_k] = 1.0

        # Boundary-only AA unmixing; solid core retains exact source RGB
        a_safe = np.maximum(a_resp, 0.16)[..., None]
        unmixed = (crop_fg - (1.0 - a_resp[..., None]) * bg_med) / a_safe
        rgb_out = np.where(
            core_k[..., None],
            crop_fg,
            np.where(a_resp[..., None] > 0.02, np.clip(np.rint(unmixed), 0, 255), crop_fg),
        ).astype(np.uint8)
        raw_rgba = np.dstack([rgb_out, np.clip(np.rint(a_resp * 255.0), 0, 255).astype(np.uint8)])

        # Measure raw_cut_edge_px on the full branch window BEFORE _pad_transparent!
        full_raw_a = np.zeros((ey1 - ey0, ex1 - ex0), dtype=np.uint8)
        full_raw_a[ky0:ky1, kx0:kx1] = raw_rgba[..., 3]
        raw_full_rgba = np.dstack([source_rgb[ey0:ey1, ex0:ex1], full_raw_a])
        raw_cut = _count_raw_cut_edge_px(raw_full_rgba, alpha_thr=24)

        padded_rgba, final_box = _pad_transparent(
            raw_rgba, (ex0 + kx0, ey0 + ky0, kx1 - kx0, ky1 - ky0), (w_img, h_img), text_excl=text_excl
        )
        if _is_displaced_icon_scrap(final_box, va_box):
            return None
        return padded_rgba, final_box, raw_cut

    res0 = _run_branch_d(extra_pad=extra_cc_pad)
    if res0 is None:
        return None
    was_cut0 = last_branch_d_cut
    q0 = measure_icon_cutout_quality(res0[0], res0[1], source_rgb)
    if was_cut0 or res0[2] > 0 or q0['border_clipped'] or q0['recon_mae'] > 24.0:
        res1 = _run_branch_d(extra_pad=max(16, extra_cc_pad + 16))
        if res1 is not None:
            q1 = measure_icon_cutout_quality(res1[0], res1[1], source_rgb)
            if (
                (res1[2] == 0 and not q1['border_clipped'] and (was_cut0 or res0[2] > 0 or q0['border_clipped']))
                or (res1[2] <= res0[2] and not q1['border_clipped'] and q1['recon_mae'] < q0['recon_mae'])
            ):
                return res1
    return res0


from ..core.suppression import _is_text_in_asset_cavity


def _annular_cutout(source_rgb, bbox, text_boxes):
    """Retain ring and interior emblems; remove only known text and cavity background."""
    x, y, w, h = map(round, bbox)
    if min(w, h) < 130 or not 0.70 <= w / h <= 1.42:
        return None
    inside = [
        b for b in text_boxes
        if len(b) == 4 and b[2] <= .88*w and b[3] <= .55*h
        and _is_text_in_asset_cavity(b, bbox)
    ]
    if not inside:
        return None
    crop = source_rgb[y:y+h, x:x+w].copy()
    if crop.shape[:2] != (h, w):
        return None
    border = np.concatenate((crop[0], crop[-1], crop[:, 0], crop[:, -1]))
    background = np.median(border, axis=0)
    distance = delta_e_cie2000(rgb_to_lab(crop), rgb_to_lab(np.broadcast_to(background, crop.shape)))
    yy, xx = np.mgrid[:h, :w]
    radius = np.hypot((xx-w/2)/(w/2), (yy-h/2)/(h/2))
    annulus = (radius >= .70) & (radius <= .98)
    cavity = radius < .66
    # Reject solid badges and photographs: a ring needs both substantial colored rim
    # and an interior dominated by the same background seen outside it.
    if np.mean(distance[annulus] >= 9.5) < .28 or np.mean(distance[cavity] < 9.5) < .55:
        return None
    rgba = np.dstack((crop, np.where(distance < 9.5, 0, 255).astype(np.uint8)))
    for tx, ty, tw, th in inside:
        left, top = max(0, int(tx-x)), max(0, int(ty-y))
        right, bottom = min(w, int(np.ceil(tx+tw-x))), min(h, int(np.ceil(ty+th-y)))
        # Only non-background ink within known editable text bounds is erased.
        ink = distance[top:bottom, left:right] >= 9.5
        rgba[top:bottom, left:right][ink] = 0
    return rgba


def _extract_photo_backed_icon(
    matched_pb, bx, extra_cc_pad, by, w_img, bw, h_img, bh, source_rgb, text_excl, cx, cy,
):
    if matched_pb is not None:
        px0_b, py0_b, pw_b, ph_b = matched_pb
        ex0 = max(0, int(math.floor(px0_b)) + 3, int(math.floor(bx)) - 22 - extra_cc_pad)
        ey0 = max(0, int(math.floor(py0_b)) + 3, int(math.floor(by)) - 22 - extra_cc_pad)
        ex1 = min(w_img, int(math.ceil(px0_b + pw_b)) - 3, int(math.ceil(bx + bw)) + 24 + extra_cc_pad)
        ey1 = min(h_img, int(math.ceil(py0_b + ph_b)) - 3, int(math.ceil(by + bh)) + 24 + extra_cc_pad)
        if ex1 > ex0 + 6 and ey1 > ey0 + 6:
            sub = source_rgb[ey0:ey1, ex0:ex1].astype(np.float32)
            t_sub = text_excl[ey0:ey1, ex0:ex1].copy()
            sh_b, sw_b = sub.shape[:2]
            if ex0 <= int(px0_b) + 12 and ey0 <= int(py0_b) + 12:
                yy_c, xx_c = np.ogrid[:sh_b, :sw_b]
                t_sub |= ((yy_c + xx_c) < 6)
            max_c = sub.max(axis=2)
            min_c = sub.min(axis=2)
            core = (min_c >= 200.0) & ((max_c - min_c) <= 42.0) & (~t_sub)
            kept = _select_seed_components(core, (cx - ex0, cy - ey0), max_gap=18.0, min_area=12)
            if int(kept.sum()) >= 12:
                ys_k, xs_k = np.nonzero(kept)
                kw = int(xs_k.max() - xs_k.min()) + 1
                kh = int(ys_k.max() - ys_k.min()) + 1
                ar = kw / float(max(1, kh))
                if 0.42 <= ar <= 2.3 and max(kw, kh) <= 68:
                    dil = cv2.dilate(kept.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
                    alpha = np.clip((min_c - 165.0) / 75.0, 0.0, 1.0)
                    alpha[~dil] = 0.0
                    rgb_w = np.full((ey1 - ey0, ex1 - ex0, 3), 255, dtype=np.uint8)
                    raw_rgba = np.dstack([rgb_w, np.clip(np.rint(alpha * 255.0), 0, 255).astype(np.uint8)])
                    raw_cut = _count_raw_cut_edge_px(raw_rgba, alpha_thr=24)
                    padded, fbox = _pad_transparent(
                        raw_rgba, (ex0, ey0, ex1 - ex0, ey1 - ey0), (w_img, h_img), text_excl=text_excl
                    )
                    return padded, fbox, raw_cut


def _extract_dark_parent_icon(
    parent, is_dark_parent, bx, extra_cc_pad, by, w_img, bw, h_img, bh, blueprint, parent_of,
    source_lab, text_excl, shape_styles, source_rgb, discovered_dividers, cx, cy,
    confirmed_local_bounds,
):
    if parent is not None and is_dark_parent:
        pb = parent.bbox
        ex0 = max(0, int(pb[0]) + 1, int(math.floor(bx)) - 38 - extra_cc_pad)
        ey0 = max(0, int(pb[1]) + 1, int(math.floor(by)) - 30 - extra_cc_pad)
        ex1 = min(w_img, int(pb[0] + pb[2]) - 1, int(math.ceil(bx + bw)) + 52 + extra_cc_pad)
        ey1 = min(h_img, int(pb[1] + pb[3]) - 1, int(math.ceil(by + bh)) + 30 + extra_cc_pad)
        sib_texts = [
            t for t in blueprint.text_blocks
            if parent_of.get(t.id) == parent.id and t.bbox[0] >= bx + bw * 0.70
        ]
        if sib_texts:
            ex1 = min(ex1, int(min(t.bbox[0] for t in sib_texts)) - 3)
        if ex1 > ex0 + 8 and ey1 > ey0 + 8:
            sub_lab = source_lab[ey0:ey1, ex0:ex1]
            t_sub = text_excl[ey0:ey1, ex0:ex1]
            parent_inner = _container_inner_mask(
                parent, ex0, ey0, ex1 - ex0, ey1 - ey0, inset_px=2,
                corner_radius_px=shape_styles.get(parent.id, {}).get('corner_radius_px'),
            )
            inner_c = parent_inner if parent_inner.any() else np.ones((ey1 - ey0, ex1 - ex0), dtype=bool)
            in_non_txt = inner_c & (~t_sub)
            sub = source_rgb[ey0:ey1, ex0:ex1].astype(np.float32)
            sh_c, sw_c = sub.shape[:2]
            non_white_bg = in_non_txt & (~((sub.min(axis=2) >= 175.0) & ((sub.max(axis=2) - sub.min(axis=2)) <= 55.0)))
            if int(non_white_bg.sum()) >= 16:
                p78_L = float(np.percentile(sub_lab[non_white_bg][:, 0], 78))
                bg_fit_m = non_white_bg & (sub_lab[..., 0] <= max(66.0, p78_L))
                if int(bg_fit_m.sum()) < 12:
                    bg_fit_m = non_white_bg
                coefficients, _, _ = fit_planar_rgb(sub, bg_fit_m, require_full_rank=False)
                bg_plane_c = render_planar_rgb(coefficients, sub.shape[:2]).astype(np.float32)
                bg_lab_c = rgb_to_lab(bg_plane_c)
                parent_med_lab = np.median(bg_lab_c[bg_fit_m], axis=0)
            else:
                p_pts = sub_lab[in_non_txt] if int(in_non_txt.sum()) >= 12 else sub_lab.reshape(-1, 3)
                dark_q = p_pts[p_pts[:, 0] <= np.percentile(p_pts[:, 0], 45)]
                parent_med_lab = np.median(dark_q if len(dark_q) >= 6 else p_pts, axis=0)
                bg_lab_c = np.broadcast_to(parent_med_lab, (sh_c, sw_c, 3)).copy()

            de_from_parent = delta_e_cie2000(sub_lab, bg_lab_c)
            L_lift_c = sub_lab[..., 0] - bg_lab_c[..., 0]
            white_fg = inner_c & (~t_sub) & (L_lift_c >= 16.0) & (de_from_parent >= 14.0) & (sub_lab[..., 0] >= 68.0)

            # Detect closed enclosing contours so enclosed strokes (like 'I' inside P05 '[AI]' hexagon)
            # are NEVER stripped out as standalone `discovered_dividers`!
            contours_c, hier_c = cv2.findContours(white_fg.astype(np.uint8), cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
            enclosing_rects: list[tuple[int, int, int, int]] = []
            if hier_c is not None:
                for idx_cnt, cnt in enumerate(contours_c):
                    if int(hier_c[0][idx_cnt][2]) != -1:  # has child hole/interior
                        rx_c, ry_c, rw_c, rh_c = cv2.boundingRect(cnt)
                        if rw_c >= 14 and rh_c >= 14:
                            enclosing_rects.append((rx_c, ry_c, rw_c, rh_c))

            nlab, labs, stats, _ = cv2.connectedComponentsWithStats(white_fg.astype(np.uint8), 8)
            all_cc_boxes: list[tuple[int, int, int, int, int, int]] = []
            for k in range(1, nlab):
                xk, yk, wk, hk, ak = [int(stats[k, j]) for j in range(5)]
                if ak < 8:
                    continue
                # Reject exterior slide sky / container rim slabs leaking at the window edges (`P05 sh_top_oval`),
                # while NEVER discarding compact enclosed discs inside header_pill/subcard (`P07` 42px disc in 47px pill)!
                edge_cnt_k = int(xk <= 1) + int(yk <= 1) + int(xk + wk >= sw_c - 1) + int(yk + hk >= sh_c - 1)
                is_compact_disc = (0.65 <= (wk / max(1.0, float(hk))) <= 1.45) and wk <= int(0.68 * sw_c) and hk <= int(0.94 * sh_c)
                is_sky_slab = (
                    (edge_cnt_k >= 2 and not is_compact_disc)
                    or ((yk <= 1 or yk + hk >= sh_c - 1) and wk >= int(0.72 * sw_c))
                    or ((xk <= 1 or xk + wk >= sw_c - 1) and hk >= int(0.72 * sh_c))
                )
                if is_sky_slab:
                    continue
                all_cc_boxes.append((k, xk, yk, wk, hk, ak))
            # Primary icon horizontal span near seed `(cx - ex0, cy - ey0)`
            icon_seed_x1 = (bx + bw) - ex0
            for _, xk, yk, wk, hk, ak in all_cc_boxes:
                if wk > 6 and abs((xk + 0.5 * wk) - (cx - ex0)) <= max(28.0, bw * 0.85):
                    icon_seed_x1 = max(icon_seed_x1, float(xk + wk))

            clean_fg = np.zeros_like(white_fg)
            for k, xc, yc, wc, hc, _ in all_cc_boxes:
                if wc <= 6 and hc >= 24:
                    # Ban `discovered_dividers` inside any enclosing contour or inside the icon's own x-span!
                    inside_enclosing = any(
                        rx_e - 1 <= xc and xc + wc <= rx_e + rw_e + 1 and ry_e - 1 <= yc and yc + hc <= ry_e + rh_e + 1
                        for rx_e, ry_e, rw_e, rh_e in enclosing_rects
                    ) or any(
                        ok != k and o_w > wc + 6 and ox - 1 <= xc and xc + wc <= ox + o_w + 1 and oy - 2 <= yc and yc + hc <= oy + o_h + 2
                        for ok, ox, oy, o_w, o_h, _ in all_cc_boxes
                    )
                    near_icon_glyph = (xc < icon_seed_x1 + 5.0)
                    if not inside_enclosing and not near_icon_glyph:
                        discovered_dividers.append(([float(ex0 + xc + wc * 0.5), float(ey0 + yc), 1.5, float(hc)], parent.id))
                        continue
                clean_fg |= (labs == k)

            kept = _select_seed_components(clean_fg, (cx - ex0, cy - ey0), max_gap=12.0, min_area=8,
                                           confirmed_box=confirmed_local_bounds(ex0, ey0))
            if kept.any():
                # Check whether `kept` is a solid white disc pad enclosing a colored inner glyph (`P07` 11 pills / `va_comp_ic`),
                # vs a 2-4px hollow white outline icon (`P05 [AI]`, `P08 v_icon_target`, `P09 va_icon_header_2`)!
                closed_k = cv2.morphologyEx(kept.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)) > 0
                inv_k = (~closed_k).astype(np.uint8)
                pad_k = np.pad(inv_k, 1, constant_values=1)
                cv2.floodFill(pad_k, None, (0, 0), 2)
                encl_hole = (pad_k[1:-1, 1:-1] == 1) & (~t_sub)
                hole_area = int(encl_hole.sum())
                white_area = int(kept.sum())
                is_comp_disc = False
                if hole_area >= 14 and white_area >= 48:
                    disc_sil = closed_k | encl_hole
                    ys_d, xs_d = np.nonzero(disc_sil)
                    dw_d = int(xs_d.max() - xs_d.min()) + 1
                    dh_d = int(ys_d.max() - ys_d.min()) + 1
                    eroded_7 = int((cv2.erode(kept.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0).sum())
                    outer_ring_d = disc_sil & (~(cv2.erode(disc_sil.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0))
                    ring_white_frac = float((outer_ring_d & kept).sum()) / float(max(1, int(outer_ring_d.sum())))
                    cnts_d, _ = cv2.findContours(disc_sil.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    solidity_d = 0.0
                    if cnts_d:
                        mc_d = max(cnts_d, key=cv2.contourArea)
                        ha_d = float(cv2.contourArea(cv2.convexHull(mc_d)))
                        if ha_d > 1.0:
                            solidity_d = float(cv2.contourArea(mc_d)) / ha_d
                    disc_med_l = np.median(sub_lab[kept], axis=0)
                    hole_contrast_px = int((delta_e_cie2000(sub_lab[encl_hole], disc_med_l) >= 16.0).sum())
                    if (
                        hole_contrast_px >= 12
                        and 0.72 <= (dw_d / float(max(1, dh_d))) <= 1.38
                        and solidity_d >= 0.86
                        and ring_white_frac >= 0.82
                        and eroded_7 >= max(24, int(0.16 * white_area))
                    ):
                        is_comp_disc = True

                if is_comp_disc:
                    # Solid-core composite disc RGBA bounded strictly to `disc_sil` (zero parent banner bleed!)
                    disc_sil = closed_k | encl_hole
                    core_d = cv2.erode(disc_sil.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
                    dil_d = cv2.dilate(disc_sil.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
                    aa_d = dil_d & (~core_d) & inner_c & (~t_sub)
                    bg_L = float(parent_med_lab[0])
                    alpha_d = np.zeros((ey1 - ey0, ex1 - ex0), dtype=np.float32)
                    alpha_d[core_d] = 1.0
                    if aa_d.any():
                        a_ring = np.clip((sub_lab[..., 0] - (bg_L + 6.0)) / max(16.0, 92.0 - (bg_L + 6.0)), 0.0, 1.0)
                        a_ring = np.where(disc_sil, np.maximum(a_ring, 0.75), a_ring)
                        alpha_d[aa_d] = np.where(a_ring[aa_d] >= 0.06, a_ring[aa_d], 0.0)
                    bg_mask_d = inner_c & (~dil_d) & (~t_sub)
                    bg_rgb_med = np.median(sub[bg_mask_d], axis=0) if int(bg_mask_d.sum()) >= 8 else np.median(sub.reshape(-1, 3), axis=0)
                    rgb_d = np.clip(np.rint(sub), 0, 255).astype(np.uint8)
                    unmix_d = (alpha_d >= 0.06) & (alpha_d <= 0.96) & (~core_d)
                    if unmix_d.any():
                        a_s = np.maximum(alpha_d[unmix_d], 0.20)[:, None]
                        unm = (sub[unmix_d] - (1.0 - alpha_d[unmix_d])[:, None] * bg_rgb_med[None, :]) / a_s
                        rgb_d[unmix_d] = np.clip(np.rint(unm), 0, 255).astype(np.uint8)
                    raw_rgba = np.dstack([rgb_d, np.clip(np.rint(alpha_d * 255.0), 0, 255).astype(np.uint8)])
                    raw_cut = _count_raw_cut_edge_px(raw_rgba, alpha_thr=24)
                    padded, fbox = _pad_transparent(
                        raw_rgba, (ex0, ey0, ex1 - ex0, ey1 - ey0), (w_img, h_img), pad_px=2, text_excl=text_excl
                    )
                    return padded, fbox, raw_cut

                dil = cv2.dilate(kept.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
                bg_L_map = bg_lab_c[..., 0]
                alpha = np.clip((sub_lab[..., 0] - (bg_L_map + 8.0)) / np.maximum(18.0, 92.0 - (bg_L_map + 8.0)), 0.0, 1.0)
                alpha[~dil] = 0.0
                alpha[alpha < 0.06] = 0.0
                # Preserve actual light/tinted RGB if non-white, or pure white for crisp white glyphs
                fg_rgb_med = np.median(sub[kept], axis=0)
                if float(fg_rgb_med.min()) >= 215.0 and float(fg_rgb_med.max() - fg_rgb_med.min()) <= 28.0:
                    rgb_c = np.full((ey1 - ey0, ex1 - ex0, 3), 255, dtype=np.uint8)
                else:
                    rgb_c = np.clip(np.rint(sub), 0, 255).astype(np.uint8)
                    alpha[kept] = 1.0
                raw_rgba = np.dstack([rgb_c, np.clip(np.rint(alpha * 255.0), 0, 255).astype(np.uint8)])
                raw_cut = _count_raw_cut_edge_px(raw_rgba, alpha_thr=24)
                padded, fbox = _pad_transparent(
                    raw_rgba, (ex0, ey0, ex1 - ex0, ey1 - ey0), (w_img, h_img), text_excl=text_excl
                )
                return padded, fbox, raw_cut


def _constrain_icon_search_to_card(
    card_parent, blueprint, parent_of, parent, bx, bw, cy, sib_left_limit, ey0, ey1, ex1,
    photo_boxes, shape_styles, has_real_card_border, source_lab, text_excl, has_vivid_rim, w_img,
    h_img, source_rgb, ex0, extra_pad, by, cx,
):
    if card_parent is not None:
        cpb = card_parent.bbox
        sib_titles = [
            t for t in blueprint.text_blocks
            if (parent_of.get(t.id) == card_parent.id or (parent is not None and parent_of.get(t.id) == parent.id))
            and t.bbox[0] >= bx + bw * 0.85
        ]
        if sib_titles:
            st = min(sib_titles, key=lambda t: abs((t.bbox[1] + t.bbox[3] * 0.5) - cy))
            sib_left_limit = int(st.bbox[0]) - 4
            ey0 = min(ey0, max(int(cpb[1]) + 2, int(st.bbox[1]) - 18))
            ey1 = max(ey1, min(int(cpb[1] + cpb[3]) - 2, int(st.bbox[1] + st.bbox[3]) + 18))
            ex1 = min(sib_left_limit, max(ex1, sib_left_limit))

        cpb_cx = cpb[0] + cpb[2] * 0.5
        cpb_cy = cpb[1] + cpb[3] * 0.5
        in_photo_overlay = (
            card_parent.role != 'outer_group_frame'
            and any(
                pb[0] <= cpb_cx <= pb[0] + pb[2]
                and pb[1] <= cpb_cy <= pb[1] + pb[3]
                and (cpb[2] * cpb[3]) < (pb[2] * pb[3])
                for pb in photo_boxes
            )
        )
        cp_line = shape_styles.get(card_parent.id, {}).get('line') or {}
        has_stroked_line = _is_vivid_or_dark_stroke(cp_line, card_parent)
        has_real_card_border = has_stroked_line or measure_boundary_de2000(source_lab, cpb, text_excl) >= 7.5

        if cpb[3] <= 80.0:
            has_vivid_rim = bool(
                in_photo_overlay
                or card_parent.role in ('header_pill', 'banner', 'dropdown_box')
                or has_stroked_line
            )
            if not has_vivid_rim:
                cx0 = max(0, int(math.floor(cpb[0])))
                cy0 = max(0, int(math.floor(cpb[1])))
                cx1 = min(w_img, int(math.ceil(cpb[0] + cpb[2])))
                cy1 = min(h_img, int(math.ceil(cpb[1] + cpb[3])))
                rx0 = min(cx1 - 4, max(cx0, int(math.ceil(bx + bw)) + 6))
                if cy1 > cy0 + 8 and cx1 > rx0 + 4:
                    rim_strips = [
                        source_rgb[cy0:min(cy1, cy0 + 4), rx0:cx1],
                        source_rgb[max(cy0, cy1 - 4):cy1, rx0:cx1],
                    ]
                    rim_px = np.concatenate([s.reshape(-1, 3) for s in rim_strips if s.size > 0], axis=0).astype(np.float32)
                    if len(rim_px) > 0:
                        ring_sat = float(np.percentile(rim_px.max(axis=1) - rim_px.min(axis=1), 85))
                        ring_lum = float(np.percentile(rim_px.mean(axis=1), 15))
                        has_vivid_rim = (ring_sat >= 65.0 and ring_lum <= 205.0)
            if has_vivid_rim or in_photo_overlay:
                ex0 = max(ex0, int(cpb[0]) + (3 if extra_pad == 0 else 2))
            else:
                ex0 = max(0, int(cpb[0]) - 16 - extra_pad, int(math.floor(bx)) - 28 - extra_pad)
            ey0 = max(0, int(cpb[1]) + 2, int(math.floor(by)) - 22 - extra_pad)
            ey1 = min(ey1, int(cpb[1] + cpb[3]) - 2 + min(2, extra_pad))
            if card_parent.role == 'dropdown_box' and cx >= cpb[0] + cpb[2] * 0.65:
                ex0 = max(ex0, int(math.floor(bx)) - 8)
                ey0 = max(ey0, int(cpb[1]) + 4)
                ey1 = min(ey1, int(cpb[1] + cpb[3]) - 4)
        else:
            # Allow extra_pad > 0 to reach leftward past synthetic split-card walls (fixes P04 `icon_right_2` dot clip!)
            if extra_pad == 0 or has_real_card_border:
                ex0 = max(ex0, int(cpb[0]) + 3 - min(3, extra_pad))
            else:
                ex0 = max(0, int(cpb[0]) - extra_pad, ex0)
            ey0 = max(ey0, int(cpb[1]) + 5 - min(5, extra_pad))
            ey1 = min(ey1, int(cpb[1] + cpb[3]) - 5 + min(5, extra_pad))
        ex1 = min(ex1, int(cpb[0] + cpb[2]) - 5 + min(5, extra_pad))
        if sib_left_limit is not None:
            ex1 = min(ex1, sib_left_limit)
        if card_parent.role == 'dropdown_box' and cx >= cpb[0] + cpb[2] * 0.65:
            ex1 = min(ex1, int(math.ceil(bx + bw)) + 8, int(cpb[0] + cpb[2]) - 14)
    return ey0, ey1, ex1, has_real_card_border, has_vivid_rim, ex0


def _mask_icon_search_obstacles(
    card_parent, has_vivid_rim, extra_pad, has_real_card_border, shape_styles, inner_d, ex0, ey0,
    ex1, ey1, t_sub, photo_boxes, va_box, bw, bh, enclosing, blueprint, parent, parent_of, bx,
):
    if card_parent is not None and card_parent.role != 'outer_group_frame':
        cpb = card_parent.bbox
        use_inner_d = (
            has_vivid_rim
            or card_parent.role in ('dropdown_box', 'header_pill', 'banner')
            or (cpb[3] > 80.0 and (extra_pad == 0 or has_real_card_border))
        )
        if use_inner_d:
            cr_cp = shape_styles.get(card_parent.id, {}).get('corner_radius_px')
            if card_parent.bbox[3] <= 64.0 and (has_vivid_rim or card_parent.role in ('dropdown_box', 'header_pill', 'banner')):
                cr_cp = max(float(cr_cp or 0.0), card_parent.bbox[3] * 0.5)
            inner_d = _container_inner_mask(
                card_parent, ex0, ey0, ex1 - ex0, ey1 - ey0, inset_px=3,
                corner_radius_px=cr_cp,
            )
            if inner_d.any():
                t_sub |= (~inner_d)

    for pb in photo_boxes:
        if (
            card_parent is not None
            and card_parent.role != 'outer_group_frame'
            and (
                (card_parent.bbox[2] * card_parent.bbox[3]) < (pb[2] * pb[3])
                or _inter_area_box(va_box, pb) >= 0.15 * max(1.0, bw * bh)
            )
        ):
            continue
        px0_m = max(ex0, int(math.floor(pb[0])))
        py0_m = max(ey0, int(math.floor(pb[1])))
        px1_m = min(ex1, int(math.ceil(pb[0] + pb[2])))
        py1_m = min(ey1, int(math.ceil(pb[1] + pb[3])))
        if px1_m > px0_m and py1_m > py0_m:
            t_sub[py0_m - ey0:py1_m - ey0, px0_m - ex0:px1_m - ex0] = True

    enclosing_ids = {s.id for s in enclosing}
    for sh in blueprint.shapes:
        is_badge_sib = (
            sh.role in ('header_pill', 'banner', 'section_tag', 'circle_badge')
            and sh.id not in enclosing_ids
            and (parent is None or sh.id != parent.id)
        )
        is_card_sib = sh.role in ('card', 'subcard') and sh.id not in enclosing_ids and (card_parent is None or sh.id != card_parent.id)
        if not (is_badge_sib or is_card_sib):
            continue
        pad_sh = 6 if is_badge_sib else 2
        sx0 = max(ex0, int(math.floor(sh.bbox[0])) - pad_sh)
        sy0 = max(ey0, int(math.floor(sh.bbox[1])) - pad_sh)
        sx1 = min(ex1, int(math.ceil(sh.bbox[0] + sh.bbox[2])) + pad_sh)
        sy1 = min(ey1, int(math.ceil(sh.bbox[1] + sh.bbox[3])) + pad_sh)
        if sx1 > sx0 and sy1 > sy0:
            t_sub[sy0 - ey0:sy1 - ey0, sx0 - ex0:sx1 - ex0] = True

    # Only apply `pad_inner` when `extra_pad == 0` AND `parent` actually has a distinct stroked border
    # AND does not sever high-contrast icon ink (prevents P02 pale-pad crescent clip & P04 `icon_right_2` clip!)
    if (
        extra_pad == 0
        and parent is not None
        and parent.role in ('subcard', 'circle_badge')
        and max(parent.bbox[2], parent.bbox[3]) <= 142.0
        and not any(parent_of.get(t.id) == parent.id for t in blueprint.text_blocks)
        and bx >= parent.bbox[0] - 2.0
        and (bx + bw) <= (parent.bbox[0] + parent.bbox[2] + 2.0)
    ):
        p_line = shape_styles.get(parent.id, {}).get('line') or {}
        p_has_stroke = (p_line.get('color') not in (None, 'FFFFFF', 'none') and float(p_line.get('width_pt', 0.0)) >= 1.0)
        if p_has_stroke:
            pad_inner = _container_inner_mask(
                parent, ex0, ey0, ex1 - ex0, ey1 - ey0, inset_px=4,
                corner_radius_px=shape_styles.get(parent.id, {}).get('corner_radius_px'),
            )
            if int((pad_inner & (~t_sub)).sum()) >= 24:
                t_sub |= (~pad_inner)
    return inner_d, t_sub


def _resolve_cutout_parent(
    blueprint, cx, cy, parent_of, va, shape_by_id, source_rgb, source_lab, shape_styles, text_excl,
):
    enclosing = [
        s for s in blueprint.shapes
        if s.bbox[0] - 8.0 <= cx <= s.bbox[0] + s.bbox[2] + 8.0
        and s.bbox[1] - 8.0 <= cy <= s.bbox[1] + s.bbox[3] + 8.0
    ]
    enclosing.sort(key=lambda s: s.bbox[2] * s.bbox[3])
    pid = parent_of.get(va.id) or (enclosing[0].id if enclosing else None)
    parent = shape_by_id.get(pid) if pid else (enclosing[0] if enclosing else None)
    if (
        enclosing
        and parent is not None
        and enclosing[0].id != parent.id
        and enclosing[0].role in ('circle_badge', 'subcard', 'header_pill', 'banner', 'section_tag')
        and (enclosing[0].bbox[2] * enclosing[0].bbox[3]) < 0.55 * (parent.bbox[2] * parent.bbox[3])
    ):
        parent = enclosing[0]

    is_dark_parent = False
    if parent is not None:
        is_dark_parent = _is_dark_or_vivid_surface(source_rgb, source_lab, parent, shape_styles.get(parent.id), text_excl, va.bbox)
    return enclosing, parent, is_dark_parent


def _match_photo_icon_region(bx, by, bw, bh, photo_boxes, cx, cy, parent):
    # Branch B: Neutral white icon sitting over or right on the rim of a scenic photo tile
    va_box = [bx, by, bw, bh]
    matched_pb = (
        next(
            (
                pb for pb in photo_boxes
                if (
                    (pb[0] - 12.0 <= cx <= pb[0] + pb[2] + 12.0 and pb[1] - 12.0 <= cy <= pb[1] + pb[3] + 12.0)
                    or _inter_area_box(va_box, pb) >= 0.12 * max(1.0, bw * bh)
                )
            ),
            None,
        )
        if (
            parent is None
            or parent.role == 'outer_group_frame'
            or (
                parent.role == 'card'
                and (parent.bbox[2] * parent.bbox[3]) > max(40000.0, 1.5 * sum(p[2] * p[3] for p in photo_boxes[:1]))
            )
        )
        else None
    )
    return va_box, matched_pb

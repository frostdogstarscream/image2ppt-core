"""Bounded remote planning and conservative, copy-only deck chrome consensus."""
from ..core.color_lab import delta_e_cie2000
from ..core.color_lab import hex_to_rgb
from ..core.color_lab import rgb_to_lab
from ..perception.canvas_field import matching_logo_bounds
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from ...config import current_config
import contextvars
import re
from typing import Sequence

import numpy as np

from ..contracts import CVAnchorPack, NativeSlideBlueprint


def _vlm_concurrency():
    try:
        return max(1, min(8, current_config().models.vlm_concurrency))
    except ValueError:
        return 3


def run_pipelined_perception_and_blueprints(sources, *, prepare_page_perception_fn, extract_blueprint_fn):
    """Prepare on the caller thread; resolve remote futures in source order."""
    workers = _vlm_concurrency()
    def plan_and_compact(prep):
        result = extract_blueprint_fn(prep)
        if isinstance(prep, dict):
            if 'src_rgb' in prep:
                image = prep.pop('src_rgb')
                prep['image_size'] = (image.shape[1], image.shape[0])
            aliases = {}
            for key, mask in prep.get('masks', {}).items():
                if isinstance(mask, np.ndarray) and mask.dtype == bool and mask.ndim == 2:
                    identity = id(mask)
                    if identity not in aliases:
                        ys, xs = np.nonzero(mask)
                        y0, y1 = (int(ys.min()), int(ys.max()) + 1) if ys.size else (0, 0)
                        x0, x1 = (int(xs.min()), int(xs.max()) + 1) if xs.size else (0, 0)
                        aliases[identity] = (mask.shape, y0, y1, x0, x1, mask[y0:y1, x0:x1].copy())
                    prep['masks'][key] = aliases[identity]
        return result
    if len(sources) <= 1 or workers == 1:
        results = []
        for idx, source in enumerate(sources, 1):
            prep = prepare_page_perception_fn(idx, source)
            blueprint, receipt = plan_and_compact(prep)
            results.append((prep, blueprint, receipt))
        return results
    executor = ThreadPoolExecutor(max_workers=workers, thread_name_prefix='deck-blueprint')
    pending = deque()
    results = []
    try:
        for idx, source in enumerate(sources, 1):
            if len(pending) >= workers * 2:
                prep, future = pending.popleft()
                blueprint, receipt = future.result()
                results.append((prep, blueprint, receipt))
            prep = prepare_page_perception_fn(idx, source)
            pending.append((prep, executor.submit(contextvars.copy_context().run, plan_and_compact, prep)))
        while pending:
            prep, future = pending.popleft()
            blueprint, receipt = future.result()
            results.append((prep, blueprint, receipt))
        return results
    finally:
        executor.shutdown(wait=True, cancel_futures=True)


def harmonize_deck_blueprints(blueprints: Sequence[NativeSlideBlueprint], *, image_sizes,
                              anchor_packs: Sequence[CVAnchorPack | None] | None = None, deck_master=None):
    copies = [bp.model_copy(deep=True) for bp in blueprints]
    report = dict(clusters=0, harmonized_shapes=0, harmonized_logos=0)
    if len(copies) < 3:
        return copies, report
    packs = anchor_packs if anchor_packs is not None else [None] * len(copies)
    if len(image_sizes) != len(copies) or len(packs) != len(copies):
        raise ValueError('Every blueprint needs a matching image size and anchor pack')
    clusters = []
    roles = {'section_tag', 'header_pill', 'banner', 'arrow_tag', 'accent_bar'}
    for idx, (bp, size, pack) in enumerate(zip(copies, image_sizes, packs)):
        width, height = size
        anchors = {a.id: a.source_bbox for a in pack.anchors} if pack else {}
        for shape in bp.shapes:
            if shape.role not in roles:
                continue
            bound = [anchors[key] for key in [shape.anchor_id, *shape.merge_anchor_ids] if key in anchors]
            box = list(shape.bbox)
            if bound:
                left = min(b[0] for b in bound)
                top = min(b[1] for b in bound)
                box = [left, top, max(b[0]+b[2] for b in bound)-left, max(b[1]+b[3] for b in bound)-top]
            x, y, w, h = box
            if h > .14 * height or not (y <= .18 * height or y+h >= .86 * height):
                continue
            chosen = None
            for cluster in clusters:
                if cluster[0][3] != size or any(row[0] == idx for row in cluster):
                    continue
                mx, my, mw, mh = np.median([row[2] for row in cluster], axis=0)
                ribbon = x <= .25 * width and abs(x-mx) <= 16 and abs(y-my) <= 12 and abs(h-mh) <= 10
                if abs(x-mx) <= 24 and abs(y-my) <= 18 and abs(h-mh) <= 14 and (abs(w-mw) <= 40 or ribbon):
                    chosen = cluster
                    break
            if chosen is None:
                chosen = []
                clusters.append(chosen)
            chosen.append((idx, shape, box, size))
    for cluster in clusters:
        if len(cluster) < 3:
            continue
        report['clusters'] += 1
        majority, support = Counter((s.role, s.geometry) for _, s, _, _ in cluster).most_common(1)[0]
        median_box = np.median([row[2] for row in cluster], axis=0)
        before = [row[1].model_dump() for row in cluster]
        fill_consensus = False
        highlights = set()
        for field in ('fill_color', 'fill_color_end'):
            eligible = [s for _, s, _, _ in cluster if field == 'fill_color' or s.fill_mode == 'linear_gradient']
            if field == 'fill_color_end' and (not fill_consensus or len(eligible) <= len(cluster) / 2):
                continue
            colors = [(s, getattr(s, field)) for s in eligible if re.fullmatch('[0-9a-fA-F]{6}', getattr(s, field) or '')]
            if not colors:
                continue
            labs = np.array([rgb_to_lab(hex_to_rgb(color)) for _, color in colors])
            distances = delta_e_cie2000(labs, np.median(labs, axis=0))
            if field == 'fill_color' and np.count_nonzero(distances <= 6) / len(cluster) < .75:
                continue
            if field == 'fill_color':
                fill_consensus = True
                highlights = {id(shape) for (shape, _), distance in zip(colors, distances) if distance > 16}
            consensus = colors[int(np.argmin(distances))][1]
            for (shape, _), distance in zip(colors, distances):
                if 0 < distance <= 16:
                    setattr(shape, field, consensus)
        for _, shape, _, _ in cluster:
            if id(shape) in highlights:
                continue
            if support / len(cluster) >= .65:
                shape.role, shape.geometry = majority
            if not shape.anchor_id and not shape.merge_anchor_ids and shape.bbox_source != 'cv_anchor':
                if abs(shape.bbox[1]-median_box[1]) <= 6 and abs(shape.bbox[3]-median_box[3]) <= 6:
                    shape.bbox[1], shape.bbox[3] = round(float(median_box[1]), 1), round(float(median_box[3]), 1)
        report['harmonized_shapes'] += sum(original != row[1].model_dump() for original, row in zip(before, cluster))
    master = deck_master or {}
    same_size = len(set(map(tuple, image_sizes))) == 1
    for idx, (bp, size, pack) in enumerate(zip(copies, image_sizes, packs)):
        _, height = size
        logo_box = pack.theme.master_logo_bbox if pack and tuple(pack.image_size) == tuple(size) else None
        per_page = master.get('per_page')
        if logo_box is None and isinstance(per_page, list) and idx < len(per_page):
            page = per_page[idx] or {}
            if not page.get('image_size') or tuple(page['image_size']) == tuple(size):
                logo_box = page.get('master_logo_bbox')
        if logo_box is None and same_size:
            theme = master.get('theme')
            logo_box = master.get('master_logo_bbox') or (theme.get('master_logo_bbox') if isinstance(theme, dict) else getattr(theme, 'master_logo_bbox', None))
        if logo_box:
            for asset in bp.visual_assets:
                if asset.asset_kind == 'icon' and asset.bbox[1] <= .18 * height and matching_logo_bounds(asset.bbox, logo_box):
                    asset.asset_kind = 'logo'
                    report['harmonized_logos'] += 1
    return copies, report

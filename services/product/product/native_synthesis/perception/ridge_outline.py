"""Cross-validated surface outline measurements."""
import numpy as np
from ..core.color_lab import delta_e_rgb, rgb_to_lab, rgb_to_hex as _hex

def _edge_strips(rgb, excluded, shape, depths):
    """Sample parallel normals; each row is an independent tangent position."""
    x, y, w, h = [int(round(v)) for v in shape.bbox]
    for side in ('top', 'bottom', 'left', 'right'):
        horizontal = side in ('top', 'bottom')
        length = w if horizontal else h
        inset = max(3, int(length * 0.2), int(shape.corner_radius_px or 0) + 2)
        along = np.arange(inset, length - inset)[:, None]
        if len(along) < 6:
            continue
        if horizontal:
            xx = x + along
            yy = y - depths - 1 if side == 'top' else y + h + depths
        else:
            yy = y + along
            xx = x - depths - 1 if side == 'left' else x + w + depths
        yy, xx = np.broadcast_arrays(yy, xx)
        if xx.min() < 0 or yy.min() < 0 or xx.max() >= rgb.shape[1] or yy.max() >= rgb.shape[0]:
            continue
        valid = ~excluded[yy, xx].any(axis=1)
        if valid.sum() >= 6:
            yield side, rgb[yy[valid], xx[valid]].astype(float)


def _ridge_outline(rgb, excluded, shape):
    votes = {}
    depths = np.arange(-7, 7)
    for side, strip in _edge_strips(rgb, excluded, shape, depths):
        train = np.median(strip[::2], axis=0)
        held = np.median(strip[1::2], axis=0)
        noise = np.median(np.abs(strip[:, :2] - train[:2])) + 0.05
        best = None
        for start in range(3, 10):
            for width in (1, 2):
                end = start + width
                # Extrapolate the outer slow trend through the candidate band.
                inner = np.median(train[:start], axis=0)
                outer = train[end] + (train[end] - train[end + 1]) * (width + 1) / 2
                peak = train[start:end].mean(axis=0)
                # Both immediate neighbors must return to their fitted side of the step.
                if np.linalg.norm(train[start - 1] - inner) > max(2.0, 3 * noise) or np.linalg.norm(
                    train[end] - outer
                ) > max(2.0, 3 * noise):
                    continue
                if np.dot(peak - inner, peak - outer) <= 0:
                    continue
                contrast = min(float(delta_e_rgb(peak, inner)), float(delta_e_rgb(peak, outer)))
                if contrast < max(1.0, 3 * np.median(np.abs(np.diff(rgb_to_lab(train[:3]), axis=0)))):
                    continue
                baseline = np.minimum(
                    abs(held[start:end] - inner).mean(axis=1), abs(held[start:end] - outer).mean(axis=1)
                ).mean()
                improvement = baseline - abs(held[start:end] - peak).mean()
                if (
                    improvement > noise
                    and improvement >= 0.2 * baseline
                    and (best is None or improvement * width > best[0])
                ):
                    best = improvement * width, width, peak
        if best:
            votes[side] = best
    if len(votes) < 2:
        return None
    for a, b in [('top', 'bottom'), ('left', 'right')]:
        if (
            a in votes
            and b in votes
            and (votes[a][1] != votes[b][1] or delta_e_rgb(votes[a][2], votes[b][2]) > 3.5)
        ):
            return None
    colors = [v[2] for v in votes.values()]
    return {
        'color': _hex(np.median(colors, axis=0)),
        'width_pt': 0.75 * float(np.median([v[1] for v in votes.values()])),
    }

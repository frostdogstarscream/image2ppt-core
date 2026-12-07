"""Least-squares RGB planes in pixel coordinates, with untrimmed residuals."""
import numpy as np


def fit_planar_rgb(img, sample_mask, *, require_full_rank: bool = True):
    """Return (3x3 coefficients [constant, x, y], MAE, p95).

    Residuals include every supplied sample so textured patches cannot be
    mistaken for smooth surfaces by trimming their outliers.
    """
    pixels = np.asarray(img, dtype=np.float64)
    mask = np.asarray(sample_mask, dtype=bool)
    if pixels.ndim != 3 or pixels.shape[2] != 3 or mask.shape != pixels.shape[:2]:
        raise ValueError('Expected RGB image and matching sample mask')
    y, x = np.nonzero(mask)
    design = np.column_stack((np.ones(len(x)), x, y))
    if not len(x):
        raise ValueError('Plane requires at least one sample')
    if require_full_rank and (len(x) < 3 or np.linalg.matrix_rank(design) < 3):
        raise ValueError('Plane requires three non-collinear samples')
    # Centering makes unconstrained perpendicular slopes zero, including a
    # constant RGB estimate for one pixel, instead of trading slope for intercept.
    origin = np.array([x.mean(), y.mean()]) if not require_full_rank else np.zeros(2)
    design[:, 1:] -= origin
    coefficients = np.linalg.lstsq(design, pixels[mask], rcond=None)[0]
    residual = np.abs(design @ coefficients - pixels[mask])
    coefficients[0] -= origin @ coefficients[1:]
    return coefficients, float(residual.mean()), float(np.percentile(residual, 95))


def render_planar_rgb(coeffs, shape_or_coords):
    """Render an (H, W) shape or explicit (y, x) coordinate arrays."""
    if all(np.isscalar(value) for value in shape_or_coords):
        y, x = np.indices(tuple(shape_or_coords)[:2])
    else:
        y, x = shape_or_coords
    values = coeffs[0] + np.asarray(x)[..., None] * coeffs[1] + np.asarray(y)[..., None] * coeffs[2]
    return np.clip(np.rint(values), 0, 255).astype(np.uint8)

"""Canonical pixel/point conversion and resolution-independent lengths."""
PX_PER_PT = 96.0 / 72.0
PT_PER_PX = 72.0 / 96.0


def pt_to_px(pt: float) -> float:
    return pt * PX_PER_PT


def px_to_pt(px: float) -> float:
    return px * PT_PER_PX


def canvas_scale(w: int, h: int) -> float:
    return min(w, h) / 1080.0


def scale_1080(px_at_1080: float, w: int, h: int) -> float:
    return px_at_1080 * min(w / 1920.0, h / 1080.0)


def snap_half_pt(pt: float, *, floor: float = 5.5, ceiling: float = 72.0) -> float:
    return max(floor, min(ceiling, round(pt * 2) / 2))

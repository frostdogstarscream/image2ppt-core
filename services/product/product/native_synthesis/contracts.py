"""Pydantic schemas for pure-native slide blueprints, Stage 0 CV anchors, and closed-loop refinement."""
from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


PICTOGRAPH_PATTERN = re.compile(r'[\U0001F300-\U0001FAFF\U0001F1E6-\U0001F1FF\uFE0F\u200D]+')


def contains_pictograph(text: str) -> bool:
    """Return True if `text` contains any Unicode pictograph / emoji symbol."""
    if not text:
        return False
    return bool(PICTOGRAPH_PATTERN.search(text))


def strip_hallucinated_pictographs(text: str | None) -> str | None:
    """Strip hallucinated Unicode pictographs/emojis cleanly; return None if nothing remains."""
    if text is None:
        return None
    if not isinstance(text, str):
        text = str(text)
    cleaned = PICTOGRAPH_PATTERN.sub('', text)
    if cleaned != text:
        cleaned = cleaned.strip()
        return cleaned if cleaned else None
    return text


def _normalize_hex6(value: str) -> str:
    if isinstance(value, str):
        v = value.strip().lstrip('#').upper()
        if len(v) == 3 and all(c in '0123456789ABCDEF' for c in v):
            return ''.join(c * 2 for c in v)
        if len(v) == 6:
            return v
    return value


def _normalize_opt_hex6(value: str | None) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        s = value.strip()
        if not s or s.lower() in ('none', 'null', 'transparent', 'auto'):
            return None
        return _normalize_hex6(s)
    return value


class ThemePaletteSpec(BaseModel):
    model_config = ConfigDict(extra='ignore')

    theme_polarity: Literal['light', 'dark', 'mixed'] = 'light'
    canvas_primary_hex: str = Field(default='FFFFFF', pattern=r'^[0-9A-Fa-f]{6}$')
    measured_dark_ink: str = Field(default='1F2937', pattern=r'^[0-9A-Fa-f]{6}$')
    measured_light_ink: str = Field(default='FFFFFF', pattern=r'^[0-9A-Fa-f]{6}$')
    accent_colors: list[str] = Field(default_factory=list)
    master_cluster_id: str | None = None
    master_logo_bbox: list[float] | None = Field(default=None, min_length=4, max_length=4)

    @field_validator('canvas_primary_hex', 'measured_dark_ink', 'measured_light_ink', mode='before')
    @classmethod
    def _norm_hex(cls, v: str) -> str:
        return _normalize_hex6(v)


class CVAnchor(BaseModel):
    model_config = ConfigDict(extra='ignore')

    id: str = Field(min_length=1, max_length=64)
    source_kind: Literal[
        'layerd_cc',
        'doclayout',
        'edge_wall_cc',
        'nested_cc',
        'ocr_split_bar',
        'ocr_split_icon',
        'master_chrome',
    ] = 'edge_wall_cc'
    category_hint: Literal[
        'container',
        'pill_or_banner',
        'circle_or_pad',
        'accent_bar',
        'divider_line',
        'connector_arrow',
        'logo',
        'photo',
        'embedded_ui',
        'icon',
        'chart_or_table',
        'scenery',
    ] = 'container'
    source_bbox: list[float] = Field(min_length=4, max_length=4)
    mask_ref: str | None = None
    geometry_hint: str | None = None
    corner_radius_px: float | None = None
    slant_adj_px: float | None = None
    surface_polarity: Literal['light', 'dark', 'vivid', 'translucent'] | None = None
    boundary_de2000: float = 0.0
    parent_anchor_id: str | None = None
    cv_grid_group: str | None = None
    ocr_line_count: int = 0


class CleanedOCRLine(BaseModel):
    model_config = ConfigDict(extra='ignore')

    id: str = Field(min_length=1, max_length=64)
    text: str
    raw_bbox: list[float] = Field(min_length=4, max_length=4)
    clean_bbox: list[float] = Field(min_length=4, max_length=4)
    ink_mask_ref: str | None = None
    score: float = 1.0
    host_anchor_id: str | None = None
    intrinsic_hint: bool = False
    suspect_icon_ocr: bool = False
    stripped_prefix: bool = False


class OCRCorrection(BaseModel):
    model_config = ConfigDict(extra='ignore')

    ocr_id: str
    corrected_text: str = Field(default='', max_length=500)
    is_logo_brand: bool = False
    reason: str = ''

    @field_validator('corrected_text', mode='before')
    @classmethod
    def _clean_corrected_text(cls, v: str | None) -> str:
        cleaned = strip_hallucinated_pictographs(v)
        return cleaned if cleaned is not None else ''


class CVAnchorPack(BaseModel):
    model_config = ConfigDict(extra='ignore')

    schema_version: Literal['CVAnchorPack/1'] = 'CVAnchorPack/1'
    source_sha256: str = ''
    image_size: tuple[int, int]
    theme: ThemePaletteSpec = Field(default_factory=ThemePaletteSpec)
    anchors: list[CVAnchor] = Field(default_factory=list)
    ocr_lines: list[CleanedOCRLine] = Field(default_factory=list)
    stripped_bullet_boxes: list[list[float]] = Field(default_factory=list)
    static_master_mask_ref: str | None = None
    master_plate_ref: str | None = None


class BackgroundSpec(BaseModel):
    model_config = ConfigDict(extra='ignore')

    mode: Literal['solid', 'linear_gradient', 'scenery_cleanplate'] = 'solid'
    primary_color: str = Field(default='FFFFFF', pattern=r'^[0-9A-Fa-f]{6}$')
    secondary_color: str | None = Field(default=None, pattern=r'^[0-9A-Fa-f]{6}$')
    gradient_angle_deg: float = 90.0
    scenery_keep_bboxes: list[list[float]] = Field(default_factory=list)

    @field_validator('primary_color', mode='before')
    @classmethod
    def _norm_primary_hex(cls, v):
        norm = _normalize_opt_hex6(v)
        return norm if norm is not None else 'FFFFFF'

    @field_validator('secondary_color', mode='before')
    @classmethod
    def _norm_secondary_hex(cls, v):
        return _normalize_opt_hex6(v)

    @field_validator('scenery_keep_bboxes', mode='before')
    @classmethod
    def _none_bboxes_to_list(cls, v):
        return [] if v is None else v


class NativeShapeSpec(BaseModel):
    model_config = ConfigDict(extra='ignore')

    id: str = Field(min_length=1, max_length=64)
    role: Literal[
        'outer_group_frame',
        'card',
        'subcard',
        'header_pill',
        'section_tag',
        'accent_bar',
        'banner',
        'circle_badge',
        'arrow_tag',
        'connector_arrow',
        'divider_line',
        'dropdown_box',
    ] = 'card'
    geometry: Literal[
        'rect',
        'roundRect',
        'ellipse',
        'parallelogram',
        'homePlate',
        'chevron',
        'upArrow',
        'downArrow',
        'rightArrow',
        'leftArrow',
        'line',
        'snip1Rect',
        'round2SameRect',
        'round2DiagRect',
    ] = 'roundRect'
    bbox: list[float] = Field(min_length=4, max_length=4)
    anchor_id: str | None = None
    merge_anchor_ids: list[str] = Field(default_factory=list)
    bbox_source: Literal['cv_anchor', 'vlm_fallback'] = 'vlm_fallback'
    parent_id: str | None = None
    host_id: str | None = None
    grid_group: str | None = None
    fill_mode: Literal['solid', 'semi_transparent', 'linear_gradient', 'none'] = 'solid'
    fill_color: str = Field(default='FFFFFF', pattern=r'^[0-9A-Fa-f]{6}$')
    fill_color_end: str | None = Field(default=None, pattern=r'^[0-9A-Fa-f]{6}$')
    gradient_angle_deg: float = 0.0
    fill_opacity: float = Field(default=1.0, ge=0.0, le=1.0)
    corner_radius_px: float | None = Field(default=None, ge=0.0)
    stroke_color: str | None = Field(default=None, pattern=r'^[0-9A-Fa-f]{6}$')
    stroke_width_pt: float = Field(default=0.0, ge=0.0, le=12.0)
    stroke_dash: Literal['solid', 'dash', 'dot'] = 'solid'
    adj_px: float | None = Field(default=None, ge=0.0)
    rotation_deg: float = 0.0
    has_shadow: bool = False

    @model_validator(mode='before')
    @classmethod
    def _preserve_none_fill_mode(cls, data):
        if isinstance(data, dict):
            d = dict(data)
            fc = d.get('fill_color')
            if isinstance(fc, str) and fc.strip().lower() in ('none', 'null', 'transparent') and 'fill_mode' not in d:
                d['fill_mode'] = 'none'
            return d
        return data

    @field_validator('fill_color', mode='before')
    @classmethod
    def _norm_fill_hex(cls, v):
        norm = _normalize_opt_hex6(v)
        return norm if norm is not None else 'FFFFFF'

    @field_validator('fill_color_end', 'stroke_color', mode='before')
    @classmethod
    def _norm_opt_shape_hex(cls, v):
        return _normalize_opt_hex6(v)

    @field_validator('merge_anchor_ids', mode='before')
    @classmethod
    def _none_merge_to_list(cls, v):
        return [] if v is None else v

    @field_validator('fill_opacity', mode='before')
    @classmethod
    def _norm_opacity(cls, v):
        if v is None:
            return 1.0
        fv = float(v)
        if 1.0 < fv <= 100.0:
            fv = fv / 100.0
        return max(0.0, min(1.0, fv))

    @field_validator('stroke_width_pt', mode='before')
    @classmethod
    def _clamp_stroke_w(cls, v):
        if v is None:
            return 0.0
        return max(0.0, min(12.0, float(v)))

    @field_validator('corner_radius_px', 'adj_px', mode='before')
    @classmethod
    def _clamp_nonneg_opt(cls, v):
        if v is None:
            return None
        return max(0.0, float(v))


class VisualAssetSpec(BaseModel):
    model_config = ConfigDict(extra='ignore')

    id: str = Field(min_length=1, max_length=64)
    asset_kind: Literal['embedded_ui', 'photo', 'hero_cutout', 'logo', 'icon'] = 'icon'
    bbox: list[float] = Field(min_length=4, max_length=4)
    anchor_id: str | None = None
    merge_anchor_ids: list[str] = Field(default_factory=list)
    bbox_source: Literal['cv_anchor', 'vlm_fallback'] = 'vlm_fallback'
    parent_id: str | None = None
    grid_group: str | None = None
    photo_clip: Literal['rect', 'roundRect', 'ellipse', 'parallelogram_right', 'parallelogram_left'] = 'roundRect'
    corner_radius_px: float | None = Field(default=None, ge=0.0)
    clean_overlay_text: bool = True
    is_composite_widget: bool = False
    overlay_erase_ids: list[str] = Field(default_factory=list)
    intrinsic_keep_bboxes: list[list[float]] = Field(default_factory=list)

    @field_validator('merge_anchor_ids', 'overlay_erase_ids', 'intrinsic_keep_bboxes', mode='before')
    @classmethod
    def _none_va_lists(cls, v):
        return [] if v is None else v

    @field_validator('corner_radius_px', mode='before')
    @classmethod
    def _clamp_va_rad(cls, v):
        return None if v is None else max(0.0, float(v))


class TextBlockSpec(BaseModel):
    model_config = ConfigDict(extra='ignore')

    id: str = Field(min_length=1, max_length=64)
    ocr_ids: list[str] = Field(default_factory=list)
    explicit_text: str | None = None
    ocr_correction: str | None = None
    bbox: list[float] = Field(min_length=4, max_length=4)
    parent_id: str | None = None
    grid_group: str | None = None
    role: Literal[
        'main_title',
        'subtitle',
        'section_tag',
        'card_title',
        'body',
        'bullet_list',
        'pill_label',
        'badge_symbol',
        'footer',
    ] = 'body'
    align: Literal['left', 'center', 'right'] = 'left'
    bold: bool = False
    color_hint: str | None = Field(default=None, pattern=r'^[0-9A-Fa-f]{6}$')
    is_bullet_list: bool = False
    intrinsic: bool = False

    @field_validator('explicit_text', 'ocr_correction', mode='before')
    @classmethod
    def _clean_pictographs(cls, v: str | None) -> str | None:
        return strip_hallucinated_pictographs(v)

    @field_validator('ocr_ids', mode='before')
    @classmethod
    def _none_ocr_ids(cls, v):
        return [] if v is None else v

    @field_validator('color_hint', mode='before')
    @classmethod
    def _norm_color_hint(cls, v):
        return _normalize_opt_hex6(v)


def _unwrap_blueprint_dict(data, _depth: int = 0):
    while isinstance(data, list) and data:
        data = data[0]
    if isinstance(data, list):
        return {}
    if not isinstance(data, dict):
        return data
    d = dict(data)
    if not d.get('text_blocks'):
        for tk in ('texts', 'text_nodes'):
            if isinstance(d.get(tk), list):
                d['text_blocks'] = d[tk]
                break
    if not d.get('visual_assets'):
        for ak in ('assets', 'images'):
            if isinstance(d.get(ak), list):
                d['visual_assets'] = d[ak]
                break
    if not d.get('shapes'):
        if isinstance(d.get('containers'), list):
            d['shapes'] = d['containers']
    if bool(d.get('shapes')) or bool(d.get('visual_assets')) or bool(d.get('text_blocks')):
        return d
    if _depth < 4:
        for k, v in d.items():
            if k == 'background' or not isinstance(v, (dict, list)):
                continue
            cand = _unwrap_blueprint_dict(v, _depth + 1)
            if isinstance(cand, dict) and (
                bool(cand.get('shapes')) or bool(cand.get('visual_assets')) or bool(cand.get('text_blocks'))
            ):
                return cand
        for k, v in d.items():
            if k == 'background' or not isinstance(v, (dict, list)):
                continue
            cand = _unwrap_blueprint_dict(v, _depth + 1)
            if isinstance(cand, dict) and any(sk in cand for sk in ('shapes', 'visual_assets', 'text_blocks')):
                return cand
    return d


class NativeSlideBlueprint(BaseModel):
    model_config = ConfigDict(extra='ignore')

    background: BackgroundSpec = Field(default_factory=BackgroundSpec)
    shapes: list[NativeShapeSpec] = Field(default_factory=list, max_length=160)
    visual_assets: list[VisualAssetSpec] = Field(default_factory=list, max_length=120)
    text_blocks: list[TextBlockSpec] = Field(default_factory=list, max_length=180)
    ocr_corrections: list[OCRCorrection] = Field(default_factory=list, max_length=100)
    rejected_anchor_ids: list[str] = Field(default_factory=list)

    @model_validator(mode='before')
    @classmethod
    def _unwrap_vlm_envelope(cls, data):
        return _unwrap_blueprint_dict(data)

    @field_validator('shapes', 'visual_assets', 'text_blocks', 'ocr_corrections', 'rejected_anchor_ids', mode='before')
    @classmethod
    def _none_bp_lists(cls, v):
        return [] if v is None else v


class ShapePatch(BaseModel):
    model_config = ConfigDict(extra='ignore')

    id: str
    anchor_id: str | None = None
    bbox: list[float] | None = Field(default=None, min_length=4, max_length=4)
    fill_color: str | None = Field(default=None, pattern=r'^[0-9A-Fa-f]{6}$')
    fill_color_end: str | None = Field(default=None, pattern=r'^[0-9A-Fa-f]{6}$')
    fill_opacity: float | None = Field(default=None, ge=0.0, le=1.0)
    stroke_color: str | None = Field(default=None, pattern=r'^[0-9A-Fa-f]{6}$')
    stroke_width_pt: float | None = Field(default=None, ge=0.0, le=12.0)
    corner_radius_px: float | None = Field(default=None, ge=0.0)
    adj_px: float | None = Field(default=None, ge=0.0)
    geometry: str | None = None

    @field_validator('fill_color', 'fill_color_end', 'stroke_color', mode='before')
    @classmethod
    def _norm_patch_hex(cls, v):
        return _normalize_opt_hex6(v)


class TextPatch(BaseModel):
    model_config = ConfigDict(extra='ignore')

    id: str
    anchor_id: str | None = None
    bbox: list[float] | None = Field(default=None, min_length=4, max_length=4)
    size_pt: float | None = Field(default=None, gt=0.0, le=200.0)
    color: str | None = Field(default=None, pattern=r'^[0-9A-Fa-f]{6}$')
    align: Literal['left', 'center', 'right'] | None = None
    bold: bool | None = None
    text: str | None = None

    @field_validator('color', mode='before')
    @classmethod
    def _norm_tpatch_hex(cls, v):
        return _normalize_opt_hex6(v)

    @field_validator('text', mode='before')
    @classmethod
    def _clean_pictographs(cls, v: str | None) -> str | None:
        return strip_hallucinated_pictographs(v)


class AssetPatch(BaseModel):
    model_config = ConfigDict(extra='ignore')

    id: str
    anchor_id: str | None = None
    bbox: list[float] | None = Field(default=None, min_length=4, max_length=4)
    re_extract_mode: Literal[
        'auto',
        'padded_cc',
        'reextract_padded',
        'solid_core_png',
        'solid_composite_png',
        'disable_vectorize',
        'clean_photo',
        'drop',
    ] | None = None
    pad_px: float | None = Field(default=None, ge=0.0, le=96.0)
    overlay_erase_ids: list[str] = Field(default_factory=list)
    intrinsic_keep_bboxes: list[list[float]] = Field(default_factory=list)

    @field_validator('overlay_erase_ids', 'intrinsic_keep_bboxes', mode='before')
    @classmethod
    def _none_to_list(cls, v):
        return [] if v is None else v


class RefinementPatch(BaseModel):
    model_config = ConfigDict(extra='ignore')

    verdict: Literal['PASS', 'REVISE', 'SKIPPED', 'UNAVAILABLE'] = 'PASS'
    shape_patches: list[ShapePatch] = Field(default_factory=list)
    text_patches: list[TextPatch] = Field(default_factory=list)
    added_shapes: list[NativeShapeSpec] = Field(default_factory=list)
    added_texts: list[TextBlockSpec] = Field(default_factory=list)
    dropped_ids: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


    @classmethod
    def from_vlm(cls, payload):
        if isinstance(payload, cls):
            payload = payload.model_dump(exclude_unset=True)
        if isinstance(payload, dict) and 'verdict' not in payload:
            mutations = (field for field in cls.model_fields if field not in ('verdict', 'notes'))
            if not any(payload.get(field) for field in mutations):
                raise ValueError('Empty or unverified VLM review payload')
            payload = {**payload, 'verdict': 'REVISE'}
        patch = cls.model_validate(payload)
        if patch.verdict not in ('PASS', 'REVISE'):
            raise ValueError('Empty or unverified VLM review payload')
        return patch


class CropRefinementPatch(RefinementPatch):
    model_config = ConfigDict(extra='ignore')

    asset_patches: list[AssetPatch] = Field(default_factory=list)
    added_assets: list[VisualAssetSpec] = Field(default_factory=list)


class AssetBundle(BaseModel):
    model_config = ConfigDict(extra='ignore')

    assets: list[dict] = Field(default_factory=list)
    preserved_shell_shape_ids: list[str] = Field(default_factory=list)
    suppressed_shape_ids: list[str] = Field(default_factory=list)
    suppressed_text_ids: list[str] = Field(default_factory=list)
    discovered_dividers: list[NativeShapeSpec] = Field(default_factory=list)


class FailingRegion(BaseModel):
    model_config = ConfigDict(extra='ignore')

    region_id: str
    bbox: list[float] = Field(min_length=4, max_length=4)
    triggers: list[str] = Field(default_factory=list)
    object_ids: list[str] = Field(default_factory=list)
    mae: float = 0.0
    de2000_p95: float = 0.0

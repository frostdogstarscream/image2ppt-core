"""Compatibility namespace for native reconstruction and its injectable stage hooks."""
from __future__ import annotations

import copy
import inspect
import json
import math
import os
from pathlib import Path
import re
import shutil
import tempfile
import zipfile

import cv2
import numpy as np
from PIL import Image

from .. import layout_evidence
from ..config import Image2PPTConfig, active_config, current_config, load_config, config_scope

_UNSET = object()
_SLIDE_IMG_EXTS = {'.png', '.jpg', '.jpeg', '.webp', '.bmp'}

from ..fonts import font_manifest
from ..materialize import digest, write
from ..scorecard import read_office_text_layout
from ..parallel_branches import layer_evidence, local_ocr, snapshot
from ..parallel_config import ROOT
from ..recovery.lama_adapter import LamaClient
from . import asset_cutout as _asset_cutout_mod
from . import clean_canvas as _clean_canvas_mod
from .layerd_surface import build_text_free_plate, DeckIconVectorPool
from . import style_measure as _style_measure_mod
from . import synthesizer as _synthesizer_mod
from .blueprint import extract_blueprint
from .deck_harmonizer import run_pipelined_perception_and_blueprints, harmonize_deck_blueprints
from .compiler_bridge import compile_slide_irs, render_pptx_slides_once
from .contracts import AssetBundle, CVAnchorPack, NativeSlideBlueprint
from .crop_review import (
    merge_crop_patches,
    request_crop_refinement_patches,
    run_deterministic_auto_repairs,
)
from .cv_anchors import (
    build_cv_anchor_pack,
    delta_e_cie2000,
    extract_deck_master_and_theme,
    rgb_to_lab,
)
from .one_shot_review import apply_refinement_patch, request_one_shot_patch
from .source_context import source_scene_context
from .regional_gate import (
    _native_layout_conflicts,
    _office_card_overflows,
    _office_text_regressions,
    _ioa,
    _inter_area,
    clone_measured_state,
    evaluate_regional_gate,
    normalize_asset_bundle,
    verify_and_merge_patch_groups,
)


from .calibration.office_loop import (
    _verify_calibrated_text, CalibrationVerificationError,
    _calibrate_office_text, _sync_calibrated_ir_to_measured,
)
from .orchestration.stage_adapters import (
    _normalize_canvas, _probe_lama_endpoint, _default_lama_client,
    _default_ocr_manifest, _run_stage2_solver, _extracted_source_boxes,
    _run_stage3_clean_canvas, _run_stage4_extract_assets,
    _run_stage6_synthesize_ir, _decode_zip_name, unpack_slide_zip,
)
from .orchestration.bg_refresh import (
    _compute_foreground_footprint, refresh_clean_background_incremental,
    _stage_verified_subset, _restore_first_pass,
)
from .orchestration.page_runner import (
    _prepare_page_perception, reconstruct_page_native,
)
from .orchestration.deck_runner import (
    _render_deck_with_provenance, _office_text_layouts, reconstruct_deck_native,
)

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
from .orchestration.defaults import _UNSET, _SLIDE_IMG_EXTS
from ..fonts import font_manifest
from ..materialize import digest, write
from ..scorecard import read_office_text_layout
from ..perception_io import layer_evidence, local_ocr, snapshot
from ..repo_paths import ROOT
from ..adapters.lama_adapter import LamaClient
import product.native_synthesis.asset_cutout as _asset_cutout_mod
import product.native_synthesis.clean_canvas as _clean_canvas_mod
from .layerd_surface import build_text_free_plate, DeckIconVectorPool
import product.native_synthesis.style_measure as _style_measure_mod
import product.native_synthesis.synthesizer as _synthesizer_mod
from .blueprint import extract_blueprint
from .deck_harmonizer import run_pipelined_perception_and_blueprints, harmonize_deck_blueprints
from .compiler_bridge import compile_slide_irs, render_pptx_slides_once
from .contracts import AssetBundle, CVAnchorPack, NativeSlideBlueprint
from .crop_review import (
    merge_crop_patches, request_crop_refinement_patches, run_deterministic_auto_repairs,
)
from .cv_anchors import (
    build_cv_anchor_pack, delta_e_cie2000, extract_deck_master_and_theme, rgb_to_lab,
)
from .one_shot_review import apply_refinement_patch, request_one_shot_patch
from .source_context import source_scene_context
from .regional_gate import (
    _native_layout_conflicts, _office_card_overflows, _office_text_regressions, _ioa,
    _inter_area, clone_measured_state, evaluate_regional_gate, normalize_asset_bundle,
    verify_and_merge_patch_groups,
)
from .calibration.office_loop import (
    _verify_calibrated_text, CalibrationVerificationError, _calibrate_office_text,
    _sync_calibrated_ir_to_measured,
)
from .orchestration.stage_adapters import (
    _normalize_canvas, _probe_lama_endpoint, _default_lama_client, _default_ocr_manifest,
    _run_stage2_solver, _extracted_source_boxes, _run_stage3_clean_canvas,
    _run_stage4_extract_assets, _run_stage6_synthesize_ir, _decode_zip_name, unpack_slide_zip,
)
from .orchestration.bg_refresh import (
    _compute_foreground_footprint, refresh_clean_background_incremental,
    _stage_verified_subset, _restore_first_pass,
)
from .orchestration.page_runner import _prepare_page_perception, reconstruct_page_native
from .orchestration.deck_runner import (
    _render_deck_with_provenance, _office_text_layouts, reconstruct_deck_native,
)

from .orchestration import (
    bg_refresh as _bg_refresh, cli as _cli, deck_completion as _deck_completion,
    deck_runner as _deck_runner, defaults as _defaults, page_runner as _page_runner,
    render_budget as _render_budget, render_evidence as _render_evidence,
    stage_adapters as _stage_adapters,
)

from .calibration import office_loop as _office_loop
from ..facade import install_facade as _install_facade
_modules = (
    _bg_refresh, _cli, _deck_completion, _deck_runner, _defaults, _page_runner, _render_budget,
    _render_evidence, _stage_adapters, _office_loop,
)
_install_facade(__name__, _modules)

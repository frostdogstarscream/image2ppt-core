"""Regression tests for the 2.5D layered architecture, native OOXML extensions, and exploded-view gates."""
from __future__ import annotations

import io
import json
from pathlib import Path
from types import SimpleNamespace
import zipfile

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from product import fonts, scorecard
from product.contracts import Shape, Style, Text
from product.materialize import digest, write

import sys


def _png_bytes(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, 'PNG')
    return buf.getvalue()


def _build_pptx(path: Path, size: tuple[int, int], shapes: list[str], media: dict[str, bytes]) -> None:
    P = (
        'xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" '
        'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"'
    )
    EMU = 9525
    w, h = size
    rels = ''.join(f'<Relationship Id="{rid}" Type="image" Target="../media/{rid}.png"/>' for rid in media)
    with zipfile.ZipFile(path, 'w') as z:
        z.writestr(
            'ppt/presentation.xml',
            f'<p:presentation {P}><p:sldIdLst><p:sldId id="256" r:id="rId1"/></p:sldIdLst>'
            f'<p:sldSz cx="{w * EMU}" cy="{h * EMU}"/></p:presentation>',
        )
        z.writestr(
            'ppt/_rels/presentation.xml.rels',
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" Type="slide" Target="/ppt/slides/slide1.xml"/></Relationships>',
        )
        z.writestr(
            'ppt/slides/slide1.xml',
            f'<p:sld {P}><p:cSld><p:spTree><p:nvGrpSpPr/><p:grpSpPr/>{"".join(shapes)}</p:spTree></p:cSld></p:sld>',
        )
        z.writestr(
            'ppt/slides/_rels/slide1.xml.rels',
            f'<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">{rels}</Relationships>',
        )
        for rid, data in media.items():
            z.writestr(f'ppt/media/{rid}.png', data)


def test_scorecard_exploded_view_gates_detect_defects_and_pass_clean(tmp_path):
    src = np.full((120, 240, 3), 245, dtype=np.uint8)
    src[20:40, 20:100] = 20
    src_path = tmp_path / 'src.png'
    Image.fromarray(src).save(src_path)
    plate = np.dstack([src, np.full((120, 240), 255, np.uint8)])

    # 1) Ghost >=94% transparent PNG (30x30 with only 4 visible pixels)
    ghost = np.zeros((30, 30, 4), dtype=np.uint8)
    ghost[0:2, 0:2] = [20, 90, 200, 255]
    # 2) Washed-out solid PNG (40x40 with 100% alpha=40, opaque_core_fraction == 0)
    washed = np.full((40, 40, 4), [30, 110, 220, 40], dtype=np.uint8)
    # 3) Text-punched container a-c03 (120x60 opaque interior, but alpha=0 inside t-001 [20:40, 20:80])
    punched = np.full((60, 120, 4), [220, 236, 252, 255], dtype=np.uint8)
    punched[10:30, 10:70] = [0, 0, 0, 0]

    defect_pptx = tmp_path / 'defect.pptx'
    EMU = 9525
    shapes_bad = [
        f'<p:pic><p:nvPicPr><p:cNvPr id="1" name="source-plate"/><p:cNvPicPr/><p:nvPr/></p:nvPicPr><p:blipFill><a:blip r:embed="rP"/></p:blipFill><p:spPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="{240 * EMU}" cy="{120 * EMU}"/></a:xfrm></p:spPr></p:pic>',
        f'<p:pic><p:nvPicPr><p:cNvPr id="2" name="a-c01"/><p:cNvPicPr/><p:nvPr/></p:nvPicPr><p:blipFill><a:blip r:embed="rG"/></p:blipFill><p:spPr><a:xfrm><a:off x="{190 * EMU}" y="{10 * EMU}"/><a:ext cx="{30 * EMU}" cy="{30 * EMU}"/></a:xfrm></p:spPr></p:pic>',
        f'<p:pic><p:nvPicPr><p:cNvPr id="3" name="a-c02"/><p:cNvPicPr/><p:nvPr/></p:nvPicPr><p:blipFill><a:blip r:embed="rW"/></p:blipFill><p:spPr><a:xfrm><a:off x="{140 * EMU}" y="{60 * EMU}"/><a:ext cx="{40 * EMU}" cy="{40 * EMU}"/></a:xfrm></p:spPr></p:pic>',
        f'<p:pic><p:nvPicPr><p:cNvPr id="4" name="a-c03"/><p:cNvPicPr/><p:nvPr/></p:nvPicPr><p:blipFill><a:blip r:embed="rH"/></p:blipFill><p:spPr><a:xfrm><a:off x="{10 * EMU}" y="{10 * EMU}"/><a:ext cx="{120 * EMU}" cy="{60 * EMU}"/></a:xfrm></p:spPr></p:pic>',
        f'<p:sp><p:nvSpPr><p:cNvPr id="5" name="t-001"/><p:cNvSpPr><a:spLocks noGrp="1"/></p:cNvSpPr><p:nvPr/></p:nvSpPr><p:spPr><a:xfrm><a:off x="{20 * EMU}" y="{20 * EMU}"/><a:ext cx="{60 * EMU}" cy="{20 * EMU}"/></a:xfrm></p:spPr><p:txBody><a:bodyPr/><a:p><a:r><a:t>Test</a:t></a:r></a:p></p:txBody></p:sp>',
    ]
    _build_pptx(defect_pptx, (240, 120), shapes_bad, {
        'rP': _png_bytes(plate), 'rG': _png_bytes(ghost), 'rW': _png_bytes(washed), 'rH': _png_bytes(punched),
    })
    sc_bad = scorecard.score_page(src_path, defect_pptx)
    ev_bad = sc_bad['exploded_view']
    assert ev_bad['nogrp_lock_count'] == 1
    assert ev_bad['ghost_png_count'] == 1 and 'a-c01' in ev_bad['ghost_png_names']
    assert ev_bad['washed_out_asset_count'] == 1 and 'a-c02' in ev_bad['washed_out_asset_names']
    assert ev_bad['text_punch_hole_count'] == 1 and 'a-c03' in ev_bad['text_punch_hole_names']

    # Clean 2.5D deck -> zero exploded-view defects
    solid_cont = np.full((60, 120, 4), [220, 236, 252, 255], dtype=np.uint8)
    clean_pptx = tmp_path / 'clean.pptx'
    shapes_ok = [
        f'<p:pic><p:nvPicPr><p:cNvPr id="1" name="source-plate"/><p:cNvPicPr/><p:nvPr/></p:nvPicPr><p:blipFill><a:blip r:embed="rP"/></p:blipFill><p:spPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="{240 * EMU}" cy="{120 * EMU}"/></a:xfrm></p:spPr></p:pic>',
        f'<p:pic><p:nvPicPr><p:cNvPr id="4" name="a-c03"/><p:cNvPicPr/><p:nvPr/></p:nvPicPr><p:blipFill><a:blip r:embed="rH"/></p:blipFill><p:spPr><a:xfrm><a:off x="{10 * EMU}" y="{10 * EMU}"/><a:ext cx="{120 * EMU}" cy="{60 * EMU}"/></a:xfrm></p:spPr></p:pic>',
        f'<p:sp><p:nvSpPr><p:cNvPr id="5" name="t-001"/><p:cNvSpPr/><p:nvPr/></p:nvSpPr><p:spPr><a:xfrm><a:off x="{20 * EMU}" y="{20 * EMU}"/><a:ext cx="{60 * EMU}" cy="{20 * EMU}"/></a:xfrm></p:spPr><p:txBody><a:bodyPr/><a:p><a:r><a:t>Test</a:t></a:r></a:p></p:txBody></p:sp>',
    ]
    _build_pptx(clean_pptx, (240, 120), shapes_ok, {'rP': _png_bytes(plate), 'rH': _png_bytes(solid_cont)})
    sc_ok = scorecard.score_page(src_path, clean_pptx)
    assert sc_ok['exploded_view'] == {
        'nogrp_lock_count': 0,
        'ghost_png_count': 0, 'ghost_png_names': [],
        'washed_out_asset_count': 0, 'washed_out_asset_names': [],
        'text_punch_hole_count': 0, 'text_punch_hole_names': [],
        'occluded_text_count': 0, 'occluded_text_names': [],
        'duplicate_backing_count': 0, 'duplicate_backing_names': [],
        'severe_card_overflow_count': 0, 'severe_card_overflow_names': [],
        'text_on_text_overlap_count': 0, 'text_on_text_overlap_pairs': [],
    }


def test_office_metrics_wps_font_size_quantization_tolerance():
    from product.office_metrics import _shape_sig_matches, _text_runs_match

    w_runs = (('减少重复录入，', '微软雅黑', '微软雅黑', 14.58, 0, 7300706),)
    g_runs_wps = (('减少重复录入，', '微软雅黑', '微软雅黑', 14.600000381469727, 0, 7300706),)
    g_runs_tamper = (('减少重复录入，', '微软雅黑', '微软雅黑', 15.0, 0, 7300706),)
    assert _text_runs_match(g_runs_wps, w_runs) is True
    assert _text_runs_match(g_runs_tamper, w_runs) is False

    w_sig = (100.0, 200.0, 180.0, 66.0, 0.0, '减少重复录入，', w_runs)
    g_sig_wps = (100.0, 200.0, 180.0, 66.0, 0.0, '减少重复录入，', g_runs_wps)
    g_sig_color = (100.0, 200.0, 180.0, 66.0, 0.0, '减少重复录入，', (('减少重复录入，', '微软雅黑', '微软雅黑', 14.6, 0, 255),))
    assert _shape_sig_matches(g_sig_wps, w_sig) is True
    assert _shape_sig_matches(g_sig_color, w_sig) is False

    # WPS serializes '\r' into its own standalone run after Save+Reopen
    w_split = (
        ('AI底座建设、\r', '', '微软雅黑', 16.4, 0, 5126445),
        ('场景推广。', '微软雅黑', '微软雅黑', 16.4, 0, 5126445),
    )
    g_split = (
        ('AI底座建设、', '', '微软雅黑', 16.4, 0, 5126445),
        ('\r', '微软雅黑', '微软雅黑', 16.4, 0, 5126445),
        ('场景推广。', '微软雅黑', '微软雅黑', 16.4, 0, 5126445),
    )
    assert _text_runs_match(g_split, w_split) is True


def test_text_only_deepseek_creds_do_not_require_vlm_verified_or_trigger_audit_fail(tmp_path, monkeypatch):
    from product.vlm_provider import has_independent_vlm_reviewer

    for var in ('IMAGE2PPT_AGENT_PROVIDER', 'IMAGE2PPT_AGENT_API_KEY', 'IMAGE2PPT_REVIEW_PROVIDER',
                'MOMA_API_KEY', 'MOMA_API_KEYS', 'MOMA_API_KEY_BACKUP', 'MOMA_API_KEY_2',
                'OPENCODE_GO_API_KEY', 'PLANNER_API_KEY', 'PLANNER_BASE_URL'):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv('IMAGE2PPT_AGENT_PROVIDER', 'deepseek')
    monkeypatch.setenv('DEEPSEEK_API_KEY', 'sk-ds-only')
    assert has_independent_vlm_reviewer(tmp_path) is False

    # With MoMA keys present alongside DeepSeek, multimodal reviewer is available
    monkeypatch.setenv('MOMA_API_KEY', 'moma-k1')
    assert has_independent_vlm_reviewer(tmp_path) is True

import io
import json
import zipfile
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image

from product import scorecard


def test_ocr_column_separators_require_all_adjacent_labels_in_order():
    labels = [
        {'class': 'text', 'name': 'first', 'text': '资料查询', 'bbox': [10, 20, 60, 20]},
        {'class': 'text', 'name': 'second', 'text': '数据分析', 'bbox': [80, 20, 60, 20]},
        {'class': 'text', 'name': 'third', 'text': '督查督办', 'bbox': [150, 20, 60, 20]},
    ]
    source = [{'text': '丨资料查询丨数据分析丨督查督办', 'bbox': [5, 18, 212, 25]}]
    assert scorecard.text_metrics(labels, source)['matched_lines'] == 1
    assert scorecard.text_metrics(labels[:-1], source)['matched_lines'] == 0
    swapped = [dict(labels[0], bbox=labels[1]['bbox']), dict(labels[1], bbox=labels[0]['bbox']), labels[2]]
    assert scorecard.text_metrics(swapped, source)['matched_lines'] == 0


def test_visible_chart_labels_follow_axis_order_and_display_format():
    xml = f"""<c:chart xmlns:c="{scorecard.NS['c']}"><c:plotArea><c:barChart>
      <c:barDir val="bar"/><c:ser><c:cat><c:strRef><c:strCache>
      <c:pt idx="0"><c:v>第一项</c:v></c:pt><c:pt idx="1"><c:v>第二项</c:v></c:pt>
      </c:strCache></c:strRef></c:cat><c:val><c:numRef><c:numCache>
      <c:pt idx="0"><c:v>0.35</c:v></c:pt><c:pt idx="1"><c:v>#N/A</c:v></c:pt>
      </c:numCache></c:numRef></c:val></c:ser><c:dLbls><c:showVal val="1"/>
      <c:numFmt formatCode="0%"/></c:dLbls></c:barChart><c:catAx><c:scaling>
      <c:orientation val="maxMin"/></c:scaling></c:catAx></c:plotArea></c:chart>"""
    node = ET.fromstring(f'<root xmlns:c="{scorecard.NS["c"]}" xmlns:r="{scorecard.NS["r"]}"><c:chart r:id="rId1"/></root>')
    def labels(source):
        with zipfile.ZipFile(io.BytesIO(), 'w') as package:
            package.writestr('chart.xml', source)
            return scorecard._bar_chart_labels(package, {'rId1':'chart.xml'}, node, {'name':'bars','bbox':[0,0,100,100]})
    fields = labels(xml)
    assert [(v['text'], v['bbox'][1]) for v in fields] == [('第一项',0),('35%',0),('第二项',50)]
    for code, display in [('0.00', '1250.00'), ('#,##0', '1,250'), ('#,##0.00', '1,250.00'), ('General', '1250')]:
        numeric = xml.replace('0%', code).replace('0.35', '1250')
        assert display in [row['text'] for row in labels(numeric)]
    assert all('value' not in row['name'] for row in labels(xml.replace('0%', '0.00 USD')))
    legacy = xml.replace('<c:numFmt formatCode="0%"/>', '').replace('0.35', '1250')
    assert '1250' in [row['text'] for row in labels(legacy)]
    hidden = xml.replace('showVal val="1"', 'showVal val="0"').replace('<c:catAx>', '<c:catAx><c:delete val="1"/>')
    assert labels(hidden) == []

P = 'xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" ' \
    'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" ' \
    'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"'
EMU = 9525  # 1 px at 96 dpi


def _xfrm(x, y, w, h, tag='a:xfrm'):
    return f'<{tag}><a:off x="{x*EMU}" y="{y*EMU}"/><a:ext cx="{w*EMU}" cy="{h*EMU}"/></{tag}>'


def _pic(rid, name, x, y, w, h):
    return (f'<p:pic><p:nvPicPr><p:cNvPr id="1" name="{name}"/><p:cNvPicPr/><p:nvPr/></p:nvPicPr>'
            f'<p:blipFill><a:blip r:embed="{rid}"/></p:blipFill><p:spPr>{_xfrm(x, y, w, h)}</p:spPr></p:pic>')


def _sp(name, x, y, w, h, text=''):
    body = f'<p:txBody><a:bodyPr/><a:p><a:r><a:t>{text}</a:t></a:r></a:p></p:txBody>' if text else ''
    return (f'<p:sp><p:nvSpPr><p:cNvPr id="2" name="{name}"/><p:cNvSpPr/><p:nvPr/></p:nvSpPr>'
            f'<p:spPr>{_xfrm(x, y, w, h)}</p:spPr>{body}</p:sp>')


def _png(array):
    buf = io.BytesIO()
    Image.fromarray(array).save(buf, 'PNG')
    return buf.getvalue()


def build_pptx(path, size, shapes, media):
    w, h = size
    rels = ''.join(f'<Relationship Id="{rid}" Type="image" Target="../media/{rid}.png"/>' for rid in media)
    with zipfile.ZipFile(path, 'w') as z:
        z.writestr('ppt/presentation.xml',
                   f'<p:presentation {P}><p:sldIdLst><p:sldId id="256" r:id="rId1"/></p:sldIdLst>'
                   f'<p:sldSz cx="{w*EMU}" cy="{h*EMU}"/></p:presentation>')
        z.writestr('ppt/_rels/presentation.xml.rels',
                   '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                   '<Relationship Id="rId1" Type="slide" Target="/ppt/slides/slide1.xml"/></Relationships>')
        z.writestr('ppt/slides/slide1.xml',
                   f'<p:sld {P}><p:cSld><p:spTree><p:nvGrpSpPr/><p:grpSpPr/>{"".join(shapes)}</p:spTree></p:cSld></p:sld>')
        z.writestr('ppt/slides/_rels/slide1.xml.rels',
                   f'<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">{rels}</Relationships>')
        for rid, data in media.items():
            z.writestr(f'ppt/media/{rid}.png', data)


def _source(tmp_path):
    src = np.full((100, 200, 3), 255, np.uint8)
    src[10:30, 10:90] = 0          # "text" ink block
    src[50:90, 120:180] = [200, 30, 30]  # graphic
    src[50:90, 10:60] = np.random.default_rng(0).integers(0, 255, (40, 50, 3))  # texture
    path = tmp_path / 'src.png'
    Image.fromarray(src).save(path)
    return src, path


def test_ownership_classes_and_content_fractions(tmp_path):
    src, src_path = _source(tmp_path)
    icon = np.zeros((40, 60, 4), np.uint8)
    icon[5:35, 5:55] = [200, 30, 30, 255]  # transparent border -> asset
    crop = np.dstack([src[50:90, 10:60], np.full((40, 50), 255, np.uint8)])  # opaque -> opaque_picture
    plate = np.dstack([src, np.full((100, 200), 255, np.uint8)])
    plate[50:90, 10:60, :3] = 255  # crop pixels moved out of the plate
    pptx = tmp_path / 'r.pptx'
    build_pptx(pptx, (200, 100), [
        _pic('rIdPlate', 'source-plate', 0, 0, 200, 100),
        _pic('rIdCrop', 'crop-1', 10, 50, 50, 40),
        _pic('rIdIcon', 'a-001', 120, 50, 60, 40),
        _sp('s-001', 100, 5, 90, 30),
        _sp('t-001', 10, 10, 80, 20, '\u6807\u9898'),
    ], {'rIdPlate': _png(plate), 'rIdCrop': _png(crop), 'rIdIcon': _png(icon)})

    result = scorecard.score_page(src_path, pptx, render_path=src_path,
                                  ocr={'lines': [{'text': '\u6807 \u9898', 'bbox': [12, 11, 70, 18], 'score': 0.99},
                                                 {'text': '\u7f3a\u5931', 'bbox': [120, 92, 40, 6], 'score': 0.99},
                                                 {'text': 'BRAND', 'bbox': [170, 4, 24, 10], 'score': 0.99}]})
    assert result['object_counts'] == {'plate': 1, 'opaque_picture': 1, 'asset': 1, 'shape': 1, 'text': 1}
    assert result['movable_asset_fraction'] is None
    assert result['native_editable_fraction'] == result['editable_content_fraction']
    import hashlib
    digest = hashlib.sha256(pptx.read_bytes()).hexdigest()
    checks = {'pptx_sha256': digest, 'residuals': [[{'id': 'crop-1', 'residual_check_status': 'PASS',
                                                    'residual_pixels_confirmed': 0}]],
              'office': {'pptx_sha256': digest, 'status': 'PASS_APP_AUTOMATED', 'records': [
                  {'page': 1, 'id': 'crop-1', 'action': action, 'saved_reopened': True, 'outside_pixels': 0}
                  for action in ('move-scale', 'delete')]}}
    verified = scorecard.score_page(src_path, pptx, checks=checks)
    assert verified['movable_asset_fraction'] == result['content_fraction']['opaque_picture']
    area = result['visible_area_fraction']
    assert area['text'] == round(80 * 20 / 20000, 4)
    assert area['opaque_picture'] == round(50 * 40 / 20000, 4)
    # Transparent icon border falls through to the plate.
    assert area['asset'] == round(50 * 30 / 20000, 4)
    # Strict 4-way split: opaque_picture & asset sit in movable_raster, NOT editable_content_fraction.
    assert result['editable_content_fraction'] == result['native_editable_content_fraction']
    assert result['native_editable_content_fraction'] == round(
        result['content_fraction']['shape'] + result['content_fraction']['text'], 4,
    )
    assert result['movable_raster_content_fraction'] == round(
        result['content_fraction']['asset'] + result['content_fraction']['opaque_picture'], 4,
    )
    assert result['duplicate_raster_content_fraction'] == 0.0
    assert result['raster_plate_content_fraction'] < 1.0
    assert result['fidelity']['mae_rgb'] == 0.0 and result['fidelity']['ssim'] > 0.999
    assert result['fidelity']['delta_e2000_p95'] < 1e-6
    text = result['text']
    assert text['ocr_lines'] == 3 and text['matched_lines'] == 1
    assert text['non_logo_ocr_lines'] == 2 and text['non_logo_line_recall'] == 0.5
    assert round(text['line_recall'], 4) == round(1 / 3, 4) and text['unmatched'][0]['ocr_text'] == '\u7f3a\u5931'
    scorecard.save_owner_preview(src_path, pptx, tmp_path / 'owner.png')
    assert (tmp_path / 'owner.png').is_file()


def test_raster_only_page_has_zero_editable_content(tmp_path):
    src, src_path = _source(tmp_path)
    pptx = tmp_path / 'raster.pptx'
    plate = np.dstack([src, np.full((100, 200), 255, np.uint8)])
    build_pptx(pptx, (200, 100), [_pic('rId9', 'source-plate', 0, 0, 200, 100)], {'rId9': _png(plate)})
    result = scorecard.score_page(src_path, pptx)
    assert result['editable_content_fraction'] == 0.0
    assert result['raster_plate_content_fraction'] == 1.0


def test_crop_over_unchanged_plate_is_duplicate_not_editable(tmp_path):
    src, src_path = _source(tmp_path)
    pptx = tmp_path / 'dup.pptx'
    plate = np.dstack([src, np.full((100, 200), 255, np.uint8)])
    crop = np.dstack([src[50:90, 10:60], np.full((40, 50), 255, np.uint8)])
    build_pptx(pptx, (200, 100), [_pic('rIdP', 'source-plate', 0, 0, 200, 100), _pic('rIdC', 'r-001', 10, 50, 50, 40)],
               {'rIdP': _png(plate), 'rIdC': _png(crop)})
    result = scorecard.score_page(src_path, pptx)
    assert result['object_counts'] == {'plate': 1, 'duplicate_picture': 1}
    assert result['editable_content_fraction'] == 0.0


def test_ciede2000_reference_pairs():
    # Sharma et al. (2005) test data, first pairs.
    lab1 = np.array([[50.0, 2.6772, -79.7751], [50.0, 3.1571, -77.2803], [50.0, 2.8361, -74.0200]])
    lab2 = np.array([[50.0, 0.0, -82.7485], [50.0, 0.0, -82.7485], [50.0, 0.0, -82.7485]])
    np.testing.assert_allclose(scorecard.ciede2000(lab1, lab2), [2.0425, 2.8615, 3.4412], atol=1e-4)


def test_overlapping_pictures_only_hide_text_where_they_are_opaque(tmp_path):
    _, source = _source(tmp_path)
    deck = tmp_path / 'cover.pptx'
    label = _sp('label', 10, 10, 80, 20, 'Title')
    overlay = _pic('rC', 'overlay', 10, 10, 80, 20)
    pixels = np.full((20, 80, 4), 255, np.uint8)
    pixels[:, :40, 3] = 0
    build_pptx(deck, (200, 100), [label, overlay], {'rC': _png(pixels)})
    visible = scorecard.score_page(source, deck, render_path=source)['exploded_view']
    assert visible['occluded_text_names'] == ['label']  # frame overlap alone
    assert not visible.get('fully_covered_text_names') and not visible['render_hidden_text_names']

    other_half = _pic('rL', 'left-overlay', 10, 10, 40, 20)
    build_pptx(deck, (200, 100), [label, overlay, other_half],
               {'rC': _png(pixels), 'rL': _png(np.full((20, 40, 4), 255, np.uint8))})
    covered = scorecard.inspect_pptx(deck, (200, 100))['exploded_view']
    assert covered['fully_covered_text_names'] == ['label']


def test_delivery_rejects_wrong_label_and_equal_brightness_color_change(tmp_path):
    from product.materialize import digest
    from product.runtime.independent_review import audit_is_current, run_delivery_audit
    from product.runtime.service import RuntimeService
    from product.runtime.state import RuntimeState

    inputs = tmp_path / 'inputs'
    inputs.mkdir()
    source = inputs / 'source.png'
    Image.new('RGB', (200, 100), (255, 0, 0)).save(source)
    Image.new('RGB', (200, 100), (0, 130, 0)).save(tmp_path / 'page-01-before.png')
    deck = tmp_path / 'result.pptx'
    build_pptx(deck, (200, 100), [_sp('status', 4, 8, 80, 20, 'AXYZ')], {})
    (tmp_path / 'request.json').write_text(json.dumps({'sources': [source.name]}))
    ocr = tmp_path / 'ocr.json'
    # With 75 misses in 1,100 lines, recomputing the rate from 50 saved examples
    # would incorrectly put it above the 95% delivery threshold.
    lines = [{'text': text, 'bbox': [4, 8, 80, 20]} for text in ['ABCD'] * 75 + ['AXYZ'] * 1025]
    ocr.write_text(json.dumps({'lines': lines}))
    current = {'pages': [{'snapshot': {'path': str(source), 'source_sha256': digest(source)}}],
               'ocr': {'1': str(ocr)}, 'composition': {'artifacts': {'pptx': str(deck)},
               'files': {str(deck): digest(deck)}, 'office': {'office_directory': str(tmp_path)}}}
    audit = run_delivery_audit(RuntimeService(tmp_path.parent), RuntimeState(tmp_path), current,
                               tmp_path / 'audit', use_vlm=False)
    assert not audit['deterministic_passed']
    assert audit_is_current(audit, current['composition'])
    assert not audit_is_current({k:v for k,v in audit.items() if k != 'policy_sha256'}, current['composition'])
    assert {defect['category'] for defect in audit['critical_defects']} == {
        'low_non_logo_text_recall', 'severe_visual_divergence',
    }
    assert audit['pages'][0]['summary']['unmatched_ocr'][0]['ocr_text'] == 'ABCD'
    assert audit['pages'][0]['summary']['non_logo_line_recall'] == round(1025 / 1100, 4)


def test_short_data_labels_keep_their_words_and_whole_numeric_value():
    frame = [0, 0, 100, 20]
    for original, rendered, matches in [
        ('ABCD', 'ABCX', False), ('35%', '135%', False), ('5', '15', False),
        ('35%', '占比35%，同比12%', True), ('ABCD', '前缀 ABCD 后缀', True),
    ]:
        result = scorecard.text_metrics([{'class': 'text', 'name': 'label', 'text': rendered, 'bbox': frame}],
                                        [{'text': original, 'bbox': frame}])
        assert result['matched_lines'] == int(matches), (original, rendered)


def test_exploded_view_checks_actual_text_lines_inside_their_native_group(tmp_path):
    pptx = tmp_path / 'conflicts.pptx'
    shapes = [
        '<p:grpSp><p:grpSpPr/>'
        + _sp('card', 0, 0, 160, 70)
        + _sp('a', 8, 10, 100, 12, 'alpha')
        + _sp('b', 8, 30, 100, 12, 'beta')
        + '</p:grpSp>'
    ]
    build_pptx(pptx, (200, 120), shapes, {})
    before = scorecard.inspect_pptx(pptx, (200, 120))['exploded_view']
    assert before['text_on_text_overlap_count'] == before['severe_card_overflow_count'] == 0
    lines = {'a': [[8, 10, 100, 46]], 'b': [[10, 32, 105, 65]]}
    after = scorecard.inspect_pptx(pptx, (200, 120), office_lines=lines)['exploded_view']
    assert after['text_on_text_overlap_count'] == 1 and after['severe_card_overflow_names'] == ['b']

def test_unframed_group_with_separate_shape_and_label(tmp_path):
    pptx = tmp_path / 'ui.pptx'
    shapes = ['<p:grpSp><p:grpSpPr/>' + _sp('icon', 10, 10, 32, 32)
              + _sp('label', 56, 12, 60, 24, 'Label') + '</p:grpSp>']
    build_pptx(pptx, (160, 80), shapes, {})
    result = scorecard.inspect_pptx(pptx, (160, 80), office_lines={'label': [[56, 12, 60, 22]]})
    assert result['exploded_view']['severe_card_overflow_count'] == 0


def test_slide_background_blip_detects_only_contrasting_retained_ink(tmp_path):
    size = (200, 120)
    bg = np.full((120, 200, 4), 255, np.uint8)
    icon = np.zeros((36, 36, 4), np.uint8)
    icon[4:-4, 4:-4] = [15, 130, 90, 255]
    bg[24:52, 24:52] = [15, 130, 90, 255]
    bg[65:100, 60:150] = [2, 118, 143, 255]
    shapes = [
        _pic('icon', 'leaf', 20, 20, 36, 36),
        _pic('card', 'white', 110, 12, 62, 42),
        _sp('header', 60, 65, 90, 35).replace(
            '</p:spPr>', '<a:solidFill><a:srgbClr val="02768F"/></a:solidFill></p:spPr>'
        ),
    ]
    for clean in (False, True):
        package = tmp_path / f'source-{clean}.pptx'
        build_pptx(
            package,
            size,
            shapes,
            {
                'base': _png(np.full_like(bg, 255) if clean else bg),
                'icon': _png(icon),
                'card': _png(np.full((42, 62, 4), 255, np.uint8)),
            },
        )
        output = tmp_path / f'bg-{clean}.pptx'
        with zipfile.ZipFile(package) as src, zipfile.ZipFile(output, 'w') as dest:
            for part in src.namelist():
                data = src.read(part)
                if part == 'ppt/slides/slide1.xml':
                    data = data.replace(
                        b'<p:spTree>',
                        b'<p:bg><p:bgPr><a:blipFill><a:blip r:embed="base"/></a:blipFill></p:bgPr></p:bg><p:spTree>',
                    )
                dest.writestr(part, data)
        result = scorecard.inspect_pptx(output, size)['exploded_view']
        assert result['duplicate_backing_names'] == ([] if clean else ['leaf', 'header'])
        assert result['duplicate_backing_count'] == (0 if clean else 2)

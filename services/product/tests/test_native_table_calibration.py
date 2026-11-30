from copy import deepcopy
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from product.native_synthesis.table_calibration import propose_table_calibration


def test_confirmed_rendered_cell_uses_its_own_ink_and_preserves_the_original():
    source = np.full((110, 180, 3), 252, dtype=np.uint8)
    office = source.copy()
    for r in range(2):
        for glyph in range(4):
            x, y = 35 + glyph * 8, 25 + 25 * r
            source[y : y + 9, x : x + 4] = 32
            x, y = 32 + glyph * 7, 24 + 24 * r
            office[y : y + 9, x : x + 4] = 32
    ir = {
        'canvas': {'source_px': [180, 110], 'target_px': [180, 110]},
        'evidence': [{'id': 'source-cell', 'kind': 'text', 'text': 'ABCD\nEFGH', 'bbox': [35, 25, 28, 34]}],
        'nodes': [
            {
                'id': 'native',
                'type': 'table',
                'transparent_cells': True,
                'evidence_ids': ['source-cell'],
                'bbox': [24, 10, 130, 60],
                'rows': [['ABCD\nEFGH', 'ignored']],
                'column_tracks': [{'mode': 'fr', 'value': 1}, {'mode': 'fr', 'value': 1}],
                'row_heights': [60],
                'cell_styles': [
                    {
                        'row': 0,
                        'column': c,
                        'color': '202020',
                        'line_spacing_pt': 18,
                        'font_size_pt': 8,
                        'insets': [4, 0, 10, 0],
                    }
                    for c in (0, 1)
                ],
            }
        ],
    }
    incoming = deepcopy(ir)
    lines = {'native[1,1]': [[30, 20, 29, 15], [30, 44, 29, 15]]}
    default = propose_table_calibration(source, office, ir, lines)['native']
    assert all('character_spacing_pt' not in s for s in default['cell_styles'])
    replacement = propose_table_calibration(source, office, ir, lines, fit_spacing=True)['native']
    assert replacement['rows'] == incoming['nodes'][0]['rows']
    left, right = replacement['cell_styles']
    assert left['insets'] == [7, 0, 11, 0]
    assert left['character_spacing_pt'] == 0.75
    assert left['line_spacing_pt'] == 18.75
    assert right == ir['nodes'][0]['cell_styles'][1]
    assert ir == incoming
    assert propose_table_calibration(source, office, ir, {}) == {}
    assert propose_table_calibration(source, office, ir, {'native[1,1]': [[0, 0, 20, 10]] * 2}) == {}
    assert propose_table_calibration(office, office, ir, lines) == {}
    # A narrow cell has room for its measured indent, but tracking would wrap its last glyph.
    narrow = deepcopy(ir)
    narrow['nodes'][0]['column_tracks'] = [{'mode': 'fr', 'value': 40}, {'mode': 'fr', 'value': 90}]
    fitted = propose_table_calibration(source, office, narrow, lines)['native']['cell_styles'][0]
    assert 'character_spacing_pt' not in fitted and fitted['insets'][0] == 7
    ir['evidence'][0]['text'] = 'text from a different owner'
    assert propose_table_calibration(source, office, ir, lines) == {}


def test_transparent_table_requires_each_consumed_cell_in_its_own_slot():
    from product.native_synthesis.data_graphics import text_ownership

    measured = {'text_nodes': [dict(id='a', text='Loss'), dict(id='b', text='\u22121,200.50')]}
    table = dict(
        id='table',
        type='table',
        transparent_cells=True,
        rows=[['Loss', '-1,200.50']],
        evidence_ids=['ev-a', 'ev-b'],
    )
    ir = {'nodes': [table], 'evidence': [dict(id='ev-' + n['id'], kind='text') for n in measured['text_nodes']]}
    assert not text_ownership(measured, ir)[2]
    assert text_ownership(
        measured,
        ir,
        [{'cells': [{'name': 'table[1,1]', 'text': 'Loss'}, {'name': 'table[1,2]', 'text': '1,200.50'}]}],
    )[2] == {'b'}
    assert text_ownership(measured, {**ir, 'nodes': [dict(table, rows=[['-1,200.50', 'Loss']])]})[2] == {'a', 'b'}

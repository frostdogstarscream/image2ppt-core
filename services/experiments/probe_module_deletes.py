"""Delete a module in desktop PowerPoint and check the independent source rectangle."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys

import numpy as np
from PIL import Image
from win32com.client import DispatchEx

from probe_fields import box, intersects, named_shapes


def probe(slide, target, width, height):
    candidates = []
    for name, shape in named_shapes(slide.Shapes):
        if shape.Type not in (6, 13):
            continue
        bounds = box(shape, width, height)
        overlap = intersects(bounds, target)
        union = bounds[2] * bounds[3] + target[2] * target[3] - overlap
        if union > 0 and overlap / union >= 0.58:
            candidates.append((overlap / union, name, bounds, shape))
    return max(candidates, key=lambda item: item[0], default=None)


def run(deck, output, cases):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'product'))
    from product.resource_lease import lease
    output.mkdir(parents=True, exist_ok=True)
    deck_hash = hashlib.sha256(deck.read_bytes()).hexdigest()
    rows = []
    with lease('office'):
        app = DispatchEx('PowerPoint.Application')
        try:
            for index, (page, label, target, action, _) in enumerate(cases, 1):
                if action != 'delete':
                    continue
                folder = output / f'case-{index:02}'
                folder.mkdir(exist_ok=True)
                copy = folder / 'edit.pptx'
                shutil.copyfile(deck, copy)
                presentation = app.Presentations.Open(str(copy.resolve()), False, False, False)
                row = {'page': page, 'target': label, 'source_bounds': target, 'source_sha256': deck_hash,
                       'status': 'NO_TARGET_OBJECT'}
                rows.append(row)
                try:
                    slide = presentation.Slides(page)
                    winner = probe(slide, target, presentation.PageSetup.SlideWidth, presentation.PageSetup.SlideHeight)
                    if not winner:
                        continue
                    iou, name, bounds, shape = winner
                    shape_type = int(shape.Type)
                    slide.Export(str((folder / 'before.png').resolve()), 'PNG', 1672, 941)
                    shape.Delete()
                    presentation.Save()
                    presentation.Close()
                    presentation = None
                    presentation = app.Presentations.Open(str(copy.resolve()), True, False, False)
                    slide = presentation.Slides(page)
                    slide.Export(str((folder / 'after.png').resolve()), 'PNG', 1672, 941)
                    persisted = all(key != name for key, _ in named_shapes(slide.Shapes))
                    with Image.open(folder / 'before.png') as a, Image.open(folder / 'after.png') as b:
                        changed = np.abs(np.asarray(a.convert('RGB'), dtype=np.int16) -
                                         np.asarray(b.convert('RGB'), dtype=np.int16)).max(axis=2) > 8
                    x, y, w, h = target
                    total = int(changed.sum())
                    changed[max(0, int(y)-4):int(y+h)+5, max(0, int(x)-4):int(x+w)+5] = False
                    outside = int(changed.sum())
                    row.update(object=name, office_type=shape_type, selected_bounds=bounds, iou=iou,
                               changed_pixels=total, outside_pixels=outside, saved=persisted,
                               status='EDIT_OBSERVED' if persisted and total > 0 and outside == 0 else 'REVIEW_REQUIRED')
                finally:
                    if presentation is not None:
                        presentation.Close()
        finally:
            if app.Presentations.Count == 0:
                app.Quit()
    if hashlib.sha256(deck.read_bytes()).hexdigest() != deck_hash:
        raise RuntimeError('The input presentation changed during the edit probe.')
    (output / 'report.json').write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding='utf-8')
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('deck', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--cases', type=Path, required=True)
    args = parser.parse_args()
    print(run(args.deck, args.output, json.loads(args.cases.read_text(encoding='utf-8-sig'))))

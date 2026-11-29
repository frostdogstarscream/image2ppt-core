"""Run the pure-native slide reconstruction pipeline (`native_synthesis`) on local slide PNGs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'services/product'))
sys.path.insert(0, str(ROOT / 'services/planner/src'))
sys.path.insert(0, str(ROOT / 'services/vision/src'))
sys.path.insert(0, str(ROOT / 'services/windows'))

from product.native_synthesis import reconstruct_deck_native, unpack_slide_zip  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description='Pure-native slide reconstruction prototype runner')
    parser.add_argument('--inputs', nargs='*', default=[], help='Slide PNG paths to reconstruct')
    parser.add_argument('--zip', default='', help='Path to .zip archive of slide images')
    parser.add_argument('--donor-dir', default='', help='Optional directory of sibling slide PNGs for cleanplate transfer')
    parser.add_argument('--output', required=True, help='Output working/delivery directory')
    parser.add_argument('--no-review', action='store_true', help='Skip 1-shot VLM render review pass')
    parser.add_argument('--no-matting', action='store_true', help='Skip RMBG-2.0 hero matting')
    args = parser.parse_args()

    out_root = Path(args.output).resolve()
    inputs = [Path(p).resolve() for p in args.inputs]
    if args.zip:
        inputs.extend(unpack_slide_zip(args.zip, out_root / 'zip_inputs'))
    if not inputs:
        parser.error('Provide at least one image via --inputs or --zip')
    donors: list[Path] = []
    if args.donor_dir:
        dd = Path(args.donor_dir).resolve()
        if dd.is_dir():
            donors = sorted(p for p in dd.glob('*.png') if p.resolve() not in set(inputs))

    summary = reconstruct_deck_native(
        inputs,
        out_root,
        donor_pool_paths=tuple(donors),
        run_vlm_review=not args.no_review,
        use_matting=not args.no_matting,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

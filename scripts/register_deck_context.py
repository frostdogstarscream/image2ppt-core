"""Register a full deck context on 4090 `F:/i2oc/app/.runtime/deck-context/<deck_key>/`.

Allows grouped benchmark jobs (e.g. 2 pages per job) to share one coherent deck-wide visual overview.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def compute_deck_key(sha256_list: list[str]) -> str:
    joined = '|'.join(str(s).strip().lower() for s in sha256_list)
    return hashlib.sha256(joined.encode('utf-8')).hexdigest()[:16]


def resolve_manifest_pages(manifest_path: Path, project_root: Path, input_root: Path) -> list[tuple[int, Path, str]]:
    manifest = json.loads(manifest_path.read_text(encoding='utf-8-sig'))
    rows = manifest['pages']
    resolved: list[tuple[int, Path, str]] = []
    for idx, r in enumerate(rows, 1):
        p_num = int(r.get('page', idx))
        rel = r['path'] if 'path' in r else r['file']
        src_root = project_root if r.get('source_root') == 'project' else input_root
        path = (src_root / rel).resolve()
        if not path.is_file():
            raise FileNotFoundError(f'Missing deck source image: {path}')
        raw = path.read_bytes()
        resolved.append((p_num, path, sha256_bytes(raw)))
    return resolved


def register_deck_context(manifest_path: Path, project_root: Path, input_root: Path) -> dict:
    """Compute deck_key across all manifest pages and upload idempotently to 4090."""
    pages = resolve_manifest_pages(manifest_path, project_root, input_root)
    deck_key = compute_deck_key([sha for _, _, sha in pages])

    bundle_pages = []
    deck_meta_pages = []
    for deck_page, path, sha in pages:
        fname = f'{deck_page:02d}{path.suffix.lower() or ".png"}'
        raw = path.read_bytes()
        bundle_pages.append({
            'file': fname,
            'sha256': sha,
            'b64': base64.b64encode(raw).decode('ascii'),
        })
        deck_meta_pages.append({
            'deck_page': deck_page,
            'sha256': sha,
            'file': fname,
        })

    deck_json = {
        'schema': 'DeckContext/1',
        'deck_key': deck_key,
        'pages': deck_meta_pages,
    }

    ssh_key = Path.home() / '.ssh/aitoy_tts_4090_ed25519'
    remote_script = """
import base64, hashlib, json, sys
from pathlib import Path

payload = json.loads(sys.stdin.read())
deck_key = payload['deck_json']['deck_key']
deck_dir = Path(r'F:\\i2oc\\app\\.runtime\\deck-context') / deck_key
deck_dir.mkdir(parents=True, exist_ok=True)
actions = []

for item in payload['pages']:
    raw = base64.b64decode(item['b64'])
    if hashlib.sha256(raw).hexdigest() != item['sha256']:
        raise RuntimeError(f"Transport hash mismatch for {item['file']}")
    dst = deck_dir / item['file']
    if dst.is_file() and hashlib.sha256(dst.read_bytes()).hexdigest() == item['sha256']:
        actions.append({'file': item['file'], 'action': 'UNCHANGED', 'sha256': item['sha256'][:12]})
        continue
    tmp = dst.with_suffix(dst.suffix + '.tmp_reg')
    tmp.write_bytes(raw)
    tmp.replace(dst)
    actions.append({'file': item['file'], 'action': 'UPLOADED', 'sha256': item['sha256'][:12]})

deck_file = deck_dir / 'deck.json'
meta_bytes = json.dumps(payload['deck_json'], ensure_ascii=False, indent=2).encode('utf-8')
tmp_meta = deck_file.with_suffix('.tmp_meta.json')
tmp_meta.write_bytes(meta_bytes)
tmp_meta.replace(deck_file)

print(json.dumps({'status': 'OK', 'deck_key': deck_key, 'deck_dir': str(deck_dir), 'pages': actions}, indent=2))
"""
    script_b64 = base64.b64encode(remote_script.encode('utf-8')).decode('ascii')
    cmd = [
        'ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10',
        '-b', '10.36.154.44', '-i', str(ssh_key),
        'cmcc@10.36.154.54',
        f'F:\\i2oc\\venv\\Scripts\\python.exe -c "import base64;exec(base64.b64decode(\'{script_b64}\'))"',
    ]
    proc = subprocess.run(
        cmd,
        input=json.dumps({'deck_json': deck_json, 'pages': bundle_pages}),
        text=True,
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f'register_deck_context failed ({proc.returncode}): {proc.stderr}')
    return json.loads(proc.stdout)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--project-root', type=Path, default=ROOT)
    parser.add_argument('--input-root', type=Path, required=True)
    args = parser.parse_args()
    out = register_deck_context(args.manifest, args.project_root, args.input_root)
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

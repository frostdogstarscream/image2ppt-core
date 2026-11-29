"""Safe hash-verified sync of product/runtime/config/skill files to 4090 `F:/i2oc/app`.

Preserves live 8772/14100/GPU services, `.runtime` configs, credentials, and `jobs/`.
Backs up existing remote files under `F:/i2oc/backup-native-first/` before writing.
"""
from __future__ import annotations

import base64
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]

STATIC_SYNC_FILES = [
    'configs/fidelity_tolerance.json',
    'ppt-rebuild/src/reconstruction.py',
    'scripts/capabilities.mjs',
    'scripts/compile.mjs',
    'scripts/compose.mjs',
    'scripts/ir.mjs',
    'scripts/merge_native_batches.py',
    'scripts/run_native_synthesis.py',
    'scripts/pptx_xml.py',
    'scripts/scorecard.py',
    'scripts/slide.mjs',
    'services/experiments/native_region_metrics.py',
    'services/experiments/native_results.py',
    'services/experiments/run_native_benchmark.py',
    'services/experiments/worker.py',
    'services/product/compose_objects.mjs',
    'services/product/OPENCODE_RUNTIME.md',
    'services/product/PARALLEL_R10.md',
    'skills/image2ppt-runtime/SKILL.md',
    'AGENTS.md',
    'README.md',
    'skills/image2ppt/SKILL.md',
    'skills/image2ppt/references/parallel-product.md',
    'skills/image2ppt/references/slideir.md',
    '.agents/skills/image2ppt/SKILL.md',
    '.agents/skills/image2ppt/references/parallel-product.md',
    '.agents/skills/image2ppt/references/slideir.md',
    'skills/image2ppt-claude/SKILL.md',
    'skills/image2ppt-claude/references/slideir.md',
]


def discover_sync_files() -> list[str]:
    """Combine static non-product files with all Python modules under `services/product/product/`."""
    product_root = ROOT / 'services/product/product'
    product_py = sorted(
        p.relative_to(ROOT).as_posix()
        for p in product_root.rglob('*.py')
        if '__pycache__' not in p.parts and 'tests' not in p.parts
    )
    seen: set[str] = set()
    ordered: list[str] = []
    for rel in [*STATIC_SYNC_FILES, *product_py]:
        if rel not in seen:
            seen.add(rel)
            ordered.append(rel)
    return ordered


SYNC_FILES = discover_sync_files()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def main() -> int:
    ssh_key = Path.home() / '.ssh/aitoy_tts_4090_ed25519'
    bundle = []
    for rel in SYNC_FILES:
        local_p = ROOT / rel
        if not local_p.is_file():
            raise FileNotFoundError(f'Missing local file: {rel}')
        raw = local_p.read_bytes()
        bundle.append({
            'rel': rel,
            'sha256': sha256_bytes(raw),
            'b64': base64.b64encode(raw).decode('ascii'),
        })

    remote_script = """
import base64, hashlib, json, shutil, sys, time
from pathlib import Path

payload = json.loads(sys.stdin.read())
app_root = Path(r'F:\\i2oc\\app')
backup_root = Path(r'F:\\i2oc\\backup-native-first')
stamp = time.strftime('%Y%m%d-%H%M%S')
results = []

for item in payload['files']:
    rel = item['rel']
    raw = base64.b64decode(item['b64'])
    if hashlib.sha256(raw).hexdigest() != item['sha256']:
        raise RuntimeError(f'Transport hash mismatch for {rel}')
    dst = (app_root / rel).resolve()
    if not dst.is_relative_to(app_root.resolve()):
        raise RuntimeError(f'Escaped app_root: {rel}')
    if dst.is_file():
        old_sha = hashlib.sha256(dst.read_bytes()).hexdigest()
        if old_sha == item['sha256']:
            results.append({'rel': rel, 'action': 'UNCHANGED', 'sha256': old_sha[:12]})
            continue
        bkp = backup_root / stamp / rel
        bkp.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(dst, bkp)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + '.tmp_sync')
    tmp.write_bytes(raw)
    tmp.replace(dst)
    got_sha = hashlib.sha256(dst.read_bytes()).hexdigest()
    if got_sha != item['sha256']:
        raise RuntimeError(f'Post-write hash mismatch for {rel}')
    results.append({'rel': rel, 'action': 'UPDATED', 'sha256': got_sha[:12]})

print(json.dumps({'status': 'OK', 'results': results}, indent=2))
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
        input=json.dumps({'files': bundle}),
        text=True,
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        sys.stderr.write(proc.stderr)
        return proc.returncode
    print(proc.stdout)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

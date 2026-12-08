"""Export only project-owned sources and a Claude Code skill entry."""
import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path
from uuid import uuid4
from zipfile import ZIP_DEFLATED, ZipFile
from skill_files import skill_files

ROOT = Path(__file__).resolve().parents[1]
OWN_SOURCES = [
    "image2ppt.ps1", "image2ppt.sh",
    "scripts/runtime.mjs", "scripts/ir.mjs", "scripts/compile.mjs",
    "scripts/slide.mjs", "scripts/compose.mjs", "scripts/capabilities.mjs",
    "scripts/render.mjs", "scripts/export_batched.mjs", "scripts/merge_native_batches.py",
    "scripts/main.mjs", "scripts/prepare.py", "scripts/pptx_xml.py",
    "scripts/check_demo.mjs", "scripts/check_pixels.py",
    "tests/ir.test.mjs",
    "examples/synthetic/slideir.json", "examples/synthetic/source/page.png",
    "examples/synthetic/assets/visual.png",
]
for flavor in ('image2ppt','image2ppt-claude'):
    OWN_SOURCES.extend('skills/'+flavor+'/'+name for name in skill_files(ROOT/'skills'/flavor))

README = r"""# image2PPT source package

This package exports the fixed SlideIR compiler, synthetic fixtures and independently maintained Codex and Claude skill entries. It does not bundle proprietary runtime dependencies, GPU services, model credentials or the full product server.

Automatic reconstruction requires the complete repository and its Native 2.5D Synthesis Engine (`product.native_synthesis` and `product.native_worker`). The retired Gen 0–6 sources are available only from local archive tag `archive/pre-m7-legacy`.

Use image2ppt.ps1 on Windows (retain UTF-8 BOM) or image2ppt.sh in bash. Compile authored SlideIR using compile; assemble ordered pages using compose. Configure existing Node/Python/runtime dependencies via the documented environment variables or runtime.local.json. No proprietary libraries are redistributed.

The Claude skill is independently maintained in skills/image2ppt-claude and exported to .claude/skills/image2ppt. Codex source is skills/image2ppt. Synthetic fixtures establish compiler behavior, not customer-slide fidelity or Office acceptance.
"""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=ROOT / "exports")
    output_dir = parser.parse_args().output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    revision = "image2ppt-source-" + datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + uuid4().hex[:6]
    destination = output_dir / revision
    package = destination / "image2ppt"
    package.mkdir(parents=True, exist_ok=False)
    for name in OWN_SOURCES:
        source = ROOT / name
        source.resolve(strict=True).relative_to(ROOT.resolve())
        target = package / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(source.read_bytes())

    # The Claude Code entry has its own maintained source. Do not derive it from
    # the Codex skill by string substitution: that drifts silently whenever the
    # Codex wording moves, and it cannot express Claude-Code-specific guidance.
    claude_source = ROOT / "skills/image2ppt-claude"
    claude = package / ".claude/skills/image2ppt"
    for name in skill_files(claude_source):
        target = claude / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((claude_source / name).read_bytes())
    (package / "README.md").write_text(README, encoding="utf-8", newline="\n")
    example = {"node_modules": "C:/path/to/existing/node_modules",
               "python": "C:/path/to/python.exe",
               "presentations_skill": "C:/path/to/existing/presentations/skills/presentations"}
    (package / "runtime.local.example.json").write_text(json.dumps(example, indent=2) + "\n", encoding="utf-8")
    (package / ".gitignore").write_text(".runtime/\n.build/\nruns/\noutputs/\n__pycache__/\nruntime.local.json\nexamples/**/outputs/\n", encoding="utf-8")

    payload = sorted(p for p in package.rglob("*") if p.is_file())
    manifest = {"package_kind": "source-only-with-claude-code-entry",
                "engine_included": False, "model_credentials_included": False,
                "files": [{"path": p.relative_to(package).as_posix(), "bytes": p.stat().st_size,
                           "sha256": hashlib.sha256(p.read_bytes()).hexdigest()} for p in payload]}
    (package / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    archive = output_dir / (revision + ".zip")
    with ZipFile(archive, "x", compression=ZIP_DEFLATED) as bundle:
        for item in sorted(p for p in package.rglob("*") if p.is_file()):
            bundle.write(item, item.relative_to(destination).as_posix())
    with ZipFile(archive) as bundle:
        assert bundle.testzip() is None, "ZIP CRC check failed"
        expected = {"image2ppt/" + entry["path"] for entry in manifest["files"]}
        expected.add("image2ppt/manifest.json")
        assert set(bundle.namelist()) == expected, "Unexpected files in archive"
        for entry in manifest["files"]:
            assert hashlib.sha256(bundle.read("image2ppt/" + entry["path"])).hexdigest() == entry["sha256"]
    print(json.dumps({"archive": str(archive), "package_root": str(package),
                      "files": len(manifest["files"]) + 1, "bytes": archive.stat().st_size,
                      "sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
                      "crc_and_manifest_passed": True}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

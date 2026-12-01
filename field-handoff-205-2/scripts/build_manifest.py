#!/usr/bin/env python3
"""Build MANIFEST.json for the GSB-205-2 handoff package.

Hashes every deliverable file (excluding this manifest itself and Python
caches) so the archived calibration v1, frozen route P-205, records, plates,
scripts and the SnowSection library can be checked for tampering/completeness
by the next shift or the third-ruler re-check.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SKIP_NAMES = {"MANIFEST.json"}
SKIP_PARTS = {"__pycache__", ".pytest_cache"}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_info():
    try:
        branch = subprocess.run(["git", "-C", "/workspace", "rev-parse", "--abbrev-ref", "HEAD"],
                                capture_output=True, text=True, timeout=10).stdout.strip()
        commit = subprocess.run(["git", "-C", "/workspace", "rev-parse", "HEAD"],
                                capture_output=True, text=True, timeout=10).stdout.strip()
        return {"branch": branch, "commit": commit}
    except Exception as exc:  # pragma: no cover
        return {"error": str(exc)}


def main():
    files = []
    for path in sorted(ROOT.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(ROOT)
        if any(part in SKIP_PARTS for part in rel.parts):
            continue
        if rel.name in SKIP_NAMES:
            continue
        files.append({
            "path": rel.as_posix(),
            "sha256": sha256_file(path),
            "size_bytes": path.stat().st_size,
        })
    manifest = {
        "schema": "gsb205-package-manifest-v1",
        "package": "field-handoff-205-2",
        "task": "GSB-SOLO-205-2",
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git": git_info(),
        "headline": "Dual-ruler joint calibration v1 (theta 87..93 deg); frozen route P-205 "
                    "guaranteed <= 140 mm with joint upper bound 136.127 mm; ambiguous mileages "
                    "55/56/57/58 mm marked on the original sheet; third-ruler recheck supported.",
        "file_count": len(files),
        "files": files,
    }
    out = ROOT / "MANIFEST.json"
    out.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    total = sum(f["size_bytes"] for f in files)
    print(f"MANIFEST.json written: {len(files)} files, {total/1e6:.2f} MB total")
    for f in files:
        print(f"  {f['sha256'][:12]}  {f['size_bytes']:>9}  {f['path']}")


if __name__ == "__main__":
    main()

"""Build and verify the ModalityMap v1.0.0 release bundle (P060, T012).

Usage (from the repository root):

    uv run python scripts/verify_release.py build
    uv run python scripts/verify_release.py verify

``build`` writes, under ``release/`` (gitignored; the bundle is a build
artifact, not source):

- ``modalitymap-<version>-source.zip`` — every git-tracked file, sorted
  entries, fixed 1980-01-01 timestamps, under a ``modalitymap-<version>/``
  prefix, so rebuilding from the same tree yields the same bytes;
- ``MANIFEST.json`` and ``source_manifest.csv`` — path, size, SHA-256 and
  role for every tracked file, plus the zip digest;
- ``SHA256SUMS`` — digests for the zip, both manifests, ``uv.lock`` and
  the report schema (``sha256sum -c`` compatible, paths relative to the
  repository root).

``verify`` re-checks the bundle against the working tree and fails
(non-zero exit, one line per problem) on any mismatch: manifest vs
files on disk, zip entries vs manifest, SHA256SUMS vs files, required
files present (schema, THIRD_PARTY_NOTICES.md, evidence), no forbidden
paths in the zip (.venv, caches, data files), THIRD_PARTY_NOTICES.md
covering every package in ``uv.lock``, and version consistency
(pyproject version == ``modalitymap.__version__`` == zip filename ==
RELEASE_NOTES heading, with the report schema named
``modalitymap.report/v<major>``).

This script is packaging tooling only; it imports no ModalityMap
business logic and reads ``__version__`` as text so it also works on an
extracted source tree without an installed environment.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import re
import subprocess
import sys
import zipfile
from pathlib import Path

REQUIRED_FILES = (
    "README.md",
    "LICENSE",
    "THIRD_PARTY_NOTICES.md",
    "pyproject.toml",
    "uv.lock",
    "schemas/modalitymap.report.v1.schema.json",
    "docs/USER_GUIDE.md",
    "docs/HOW_TO_REPRODUCE.md",
    "docs/RELEASE_NOTES.md",
    "docs/SOURCES.md",
    "docs/ENVIRONMENT.md",
    "evidence/benchmark_10k.json",
    "evidence/scenarios_1000_summary.json",
    "evidence/q01_q10_checklist.md",
    "scripts/verify_release.py",
)
FORBIDDEN_PARTS = {".git", ".venv", "__pycache__", ".mypy_cache", ".pytest_cache",
                   ".ruff_cache", ".hypothesis", "release", "reports", "outputs"}
FORBIDDEN_SUFFIXES = (".h5ad", ".h5mu", ".pyc", ".whl")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def file_role(path: str) -> str:
    if path.startswith("src/"):
        return "source"
    if path.startswith("tests/"):
        return "test"
    if path.startswith("docs/") or path in {"README.md", "THIRD_PARTY_NOTICES.md"}:
        return "documentation"
    if path.startswith("evidence/"):
        return "evidence"
    if path.startswith("schemas/"):
        return "schema"
    if path.startswith("scripts/"):
        return "script"
    if path in {"pyproject.toml", "uv.lock", ".gitignore", ".streamlit/config.toml"}:
        return "configuration"
    if path == "LICENSE":
        return "license"
    return "other"


def tracked_files(root: Path) -> list[str]:
    """Git-tracked files, or a filtered walk on an extracted tree."""
    try:
        out = subprocess.run(
            ["git", "-C", str(root), "ls-files"],
            capture_output=True, text=True, check=True, timeout=60,
        ).stdout
        files = [line for line in out.splitlines() if line]
        if files:
            return sorted(files)
    except (OSError, subprocess.SubprocessError):
        pass
    files = []
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(root).as_posix()
        if any(part in FORBIDDEN_PARTS for part in rel.split("/")):
            continue
        if rel.endswith(FORBIDDEN_SUFFIXES):
            continue
        files.append(rel)
    return files


def read_version(root: Path) -> str:
    pyproject = (root / "pyproject.toml").read_text(encoding="utf-8")
    match = re.search(r'(?m)^version\s*=\s*"([^"]+)"', pyproject)
    if not match:
        raise SystemExit("verify_release: no version in pyproject.toml")
    return match.group(1)


def manifest_entries(root: Path, files: list[str]) -> list[dict[str, object]]:
    entries = []
    for rel in files:
        data = (root / rel).read_bytes()
        entries.append({
            "path": rel,
            "size_bytes": len(data),
            "sha256": sha256_bytes(data),
            "file_role": file_role(rel),
        })
    return entries


def build(root: Path, release_dir: Path) -> int:
    version = read_version(root)
    files = tracked_files(root)
    entries = manifest_entries(root, files)
    release_dir.mkdir(parents=True, exist_ok=True)
    zip_name = f"modalitymap-{version}-source.zip"
    zip_path = release_dir / zip_name
    prefix = f"modalitymap-{version}/"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED,
                         compresslevel=9) as archive:
        for rel in files:  # already sorted: deterministic entry order
            info = zipfile.ZipInfo(prefix + rel, date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            archive.writestr(info, (root / rel).read_bytes())
    zip_data = zip_path.read_bytes()
    try:
        head = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            capture_output=True, text=True, check=True, timeout=60,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        head = None
    manifest = {
        "project": "P060 ModalityMap",
        "version": version,
        "git_head": head,
        "file_count": len(entries),
        "files": entries,
        "zip": {
            "path": f"release/{zip_name}",
            "size_bytes": len(zip_data),
            "sha256": sha256_bytes(zip_data),
            "entry_prefix": prefix,
        },
    }
    manifest_path = release_dir / "MANIFEST.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    csv_path = release_dir / "source_manifest.csv"
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(["path", "size_bytes", "sha256", "file_role"])
    for entry in entries:
        writer.writerow([entry["path"], entry["size_bytes"],
                         entry["sha256"], entry["file_role"]])
    csv_path.write_text(buffer.getvalue(), encoding="utf-8")
    sums_targets = [
        f"release/{zip_name}",
        "release/MANIFEST.json",
        "release/source_manifest.csv",
        "uv.lock",
        "schemas/modalitymap.report.v1.schema.json",
    ]
    lines = [
        f"{sha256_bytes((root / rel).read_bytes())}  {rel}" for rel in sums_targets
    ]
    (release_dir / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"built release/{zip_name}: {len(entries)} files, "
          f"{len(zip_data)} bytes, sha256 {sha256_bytes(zip_data)}")
    print("built release/MANIFEST.json, release/source_manifest.csv, release/SHA256SUMS")
    return 0


def verify(root: Path, release_dir: Path) -> int:
    problems: list[str] = []
    version = read_version(root)
    files = tracked_files(root)
    entries = {str(e["path"]): e for e in manifest_entries(root, files)}

    for rel in REQUIRED_FILES:
        if rel not in entries:
            problems.append(f"required file missing from tracked tree: {rel}")

    # Version consistency.
    init_text = (root / "src/modalitymap/__init__.py").read_text(encoding="utf-8")
    match = re.search(r'__version__\s*=\s*"([^"]+)"', init_text)
    if not match or match.group(1) != version:
        problems.append(f"__version__ {match.group(1) if match else None!r} "
                        f"!= pyproject version {version!r}")
    notes = (root / "docs/RELEASE_NOTES.md").read_text(encoding="utf-8")
    if f"v{version}" not in notes:
        problems.append(f"docs/RELEASE_NOTES.md does not mention v{version}")
    schema = json.loads(
        (root / "schemas/modalitymap.report.v1.schema.json").read_text(encoding="utf-8")
    )
    major = version.split(".")[0]
    if schema.get("$id") != f"modalitymap.report/v{major}":
        problems.append(f"schema $id {schema.get('$id')!r} != "
                        f"'modalitymap.report/v{major}' for version {version}")
    config_text = (root / "src/modalitymap/config.py").read_text(encoding="utf-8")
    if f'REPORT_SCHEMA_NAME = "modalitymap.report/v{major}"' not in config_text:
        problems.append("config REPORT_SCHEMA_NAME does not match schema $id")

    # THIRD_PARTY_NOTICES covers every uv.lock package.
    lock_text = (root / "uv.lock").read_text(encoding="utf-8")
    lock_names = sorted(set(re.findall(r'(?m)^name = "([^"]+)"', lock_text)))
    notices = (root / "THIRD_PARTY_NOTICES.md").read_text(encoding="utf-8").lower()
    for name in lock_names:
        if name.lower() not in notices:
            problems.append(f"THIRD_PARTY_NOTICES.md missing lock package: {name}")

    # Evidence JSON parses.
    for rel in ("evidence/benchmark_10k.json", "evidence/scenarios_1000_summary.json"):
        try:
            json.loads((root / rel).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            problems.append(f"evidence does not parse: {rel}: {exc}")

    # Manifest vs tree.
    manifest_path = release_dir / "MANIFEST.json"
    zip_name = f"modalitymap-{version}-source.zip"
    zip_path = release_dir / zip_name
    if not manifest_path.is_file():
        problems.append("release/MANIFEST.json missing (run build first)")
        manifest = {}
    else:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest:
        if manifest.get("version") != version:
            problems.append("MANIFEST.json version mismatch")
        listed = {str(e["path"]): e for e in manifest.get("files", [])}
        if set(listed) != set(entries):
            problems.append(
                f"MANIFEST file set != tracked tree "
                f"(only in manifest: {sorted(set(listed) - set(entries))[:5]}, "
                f"only in tree: {sorted(set(entries) - set(listed))[:5]})"
            )
        for rel, entry in listed.items():
            actual = entries.get(rel)
            if actual and (entry.get("sha256") != actual["sha256"]
                           or entry.get("size_bytes") != actual["size_bytes"]):
                problems.append(f"MANIFEST hash/size mismatch: {rel}")

    # Zip vs manifest/tree, forbidden paths.
    if not zip_path.is_file():
        problems.append(f"release/{zip_name} missing (run build first)")
    else:
        prefix = f"modalitymap-{version}/"
        with zipfile.ZipFile(zip_path) as archive:
            names = archive.namelist()
            if names != sorted(names):
                problems.append("zip entries are not sorted")
            stripped = []
            for name in names:
                if not name.startswith(prefix):
                    problems.append(f"zip entry outside prefix: {name}")
                    continue
                rel = name[len(prefix):]
                stripped.append(rel)
                if any(part in FORBIDDEN_PARTS for part in rel.split("/")):
                    problems.append(f"forbidden path in zip: {rel}")
                if rel.endswith(FORBIDDEN_SUFFIXES):
                    problems.append(f"forbidden suffix in zip: {rel}")
                data = archive.read(name)
                actual = entries.get(rel)
                if actual is None:
                    problems.append(f"zip entry not in tracked tree: {rel}")
                elif sha256_bytes(data) != actual["sha256"]:
                    problems.append(f"zip entry hash mismatch vs tree: {rel}")
            if sorted(stripped) != sorted(entries):
                problems.append("zip entry set != tracked tree file set")
        if manifest.get("zip", {}).get("sha256") != sha256_bytes(zip_path.read_bytes()):
            problems.append("MANIFEST zip sha256 mismatch")

    # SHA256SUMS vs files.
    sums_path = release_dir / "SHA256SUMS"
    if not sums_path.is_file():
        problems.append("release/SHA256SUMS missing (run build first)")
    else:
        for line in sums_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            digest, _, rel = line.partition("  ")
            target = root / rel.strip()
            if not target.is_file():
                problems.append(f"SHA256SUMS target missing: {rel}")
            elif sha256_bytes(target.read_bytes()) != digest.strip():
                problems.append(f"SHA256SUMS mismatch: {rel}")

    if problems:
        print(f"verify_release: FAIL ({len(problems)} problem(s))")
        for problem in problems:
            print(f"  - {problem}")
        return 1
    print(f"verify_release: PASS (version {version}, {len(entries)} tracked files, "
          f"{len(lock_names)} lock packages in notices)")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("build", "verify"))
    parser.add_argument("--root", type=Path, default=Path.cwd(),
                        help="repository root (default: current directory)")
    parser.add_argument("--release-dir", type=Path, default=None,
                        help="bundle directory (default: <root>/release)")
    args = parser.parse_args(argv)
    root = args.root.resolve()
    release_dir = (args.release_dir or root / "release").resolve()
    if args.command == "build":
        return build(root, release_dir)
    return verify(root, release_dir)


if __name__ == "__main__":
    sys.exit(main())

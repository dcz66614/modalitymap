"""R1 P3-03: verify_release hardening (notices rows, sums coverage,
manifest/csv cross-check, SHA256SUMS.txt name)."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "scripts" / "verify_release.py"


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location("verify_release", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["verify_release"] = module
    spec.loader.exec_module(module)
    return module


verify_release = _load()

LOCK = """
[[package]]
name = "alpha"
version = "1.2.3"

[[package]]
name = "beta-pkg"
version = "0.1"
"""

NOTICES = """# Notices

alpha and beta-pkg are mentioned in prose here.

| Package | Version | License | Role |
|---|---|---|---|
| alpha | 1.2.3 | MIT | transitive |
| beta-pkg | 0.1 | BSD-3-Clause | transitive |
"""


def test_notices_rows_pass_when_complete() -> None:
    assert verify_release.notices_problems(LOCK, NOTICES) == []


def test_notices_prose_mention_does_not_count() -> None:
    notices = NOTICES.replace("| beta-pkg | 0.1 | BSD-3-Clause | transitive |\n", "")
    problems = verify_release.notices_problems(LOCK, notices)
    assert problems == ["THIRD_PARTY_NOTICES.md missing table row: beta-pkg"]


def test_notices_wrong_version_or_missing_license_fails() -> None:
    wrong = NOTICES.replace("| alpha | 1.2.3 |", "| alpha | 9.9.9 |")
    assert verify_release.notices_problems(LOCK, wrong)
    no_license = NOTICES.replace("| alpha | 1.2.3 | MIT |", "| alpha | 1.2.3 | - |")
    assert verify_release.notices_problems(LOCK, no_license)


def test_real_notices_cover_real_lock() -> None:
    lock_text = (REPO_ROOT / "uv.lock").read_text(encoding="utf-8")
    notices_text = (REPO_ROOT / "THIRD_PARTY_NOTICES.md").read_text(encoding="utf-8")
    assert verify_release.notices_problems(lock_text, notices_text) == []


@pytest.fixture(scope="module")
def built_release(tmp_path_factory: pytest.TempPathFactory) -> Path:
    release_dir = tmp_path_factory.mktemp("release")
    assert verify_release.build(REPO_ROOT, release_dir) == 0
    return release_dir


def test_build_writes_sha256sums_txt_and_verify_passes(
    built_release: Path,
) -> None:
    assert (built_release / "SHA256SUMS.txt").is_file()
    assert not (built_release / "SHA256SUMS").exists()
    assert verify_release.verify(REPO_ROOT, built_release) == 0


def test_truncated_sums_fails(built_release: Path, tmp_path: Path) -> None:
    import shutil

    release_dir = tmp_path / "release"
    shutil.copytree(built_release, release_dir)
    sums = release_dir / "SHA256SUMS.txt"
    lines = sums.read_text(encoding="utf-8").splitlines()
    sums.write_text("\n".join(lines[:-1]) + "\n", encoding="utf-8")
    problems = verify_release.sums_problems(
        REPO_ROOT, release_dir, verify_release.read_version(REPO_ROOT)
    )
    assert any("missing expected entry" in problem for problem in problems)
    assert verify_release.verify(REPO_ROOT, release_dir) == 1


def test_manifest_csv_mismatch_fails(built_release: Path, tmp_path: Path) -> None:
    import shutil

    release_dir = tmp_path / "release"
    shutil.copytree(built_release, release_dir)
    manifest = json.loads((release_dir / "MANIFEST.json").read_text(encoding="utf-8"))
    csv_path = release_dir / "source_manifest.csv"
    text = csv_path.read_text(encoding="utf-8")
    first = manifest["files"][0]
    tampered = text.replace(str(first["size_bytes"]), str(first["size_bytes"] + 1), 1)
    assert tampered != text
    csv_path.write_text(tampered, encoding="utf-8")
    problems = verify_release.manifest_csv_problems(release_dir, manifest)
    assert any("row mismatch" in problem for problem in problems)
    assert verify_release.verify(REPO_ROOT, release_dir) == 1

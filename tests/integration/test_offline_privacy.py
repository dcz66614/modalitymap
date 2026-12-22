"""Offline / privacy evidence (P060, T010; Q07/Q08).

Two runtime checks, both on synthetic presets only:

* Socket creation is blocked (``socket.socket`` and
  ``socket.create_connection`` record every attempt and raise) while
  the full pipeline + export and the CLI ``demo`` command run. The
  attempt list must stay empty: the core preflight and report
  rendering make no network attempt at all, loopback included.
* The default CLI demo export bundle (aggregate-only, no
  ``--include-row-ids``) is grepped byte-for-byte for every fixture
  raw cell ID and donor value; none may appear in any exported file,
  and ``observations.csv`` must not exist.

The UI source-level offline check (no external URLs, no
requests/urllib/socket/httpx imports anywhere in ``ui/``) already
exists from T009 as
``tests/unit/test_charts.py::test_ui_sources_are_offline`` and is
deliberately not duplicated here; this file covers the runtime
behaviour of the core/CLI/export path.
"""

from __future__ import annotations

import re
import socket
from pathlib import Path
from typing import Any

import pytest

from modalitymap.cli import main as cli_main
from modalitymap.core.coverage import compute_batch_coverage
from modalitymap.core.identity import build_identity_keys
from modalitymap.core.metadata import audit_metadata
from modalitymap.core.pairing import analyze_pairing
from modalitymap.report import build_report, export_report
from modalitymap.synthetic.presets import get_preset


class _SocketBlocker:
    """Record-and-raise stand-ins for socket creation entry points."""

    def __init__(self) -> None:
        self.attempts: list[str] = []

    def blocked_socket(self, *args: Any, **kwargs: Any) -> Any:
        self.attempts.append(f"socket.socket{args!r}")
        raise OSError("network access blocked by offline/privacy test")

    def blocked_create_connection(self, *args: Any, **kwargs: Any) -> Any:
        self.attempts.append(f"socket.create_connection{args!r}")
        raise OSError("network access blocked by offline/privacy test")

    def install(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(socket, "socket", self.blocked_socket)
        monkeypatch.setattr(
            socket, "create_connection", self.blocked_create_connection
        )


def test_pipeline_and_export_make_no_socket_attempt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    blocker = _SocketBlocker()
    blocker.install(monkeypatch)

    # MM-F exercises metadata conflicts/drift through the export path.
    scenario = get_preset("MM-F")
    inputs = [scenario.tables[m].to_modality_input() for m in scenario.modalities]
    config = scenario.run_config()
    index = build_identity_keys(inputs, config.identity)
    pairing = analyze_pairing(index)
    metadata = audit_metadata(inputs, index, config.shared_field_map)
    coverage = compute_batch_coverage(
        inputs, index, pairing, config.strata_field_map
    )
    report = build_report(pairing, metadata, coverage, index, config)
    manifest = export_report(report, tmp_path / "bundle")

    assert blocker.attempts == []
    assert {path.name for path in manifest.files} == {
        "report.json",
        "pairwise_matrix.csv",
        "membership_patterns.csv",
        "batch_coverage.csv",
        "metadata_conflicts.csv",
        "index.html",
    }


def test_cli_demo_makes_no_socket_attempt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    blocker = _SocketBlocker()
    blocker.install(monkeypatch)

    out = tmp_path / "MM-B"
    exit_code = cli_main(
        ["demo", "--preset", "MM-B", "--seed", "20261129", "--out", str(out)]
    )

    assert exit_code == 0
    assert blocker.attempts == []
    assert (out / "report.json").is_file()


def test_default_demo_bundle_contains_no_raw_ids_or_donor_values(
    tmp_path: Path,
) -> None:
    # MM-F donor values include the distinctive d9 conflict value;
    # cell IDs are C001..C004 in every modality.
    scenario = get_preset("MM-F")
    out = tmp_path / "MM-F"
    exit_code = cli_main(
        ["demo", "--preset", "MM-F", "--seed", "20261129", "--out", str(out)]
    )
    assert exit_code == 0
    assert not (out / "observations.csv").exists()

    cell_ids = {
        str(name)
        for modality in scenario.modalities
        for name in scenario.tables[modality].obs_names
    }
    donor_values = {
        str(value)
        for modality in scenario.modalities
        for value in scenario.tables[modality].obs["donor_id"].tolist()
        if isinstance(value, str)
    }
    assert cell_ids == {"C001", "C002", "C003", "C004"}
    assert donor_values == {"d1", "d2", "d3", "d9"}

    bundle_files = sorted(path for path in out.iterdir() if path.is_file())
    assert bundle_files, "demo export bundle is empty"
    for path in bundle_files:
        payload = path.read_bytes()
        # Raw cell IDs: exact byte grep over every exported file.
        for cell_id in cell_ids:
            assert cell_id.encode() not in payload, (
                f"raw cell ID {cell_id!r} leaked into {path.name}"
            )
        # Donor values are short (d1..d9); grep them as whole tokens
        # so unrelated substrings (e.g. CSS hex colours) cannot
        # false-positive, while any real exported value -- which
        # would appear as a CSV/JSON/HTML token -- is caught.
        text = payload.decode("utf-8")
        for donor in donor_values:
            assert not re.search(rf"(?<![A-Za-z0-9]){re.escape(donor)}(?![A-Za-z0-9])", text), (
                f"donor value {donor!r} leaked into {path.name}"
            )
        # No external references in the offline bundle either.
        assert b"http://" not in payload, path.name
        assert b"https://" not in payload, path.name

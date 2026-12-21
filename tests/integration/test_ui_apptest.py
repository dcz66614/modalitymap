"""Streamlit AppTest integration tests for the UI (P060, T009).

Drives the real ``ui/app.py`` headlessly: initial load, demo MM-B run
against preset truth, expectation switch to fully_paired, the
include-row-ids export opt-in, and the missing-file error path.
Synthetic demo data only; the one filesystem path used points at a
nonexistent file inside a pytest tmp dir.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from streamlit.testing.v1 import AppTest

APP_PATH = (
    Path(__file__).resolve().parents[2]
    / "src"
    / "modalitymap"
    / "ui"
    / "app.py"
)

_TIMEOUT = 60


def _load() -> AppTest:
    return AppTest.from_file(str(APP_PATH), default_timeout=_TIMEOUT).run()


def _by_key(elements: Any, key: str) -> Any:
    for element in elements:
        if element.key == key:
            return element
    raise AssertionError(f"no element with key {key!r}")


def _run_mm_b(at: AppTest) -> AppTest:
    _by_key(at.selectbox, "demo_preset").set_value("MM-B").run()
    assert not at.exception
    _by_key(at.button, "run_button").click().run()
    assert not at.exception
    return at


def test_app_loads_without_running_anything() -> None:
    at = _load()
    assert not at.exception
    assert not at.error
    # Nothing runs until Run is clicked: no report in session state.
    assert "mm_report" not in at.session_state


def test_demo_mm_b_run_matches_preset_truth() -> None:
    at = _run_mm_b(_load())
    assert not at.error
    report = at.session_state["mm_report"]
    assert report["counts"]["union"] == 8
    assert report["counts"]["all_modalities_intersection"] == 2
    assert report["counts"]["complete"] == 2
    assert report["counts"]["orphan_expected"] == 0
    assert report["privacy"]["raw_ids_included"] is False

    metrics = {metric.label: metric.value for metric in at.metric}
    assert metrics["Union"] == "8"
    assert metrics["All-modality intersection"] == "2"
    assert metrics["Raw observations · rna"] == "5"
    assert metrics["Raw observations · atac"] == "5"
    assert metrics["Raw observations · protein"] == "5"

    download_labels = [button.label for button in at.download_button]
    assert download_labels == [
        "Download report.json",
        "Download pairwise_matrix.csv",
        "Download membership_patterns.csv",
        "Download batch_coverage.csv",
        "Download metadata_conflicts.csv",
        "Download index.html",
    ]


def test_switch_expectation_to_fully_paired_flags_orphans() -> None:
    at = _run_mm_b(_load())
    _by_key(at.selectbox, "expectation").set_value("fully_paired").run()
    assert not at.exception
    _by_key(at.button, "run_button").click().run()
    assert not at.exception
    assert not at.error
    report = at.session_state["mm_report"]
    assert report["expectation"] == "fully_paired"
    # MM-B: 3 partial + 3 modality-only = 6 orphan-expected.
    assert report["counts"]["orphan_expected"] == 6
    metrics = {metric.label: metric.value for metric in at.metric}
    assert metrics["Orphan-expected"] == "6"


def test_include_row_ids_adds_observations_download() -> None:
    at = _load()
    _by_key(at.checkbox, "include_row_ids").set_value(True).run()
    assert not at.exception
    # The privacy warning appears as soon as the box is checked.
    assert any("Privacy warning" in warning.value for warning in at.warning)
    _run_mm_b(at)
    report = at.session_state["mm_report"]
    assert report["privacy"]["raw_ids_included"] is True
    download_labels = [button.label for button in at.download_button]
    assert "Download observations.csv" in download_labels
    assert len(download_labels) == 7


def test_missing_h5mu_path_shows_error_without_exception(tmp_path: Path) -> None:
    at = _load()
    _by_key(at.selectbox, "input_mode").set_value("Local .h5mu path").run()
    assert not at.exception
    # Local mode starts from CLI defaults, not the demo preset's fields.
    assert _by_key(at.text_input, "shared_fields").value == ""
    assert _by_key(at.text_input, "strata_key").value == ""
    missing = tmp_path / "does-not-exist.h5mu"
    _by_key(at.text_input, "h5mu_path").set_value(str(missing)).run()
    _by_key(at.button, "run_button").click().run()
    assert not at.exception
    assert len(at.error) == 1
    assert "[MM_INPUT_FILE_NOT_FOUND]" in at.error[0].value
    assert "mm_report" not in at.session_state

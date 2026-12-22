"""Streamlit AppTest integration tests for the UI (P060, T009).

Drives the real ``ui/app.py`` headlessly: initial load, demo MM-B run
against preset truth, expectation switch to fully_paired, the
include-row-ids export opt-in, the missing-file error path, and the
FIX-P060-04 markdown-injection regression (a modality/field name
carrying markdown image syntax must render inert). Synthetic data
only; filesystem paths point inside a pytest tmp dir.
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from modalitymap.ui.components import _joined, escape_markdown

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

    # Labels are markdown-rendered, so file names arrive escaped
    # (FIX-P060-04); they render back as the plain file names.
    download_labels = [button.label for button in at.download_button]
    assert download_labels == [
        "Download report\\.json",
        "Download pairwise\\_matrix\\.csv",
        "Download membership\\_patterns\\.csv",
        "Download batch\\_coverage\\.csv",
        "Download metadata\\_conflicts\\.csv",
        "Download index\\.html",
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
    assert "Download observations\\.csv" in download_labels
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


# ---------------------------------------------------------------------------
# FIX-P060-04: markdown injection through untrusted names (P1-01)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "escaped"),
    [
        ("plain rna", "plain rna"),
        ("[link](target)", "\\[link\\]\\(target\\)"),
        ("![x](img.png)", "\\!\\[x\\]\\(img\\.png\\)"),
        ("`code`", "\\`code\\`"),
        ("**bold** __also__", "\\*\\*bold\\*\\* \\_\\_also\\_\\_"),
        ("<b>html</b>", "\\<b\\>html\\<\\/b\\>"),
        ("a|b", "a\\|b"),
        ("~strike~ #head", "\\~strike\\~ \\#head"),
        (":red[colored]", "\\:red\\[colored\\]"),
        ("back\\slash", "back\\\\slash"),
        ("line one\n# heading", "line one \\# heading"),
        ("sample_id", "sample\\_id"),
    ],
)
def test_escape_markdown_neutralizes_metacharacters(
    raw: str, escaped: str
) -> None:
    assert escape_markdown(raw) == escaped


def _write_h5ad(path: Path, obs: pd.DataFrame) -> Path:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ad.AnnData(
            X=np.zeros((len(obs), 2), dtype=np.float32), obs=obs
        ).write_h5ad(path)
    return path


def test_markdown_image_names_render_inert(tmp_path: Path) -> None:
    """A crafted modality/field name must not reach markdown raw.

    Regression for T011 P1-01: disjoint modalities put the modality
    name in a diagnostic line, and a type-drifting shared field puts
    the field name in a limitations note; both used to render via
    ``st.markdown`` unescaped, so opening the UI would fetch the
    attacker's image URL. The report dict keeps the raw names; only
    the rendered elements are escaped.
    """
    hostile_modality = "![x](https://tracker.example/pixel.png)"
    # No "/" in the field name: HDF5 keys cannot contain slashes, so
    # a real obs column cannot carry a full URL -- image syntax with
    # a relative target is the strongest form a file can plant.
    hostile_field = "![f](field.png)"
    first = _write_h5ad(
        tmp_path / "first.h5ad",
        pd.DataFrame(
            {hostile_field: ["a", "b"]}, index=pd.Index(["c1", "c2"])
        ),
    )
    second = _write_h5ad(
        tmp_path / "second.h5ad",
        pd.DataFrame({hostile_field: [1, 2]}, index=pd.Index(["c3", "c4"])),
    )

    at = _load()
    _by_key(at.selectbox, "input_mode").set_value("Local .h5ad paths").run()
    assert not at.exception
    _by_key(at.text_input, "h5ad_name_0").set_value(hostile_modality).run()
    _by_key(at.text_input, "h5ad_path_0").set_value(str(first)).run()
    _by_key(at.text_input, "h5ad_name_1").set_value("atac").run()
    _by_key(at.text_input, "h5ad_path_1").set_value(str(second)).run()
    _by_key(at.text_input, "shared_fields").set_value(hostile_field).run()
    assert not at.exception
    _by_key(at.button, "run_button").click().run()
    assert not at.exception
    assert not at.error

    # Report content is unchanged: raw names stay in the dict.
    report = at.session_state["mm_report"]
    assert any(hostile_modality in line for line in report["diagnostics"])
    assert any(hostile_field in note for note in report["limitations"])

    # Every markdown-rendered element carries only the escaped form:
    # no image syntax, no link syntax, no raw tracker URL.
    rendered = (
        [element.value for element in at.markdown]
        + [element.value for element in at.caption]
        + [element.value for element in at.info]
        + [metric.label for metric in at.metric]
        + [button.label for button in at.download_button]
    )
    assert rendered
    for text in rendered:
        assert "![" not in text
        assert "](" not in text
        assert "https://tracker.example" not in text
    assert any(
        escape_markdown(hostile_modality) in text for text in rendered
    )
    assert any(escape_markdown(hostile_field) in text for text in rendered)


def test_joined_null_fraction_renders_na_not_none() -> None:
    # FIX-P060-07: a null missing fraction (zero raw rows) displays
    # as n/a in the metadata audit table, never "atac=None".
    assert _joined({"rna": 0.5, "atac": None}) == "atac=n/a; rna=50.0%"

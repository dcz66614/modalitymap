"""Unit tests for the pure Plotly chart builders (P060, T009).

Figures are built from real pipeline reports for the MM-B preset and
the book section 7.2 fixed example, and asserted against the
hand-computed truth for those scenarios. Null-coverage handling is
exercised on mutated copies of those reports (a zero-denominator
coverage must render as an ``n/a`` gap, never as 0).

Also covers the offline/privacy source checks for the whole ``ui/``
package: no external URL strings, no network imports, and no
Streamlit import in the pure chart module.
"""

from __future__ import annotations

import ast
import copy
import dataclasses
from pathlib import Path
from typing import Any

import pytest

from modalitymap.core.coverage import compute_batch_coverage
from modalitymap.core.identity import build_identity_keys
from modalitymap.core.metadata import audit_metadata
from modalitymap.core.pairing import analyze_pairing
from modalitymap.core.types import Expectation
from modalitymap.report.build import build_report
from modalitymap.synthetic.generator import Scenario
from modalitymap.synthetic.presets import fixed_example_7_2, get_preset
from modalitymap.ui.charts import (
    batch_coverage_figure,
    membership_patterns_figure,
    pairwise_matrix_figure,
    retention_figure,
)

UI_DIR = Path(__file__).resolve().parents[2] / "src" / "modalitymap" / "ui"


def _report(scenario: Scenario, *, expectation: Expectation | None = None) -> dict[str, Any]:
    inputs = [scenario.tables[name].to_modality_input() for name in scenario.modalities]
    config = scenario.run_config(run_id=scenario.scenario_id)
    if expectation is not None:
        config = dataclasses.replace(
            config,
            identity=dataclasses.replace(config.identity, expectation=expectation),
        )
    index = build_identity_keys(inputs, config.identity)
    pairing = analyze_pairing(index)
    return build_report(
        pairing,
        audit_metadata(inputs, index, config.shared_field_map),
        compute_batch_coverage(inputs, index, pairing, config.strata_field_map),
        index,
        config,
    )


@pytest.fixture(scope="module")
def mm_b_report() -> dict[str, Any]:
    return _report(get_preset("MM-B"))


@pytest.fixture(scope="module")
def fixed_7_2_report() -> dict[str, Any]:
    return _report(fixed_example_7_2())


def _annotation_texts(fig: Any) -> list[str]:
    return [annotation.text for annotation in fig.layout.annotations]


# ---------------------------------------------------------------------------
# View A: pairwise matrix
# ---------------------------------------------------------------------------


def test_pairwise_counts_mm_b(mm_b_report: dict[str, Any]) -> None:
    fig = pairwise_matrix_figure(mm_b_report, mode="counts")
    (trace,) = fig.data
    assert list(trace.x) == ["rna", "atac", "protein"]
    assert list(trace.y) == ["rna", "atac", "protein"]
    # Diagonal = valid identities (5 each); off-diagonal shared = 3.
    assert [list(row) for row in trace.z] == [
        [5.0, 3.0, 3.0],
        [3.0, 5.0, 3.0],
        [3.0, 3.0, 5.0],
    ]
    assert _annotation_texts(fig) == ["5", "3", "3", "3", "5", "3", "3", "3", "5"]


def test_pairwise_counts_fixed_example_7_2(fixed_7_2_report: dict[str, Any]) -> None:
    fig = pairwise_matrix_figure(fixed_7_2_report)
    (trace,) = fig.data
    # Book 7.2: valid rna 4 / atac 3 / protein 3; shared 2 / 3 / 1.
    assert [list(row) for row in trace.z] == [
        [4.0, 2.0, 3.0],
        [2.0, 3.0, 1.0],
        [3.0, 1.0, 3.0],
    ]


def test_pairwise_coverage_is_directional_7_2(fixed_7_2_report: dict[str, Any]) -> None:
    fig = pairwise_matrix_figure(fixed_7_2_report, mode="coverage")
    (trace,) = fig.data
    z = [list(row) for row in trace.z]
    assert z[0] == pytest.approx([1.0, 0.5, 0.75])
    assert z[1] == pytest.approx([2 / 3, 1.0, 1 / 3])
    assert z[2] == pytest.approx([1.0, 1 / 3, 1.0])
    texts = _annotation_texts(fig)
    assert texts[0] == "100.0%"
    assert texts[1] == "50.0%"
    assert texts[3] == "66.7%"


def test_pairwise_coverage_null_is_na_never_zero(mm_b_report: dict[str, Any]) -> None:
    report = copy.deepcopy(mm_b_report)
    # Zero-denominator directional coverage, and a modality with no
    # valid identities at all (diagonal self-coverage is null too).
    report["pairwise_coverage"]["rna->atac"] = None
    report["membership_patterns"] = [
        pattern
        for pattern in report["membership_patterns"]
        if "protein" not in pattern["modalities"]
    ]
    fig = pairwise_matrix_figure(report, mode="coverage")
    (trace,) = fig.data
    z = [list(row) for row in trace.z]
    assert z[0][1] is None
    assert z[2][2] is None
    texts = _annotation_texts(fig)
    assert texts[1] == "n/a"
    assert texts[8] == "n/a"
    assert "0.0%" not in texts


def test_pairwise_matrix_rejects_unknown_mode(mm_b_report: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match="mode"):
        pairwise_matrix_figure(mm_b_report, mode="bogus")  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# View B: membership patterns
# ---------------------------------------------------------------------------


def _pattern_bars(fig: Any) -> dict[str, tuple[int, str, str]]:
    """label -> (count, colour, hatch) across the classification traces."""
    bars: dict[str, tuple[int, str, str]] = {}
    for trace in fig.data:
        hatches = list(trace.marker.pattern.shape)
        for label, count, hatch in zip(trace.y, trace.x, hatches, strict=True):
            bars[str(label)] = (int(count), str(trace.marker.color), str(hatch))
    return bars


def test_membership_patterns_mm_b(mm_b_report: dict[str, Any]) -> None:
    fig = membership_patterns_figure(mm_b_report)
    # Report order is preserved on the category axis.
    assert list(fig.layout.yaxis.categoryarray) == [
        "rna+atac+protein",
        "rna+atac",
        "rna+protein",
        "atac+protein",
        "rna",
        "atac",
        "protein",
    ]
    bars = _pattern_bars(fig)
    assert bars["rna+atac+protein"][0] == 2
    for label in ("rna+atac", "rna+protein", "atac+protein", "rna", "atac", "protein"):
        assert bars[label][0] == 1
    # One colour per classification, all distinct; no orphan hatching
    # under the mosaic expectation.
    colours = {colour for _, colour, _ in bars.values()}
    assert len(colours) == 3
    assert all(hatch == "" for _, _, hatch in bars.values())
    assert [trace.name for trace in fig.data] == [
        "Complete (all modalities)",
        "Partial paired",
        "Modality-only",
    ]


def test_membership_patterns_orphan_marked_under_fully_paired() -> None:
    report = _report(get_preset("MM-B"), expectation=Expectation.FULLY_PAIRED)
    assert report["counts"]["orphan_expected"] == 6
    fig = membership_patterns_figure(report)
    bars = _pattern_bars(fig)
    assert bars["rna+atac+protein"] == (2, bars["rna+atac+protein"][1], "")
    orphan_labels = [label for label in bars if label.endswith("(orphan-expected)")]
    assert len(orphan_labels) == 6
    assert all(bars[label][2] == "/" for label in orphan_labels)
    assert sum(count for count, _, _ in bars.values()) == 8


def test_membership_patterns_empty_report(mm_b_report: dict[str, Any]) -> None:
    report = copy.deepcopy(mm_b_report)
    report["membership_patterns"] = []
    fig = membership_patterns_figure(report)
    assert len(fig.data) == 0
    assert any("No valid identities" in text for text in _annotation_texts(fig))


# ---------------------------------------------------------------------------
# View C: batch coverage
# ---------------------------------------------------------------------------


def test_batch_coverage_mm_b(mm_b_report: dict[str, Any]) -> None:
    fig = batch_coverage_figure(mm_b_report)
    complete, paired = fig.data
    assert list(complete.x) == [
        "rna / batch_id=str:b1",
        "atac / batch_id=str:b1",
        "protein / batch_id=str:b1",
    ]
    assert list(complete.y) == pytest.approx([0.4, 0.4, 0.4])
    assert list(paired.y) == pytest.approx([0.8, 0.8, 0.8])
    assert list(complete.text) == ["40.0%"] * 3
    assert list(paired.text) == ["80.0%"] * 3


def test_batch_coverage_null_and_missing_stratum(mm_b_report: dict[str, Any]) -> None:
    report = copy.deepcopy(mm_b_report)
    report["batch_coverage"][0]["strata_value"] = "<missing>"
    report["batch_coverage"][0]["complete_coverage"] = None
    report["batch_coverage"][0]["paired_coverage"] = None
    fig = batch_coverage_figure(report)
    complete, paired = fig.data
    assert complete.x[0] == "rna / batch_id=(missing stratum)"
    assert list(complete.y)[0] is None
    assert list(paired.y)[0] is None
    assert complete.text[0] == "n/a"
    assert paired.text[0] == "n/a"


def test_batch_coverage_no_strata(mm_b_report: dict[str, Any]) -> None:
    report = copy.deepcopy(mm_b_report)
    report["batch_coverage"] = []
    fig = batch_coverage_figure(report)
    assert any("No strata configured" in text for text in _annotation_texts(fig))


# ---------------------------------------------------------------------------
# View E: retention preview
# ---------------------------------------------------------------------------


def test_retention_mm_b(mm_b_report: dict[str, Any]) -> None:
    fig = retention_figure(mm_b_report)
    (trace,) = fig.data
    assert list(trace.y) == [2, 8]
    assert list(trace.text) == ["2", "8"]
    assert any("25.0%" in text for text in _annotation_texts(fig))


def test_retention_fixed_example_7_2(fixed_7_2_report: dict[str, Any]) -> None:
    fig = retention_figure(fixed_7_2_report)
    (trace,) = fig.data
    assert list(trace.y) == [1, 5]
    assert any("20.0%" in text for text in _annotation_texts(fig))


def test_retention_empty_union_is_na(mm_b_report: dict[str, Any]) -> None:
    report = copy.deepcopy(mm_b_report)
    report["retention_preview"] = {
        "intersection_retained": 0,
        "union_retained": 0,
        "intersection_retention": None,
    }
    fig = retention_figure(report)
    assert any("n/a" in text for text in _annotation_texts(fig))


# ---------------------------------------------------------------------------
# Offline / purity source checks
# ---------------------------------------------------------------------------


def _imported_modules(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            modules.add(node.module.split(".")[0])
    return modules


def test_charts_import_no_streamlit() -> None:
    assert "streamlit" not in _imported_modules(UI_DIR / "charts.py")


def test_ui_sources_are_offline() -> None:
    """No external URLs and no network imports anywhere in ui/."""
    for path in sorted(UI_DIR.glob("*.py")):
        source = path.read_text(encoding="utf-8")
        assert "http://" not in source, path
        assert "https://" not in source, path
        imported = _imported_modules(path)
        assert not imported & {"requests", "urllib", "socket", "httpx"}, path


# ---------------------------------------------------------------------------
# FIX-P060-05: Plotly label escaping for untrusted names
# ---------------------------------------------------------------------------

_EVIL_MODALITY = '<a href="https://tracker.example">x</a>'


def _evil_report() -> dict[str, Any]:
    evil = _EVIL_MODALITY
    return {
        "modalities": [evil, "atac"],
        "pairwise_overlap": {f"{evil}|atac": 1},
        "pairwise_coverage": {f"{evil}->atac": 0.5, f"atac->{evil}": 0.5},
        "membership_patterns": [
            {
                "modalities": [evil, "atac"],
                "count": 1,
                "classification": "complete",
                "orphan_expected": False,
            },
            {
                "modalities": [evil],
                "count": 1,
                "classification": "modality_only",
                "orphan_expected": True,
            },
        ],
        "batch_coverage": [
            {
                "modality": evil,
                "strata_field": "<b>batch</b>",
                "strata_value": "str:<i>v1</i>",
                "complete_coverage": 0.5,
                "paired_coverage": 0.5,
            }
        ],
        "retention_preview": {
            "intersection_retained": 1,
            "union_retained": 2,
            "intersection_retention": 0.5,
        },
    }


def _all_strings(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        return [s for item in value.values() for s in _all_strings(item)]
    if isinstance(value, (list, tuple)):
        return [s for item in value for s in _all_strings(item)]
    return []


def test_chart_labels_escape_html_in_modality_names() -> None:
    report = _evil_report()
    figures = [
        pairwise_matrix_figure(report, mode="counts"),
        pairwise_matrix_figure(report, mode="coverage"),
        membership_patterns_figure(report),
        batch_coverage_figure(report),
        retention_figure(report),
    ]
    for fig in figures:
        strings = _all_strings(fig.to_dict())
        # No raw link markup anywhere in figure text fields.
        assert not any("<a " in text for text in strings)
        assert not any(_EVIL_MODALITY in text for text in strings)
    # The escaped form is what the labels carry.
    pairwise = figures[0]
    (trace,) = pairwise.data
    assert list(trace.x)[0] == '&lt;a href="https://tracker.example"&gt;x&lt;/a&gt;'
    assert list(trace.y)[0] == list(trace.x)[0]
    patterns = figures[2]
    assert any(
        "&lt;a href=" in str(label)
        for label in patterns.layout.yaxis.categoryarray
    )
    batch = figures[3]
    (complete, _paired) = batch.data
    assert list(complete.x) == [
        '&lt;a href="https://tracker.example"&gt;x&lt;/a&gt; / '
        "&lt;b&gt;batch&lt;/b&gt;=str:&lt;i&gt;v1&lt;/i&gt;"
    ]


def test_chart_labels_leave_normal_names_unchanged(
    mm_b_report: dict[str, Any],
) -> None:
    fig = pairwise_matrix_figure(mm_b_report)
    (trace,) = fig.data
    assert list(trace.x) == ["rna", "atac", "protein"]
    patterns = membership_patterns_figure(mm_b_report)
    assert list(patterns.layout.yaxis.categoryarray)[0] == "rna+atac+protein"
    batch = batch_coverage_figure(mm_b_report)
    assert list(batch.data[0].x)[0] == "rna / batch_id=str:b1"

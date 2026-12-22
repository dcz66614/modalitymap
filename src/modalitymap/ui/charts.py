"""Pure Plotly chart builders for the ModalityMap UI (P060, T009).

Every function takes a ``modalitymap.report/v1`` dict (as built by
``modalitymap.report.build.build_report``) and returns a Plotly
``Figure``. This module deliberately imports no Streamlit, so the
figures are unit-testable headlessly, and it sets no external fonts,
templates, or resources -- Plotly defaults only, so rendering works
fully offline (project book section 10).

Ordering is deterministic and matches the report: modalities in
``report["modalities"]`` order, membership patterns and batch-coverage
entries in report order. Null coverages (zero denominator) are gaps
annotated ``n/a`` -- never plotted as 0, which would falsely claim
"no overlap" for a modality with no valid identities at all.

Modality/strata/field names come from the input file and are
untrusted: Plotly renders figure text (tick labels, hover text,
annotations) as a small HTML subset, so every interpolated name is
HTML-escaped (``&``/``<``/``>``) before it reaches a label. A crafted
name such as ``<a href=...>x</a>`` therefore displays literally and
cannot form a link or other markup in the figure.
"""

from __future__ import annotations

import html
from typing import Any, Literal

import plotly.graph_objects as go  # type: ignore[import-untyped]

__all__ = [
    "batch_coverage_figure",
    "membership_patterns_figure",
    "pairwise_matrix_figure",
    "retention_figure",
]

Report = dict[str, Any]

#: Book section 4.3 status colours, by membership classification.
#: Green = complete / no conflict detected under the declared rules
#: (not biological correctness); amber = partial, needs review;
#: blue-grey = modality-only (legitimate under a mosaic design).
_CLASSIFICATION_COLORS: dict[str, str] = {
    "complete": "#1b7f4d",
    "partial_paired": "#d9a441",
    "modality_only": "#4c78a8",
}
_CLASSIFICATION_LABELS: dict[str, str] = {
    "complete": "Complete (all modalities)",
    "partial_paired": "Partial paired",
    "modality_only": "Modality-only",
}

_MISSING_STRATA_VALUE = "<missing>"


def _modalities(report: Report) -> list[str]:
    return [str(modality) for modality in report["modalities"]]


def _esc_label(value: str) -> str:
    """Escape HTML metacharacters in an untrusted name for Plotly text."""
    return html.escape(value, quote=False)


def _valid_counts(report: Report) -> dict[str, int]:
    """Per-modality valid identity counts, derived from the patterns."""
    counts = {modality: 0 for modality in _modalities(report)}
    for pattern in report["membership_patterns"]:
        for modality in pattern["modalities"]:
            counts[str(modality)] += int(pattern["count"])
    return counts


def _overlap(report: Report, first: str, second: str) -> int:
    modalities = _modalities(report)
    if modalities.index(first) > modalities.index(second):
        first, second = second, first
    return int(report["pairwise_overlap"].get(f"{first}|{second}", 0))


def _base_layout(fig: go.Figure, title: str) -> go.Figure:
    fig.update_layout(
        title=title,
        template="plotly_white",
        margin={"l": 70, "r": 30, "t": 60, "b": 60},
    )
    return fig


def pairwise_matrix_figure(
    report: Report, mode: Literal["counts", "coverage"] = "counts"
) -> go.Figure:
    """View A: pairwise overlap heatmap (counts or directional coverage).

    Counts mode: cell (row, column) is the shared valid-identity count;
    the diagonal is each modality's valid identity count. Coverage
    mode: cell (row -> column) is ``|S_row & S_column| / |S_row|``
    from ``pairwise_coverage`` (directional, so the matrix is not
    symmetric), the diagonal is 100% self-coverage, and a null
    coverage (row modality has no valid identities) is a gap
    annotated ``n/a``, never 0.
    """
    if mode not in ("counts", "coverage"):
        raise ValueError(f"mode must be 'counts' or 'coverage', got {mode!r}")
    modalities = _modalities(report)
    valid = _valid_counts(report)
    coverage: dict[str, Any] = report["pairwise_coverage"]

    z: list[list[float | None]] = []
    text: list[list[str]] = []
    for row in modalities:
        z_row: list[float | None] = []
        text_row: list[str] = []
        for column in modalities:
            if mode == "counts":
                value = valid[row] if row == column else _overlap(report, row, column)
                z_row.append(float(value))
                text_row.append(str(value))
            else:
                fraction: float | None
                if row == column:
                    fraction = 1.0 if valid[row] > 0 else None
                else:
                    raw = coverage.get(f"{row}->{column}")
                    fraction = None if raw is None else float(raw)
                z_row.append(fraction)
                text_row.append("n/a" if fraction is None else f"{fraction:.1%}")
        z.append(z_row)
        text.append(text_row)

    if mode == "counts":
        title = "Pairwise shared identities (diagonal = valid identities)"
        colorbar_title = "Shared identities"
        zmax: float | None = None
    else:
        title = "Directional pairwise coverage (row modality to column modality)"
        colorbar_title = "Coverage of row modality"
        zmax = 1.0

    # Display labels are escaped; raw names stay in the lookups above.
    labels = [_esc_label(modality) for modality in modalities]
    fig = go.Figure(
        go.Heatmap(
            x=labels,
            y=labels,
            z=z,
            text=text,
            colorscale="Blues",
            zmin=0,
            zmax=zmax,
            colorbar={"title": colorbar_title},
            hovertemplate=(
                "%{y} to %{x}: %{text}<extra></extra>"
            ),
        )
    )
    # Explicit annotations (rather than texttemplate alone) so the
    # "n/a" labels render even where z is null and the cell is a gap.
    for row_index, row in enumerate(labels):
        for column_index, column in enumerate(labels):
            fig.add_annotation(
                x=column,
                y=row,
                text=text[row_index][column_index],
                showarrow=False,
                font={"size": 14},
            )
    _base_layout(fig, title)
    fig.update_xaxes(title_text="Column modality")
    fig.update_yaxes(title_text="Row modality", autorange="reversed")
    fig.update_layout(height=420)
    return fig


def membership_patterns_figure(report: Report) -> go.Figure:
    """View B: horizontal bar per membership pattern, in report order.

    Bars are coloured by classification (complete / partial paired /
    modality-only). Patterns flagged ``orphan_expected`` (only under
    the fully_paired expectation) are hatched and their label carries
    an ``(orphan-expected)`` suffix, so the flag survives greyscale
    printing and colour-vision differences. Counts are annotated.
    """
    patterns: list[dict[str, Any]] = list(report["membership_patterns"])
    labels = [
        "+".join(_esc_label(str(modality)) for modality in pattern["modalities"])
        + (" (orphan-expected)" if pattern["orphan_expected"] else "")
        for pattern in patterns
    ]

    fig = go.Figure()
    for classification in ("complete", "partial_paired", "modality_only"):
        members = [
            (label, pattern)
            for label, pattern in zip(labels, patterns, strict=True)
            if pattern["classification"] == classification
        ]
        if not members:
            continue
        fig.add_trace(
            go.Bar(
                name=_CLASSIFICATION_LABELS[classification],
                orientation="h",
                y=[label for label, _ in members],
                x=[int(pattern["count"]) for _, pattern in members],
                text=[str(int(pattern["count"])) for _, pattern in members],
                textposition="outside",
                marker={
                    "color": _CLASSIFICATION_COLORS[classification],
                    "pattern": {
                        "shape": [
                            "/" if pattern["orphan_expected"] else ""
                            for _, pattern in members
                        ]
                    },
                },
                hovertemplate="%{y}: %{x} identities<extra></extra>",
            )
        )
    if not patterns:
        fig.add_annotation(
            text="No valid identities: there are no membership patterns to show.",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
        )
    _base_layout(fig, "Membership patterns (identities per modality combination)")
    fig.update_xaxes(title_text="Identities", rangemode="tozero")
    fig.update_yaxes(
        title_text="Membership pattern",
        categoryorder="array",
        categoryarray=labels,
        autorange="reversed",
    )
    fig.update_layout(
        height=max(320, 70 + 42 * len(patterns)),
        legend={"title": "Classification"},
        showlegend=bool(patterns),
    )
    return fig


def batch_coverage_figure(report: Report) -> go.Figure:
    """View C: grouped complete vs paired coverage per modality/strata.

    One x group per ``batch_coverage`` entry in report order, labelled
    ``modality / strata_field=value``; the explicit missing-stratum
    bucket is labelled ``(missing stratum)``. Null coverages (a
    stratum with raw rows but no valid identities) are gaps annotated
    ``n/a``, never 0.
    """
    entries: list[dict[str, Any]] = list(report["batch_coverage"])
    labels = [
        f"{_esc_label(str(entry['modality']))} / "
        f"{_esc_label(str(entry['strata_field']))}="
        + (
            "(missing stratum)"
            if entry["strata_value"] == _MISSING_STRATA_VALUE
            else _esc_label(str(entry["strata_value"]))
        )
        for entry in entries
    ]

    fig = go.Figure()
    for key, name, color in (
        ("complete_coverage", "Complete coverage", "#1b7f4d"),
        ("paired_coverage", "Paired coverage (in 2+ modalities)", "#4c78a8"),
    ):
        values: list[float | None] = [
            None if entry[key] is None else float(entry[key]) for entry in entries
        ]
        fig.add_trace(
            go.Bar(
                name=name,
                x=labels,
                y=values,
                text=[
                    "n/a" if value is None else f"{value:.1%}" for value in values
                ],
                textposition="outside",
                marker={"color": color},
                hovertemplate="%{x}<br>" + name + ": %{text}<extra></extra>",
            )
        )
    if not entries:
        fig.add_annotation(
            text="No strata configured: set a strata key and re-run to see "
            "batch coverage.",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
        )
    _base_layout(fig, "Batch/strata coverage by modality")
    fig.update_xaxes(title_text="Modality / strata group")
    fig.update_yaxes(
        title_text="Coverage of valid identities in the group",
        range=[0, 1.15],
        tickformat=".0%",
    )
    fig.update_layout(barmode="group", height=440, showlegend=bool(entries))
    return fig


def retention_figure(report: Report) -> go.Figure:
    """View E: intersection vs union retained identities.

    The intersection bar is annotated with the retention ratio
    (``intersection / union``); when the union is empty the ratio is
    ``n/a``, never 0%. ModalityMap only previews these counts -- it
    does not subset or pad any data.
    """
    retention = report["retention_preview"]
    intersection = int(retention["intersection_retained"])
    union = int(retention["union_retained"])
    ratio = retention["intersection_retention"]
    ratio_text = (
        "Intersection retention: n/a (union is empty)"
        if ratio is None
        else f"Intersection retention: {float(ratio):.1%} of the union"
    )

    fig = go.Figure(
        go.Bar(
            x=["Intersection only", "Union (mask/padding downstream)"],
            y=[intersection, union],
            text=[str(intersection), str(union)],
            textposition="outside",
            marker={"color": ["#d9a441", "#1b7f4d"]},
            hovertemplate="%{x}: %{y} identities retained<extra></extra>",
        )
    )
    fig.add_annotation(
        text=ratio_text,
        xref="paper",
        yref="paper",
        x=0.5,
        y=1.08,
        showarrow=False,
        font={"size": 13},
    )
    _base_layout(fig, "Retention preview: intersection vs union")
    fig.update_xaxes(title_text="Retention strategy")
    fig.update_yaxes(title_text="Identities retained", rangemode="tozero")
    fig.update_layout(height=420, showlegend=False)
    return fig

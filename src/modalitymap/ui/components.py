"""Streamlit rendering helpers for a ModalityMap report (P060, T009).

Each helper takes the ``modalitymap.report/v1`` dict and renders one
piece of the single-page UI (overview metrics, anomaly and audit
tables, retention preview, limitations). Tables are capped at
``MAX_TABLE_ROWS`` rows with a "showing first 100" note so a large
report cannot stall the page (book section 4.2, view D).

Privacy (book section 10): helpers show aggregates only. Metadata
conflict example values are rendered solely when the caller passes
``include_row_ids=True`` *and* the report itself carries them (the
report builder omits them unless the run opted in), mirroring the
export redaction. No raw cell IDs are ever shown here.

Status wording follows book section 4.3: green means no conflict was
detected under the declared rules, not that the pairing is
biologically correct; yellow needs review; red is an anomaly under
the declared expectation. There is no single health score -- every
status shows its count and rule.

Markdown safety (book section 10, local-only): modality, field, and
strata names come from the input file and are untrusted. Every
interpolated name/value that reaches a markdown-rendering sink
(``st.markdown``, ``st.caption``, metric labels/help, ``st.error``,
download-button labels) goes through :func:`escape_markdown` at
render time, so a crafted name cannot become a link, image, or HTML
that fires an outbound request when the page opens. Report dict
content itself is never altered. Table cells go through
``st.dataframe``, which renders plain text, not markdown.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

import streamlit as st

if TYPE_CHECKING:
    from modalitymap.core.types import ModalityInput

__all__ = [
    "MAX_TABLE_ROWS",
    "anomaly_tables",
    "escape_markdown",
    "batch_coverage_table",
    "limitations_block",
    "membership_patterns_table",
    "metadata_audit_table",
    "obs_column_rows",
    "overview_metrics",
    "pairwise_table",
    "retention_preview_table",
    "structure_inspection",
    "structure_summary_rows",
]

Report = dict[str, Any]

#: Default preview cap per table (book section 4.2, view D).
MAX_TABLE_ROWS = 100

#: ASCII punctuation: a backslash before any of these renders as the
#: literal character in CommonMark/GitHub-flavored Markdown, so
#: escaping the full set neutralizes links, images, emphasis, code
#: spans, tables, HTML, autolinks, and Streamlit color directives.
_MARKDOWN_PUNCTUATION = frozenset("!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~")


def escape_markdown(value: object) -> str:
    """Escape untrusted text for inert rendering in a markdown sink.

    Every ASCII punctuation character is backslash-escaped and line
    breaks collapse to a space, so the value can only ever render as
    literal text: no link/image syntax, no raw HTML, no emphasis or
    code span, no table cell break, and no new block (heading, list,
    fence) can start inside it. Apply to every interpolated
    name/value; fixed UI wording keeps its intended formatting.
    """
    text = str(value)
    for break_char in ("\r\n", "\r", "\n", "\u2028", "\u2029"):
        text = text.replace(break_char, " ")
    return "".join(
        f"\\{char}" if char in _MARKDOWN_PUNCTUATION else char for char in text
    )


def _fraction_text(value: Any) -> str:
    """Coverage fraction as a percentage; null is n/a, never 0%."""
    if value is None:
        return "n/a"
    return f"{float(value):.1%}"


def _joined(mapping: Mapping[str, Any]) -> str:
    parts: list[str] = []
    for key in sorted(mapping):
        value = mapping[key]
        if isinstance(value, list):
            value = "+".join(str(item) for item in value)
        elif value is None:
            # Null fraction (zero denominator) is n/a, never "None".
            value = "n/a"
        elif isinstance(value, float):
            value = f"{value:.1%}"
        parts.append(f"{key}={value}")
    return "; ".join(parts)


def _show_table(rows: list[dict[str, Any]]) -> None:
    """Render a table capped at MAX_TABLE_ROWS with an explicit note."""
    if len(rows) > MAX_TABLE_ROWS:
        st.caption(f"Showing first {MAX_TABLE_ROWS} of {len(rows)} rows.")
        rows = rows[:MAX_TABLE_ROWS]
    st.dataframe(rows, hide_index=True, width="stretch")


def _unique_count(values: Sequence[object]) -> int:
    """Distinct value count; unhashable values fall back to repr."""
    try:
        return len(set(values))
    except TypeError:
        return len({repr(value) for value in values})


def structure_summary_rows(
    inputs: Sequence[ModalityInput],
) -> list[dict[str, Any]]:
    """Per-modality structure rows for the pre-run inspection.

    Book section 4.1 step 2: ``n_obs``, ``n_vars``, ``obs_names``
    uniqueness and duplicate presence, shown after input selection
    and before Run. Counts only -- no raw obs_names are displayed.
    ``n_vars`` is shape metadata from the backed reader (``X`` is
    never read); ``None`` (in-memory tables without a var axis)
    renders as ``n/a``.
    """
    rows: list[dict[str, Any]] = []
    for modality_input in inputs:
        unique = _unique_count(modality_input.obs_names)
        rows.append(
            {
                "modality": modality_input.name,
                "n_obs": modality_input.n_obs,
                "n_vars": (
                    modality_input.n_vars
                    if modality_input.n_vars is not None
                    else "n/a"
                ),
                "unique obs_names": unique,
                "duplicate obs_names": (
                    "yes" if unique < modality_input.n_obs else "no"
                ),
                "obs columns": len(modality_input.obs.columns),
            }
        )
    return rows


def obs_column_rows(
    inputs: Sequence[ModalityInput],
) -> list[dict[str, Any]]:
    """One row per (modality, .obs column) with its dtype."""
    return [
        {
            "modality": modality_input.name,
            "obs column": str(column),
            "dtype": str(modality_input.obs[column].dtype),
        }
        for modality_input in inputs
        for column in modality_input.obs.columns
    ]


def structure_inspection(inputs: Sequence[ModalityInput]) -> None:
    """Render the pre-run structure inspection (book section 4.1).

    Modality and column names are untrusted file content; they reach
    only ``st.dataframe`` cells (plain text, not markdown), never a
    markdown sink.
    """
    st.subheader("Input structure (before Run)")
    st.caption(
        "Per-modality shape and obs_names uniqueness from the backed "
        "readers; only obs_names/obs metadata was read, X was not. "
        "Duplicate obs_names are shown as a count signal here and "
        "isolated fail-closed by the preflight itself."
    )
    _show_table(structure_summary_rows(inputs))
    column_rows = obs_column_rows(inputs)
    if column_rows:
        st.markdown("**.obs columns and dtypes**")
        _show_table(column_rows)
    else:
        st.info("No .obs columns in any modality.")


def _valid_counts(report: Report) -> dict[str, int]:
    counts = {str(modality): 0 for modality in report["modalities"]}
    for pattern in report["membership_patterns"]:
        for modality in pattern["modalities"]:
            counts[str(modality)] += int(pattern["count"])
    return counts


def overview_metrics(
    report: Report, raw_counts: Mapping[str, int] | None = None
) -> None:
    """Overview metric rows (book section 4.2).

    ``raw_counts`` (raw observations per modality) is supplied by the
    caller from the identity index; the report itself also carries
    per-modality raw counts (``counts.raw_by_modality``, ADR-002).
    When ``raw_counts`` is not supplied the per-modality row shows
    valid unique identities instead and says so.
    """
    counts = report["counts"]
    modalities = [str(modality) for modality in report["modalities"]]
    valid = _valid_counts(report)

    st.subheader("Overview")
    scope_fields = ", ".join(
        escape_markdown(field) for field in report["identity"]["scope_fields"]
    )
    st.caption(
        f"Run {escape_markdown(report['run_id'])} | "
        f"expectation: {escape_markdown(report['expectation'])} | "
        f"identity source: {escape_markdown(report['identity']['source'])} | "
        f"scope fields: {scope_fields or '(none)'} | "
        f"normalization: {escape_markdown(report['identity']['normalization'])}"
    )

    modality_columns = st.columns(len(modalities))
    for column, modality in zip(modality_columns, modalities, strict=True):
        if raw_counts is not None:
            column.metric(
                f"Raw observations · {escape_markdown(modality)}",
                int(raw_counts[modality]),
                help="Valid unique identities in "
                f"{escape_markdown(modality)}: {valid[modality]}. "
                "Duplicate-ambiguous and missing-identity rows are excluded "
                "from the valid set (fail-closed).",
            )
        else:
            column.metric(
                f"Valid identities · {escape_markdown(modality)}",
                valid[modality],
                help="Unique identities that entered pairing for this modality.",
            )

    headline = st.columns(6)
    headline[0].metric("Raw observations (all modalities)", counts["raw_observations"])
    headline[1].metric("Union", counts["union"])
    headline[2].metric(
        "All-modality intersection", counts["all_modalities_intersection"]
    )
    headline[3].metric("Complete", counts["complete"])
    headline[4].metric("Partial paired", counts["partial_paired"])
    headline[5].metric("Modality-only", counts["modality_only"])

    anomalies = st.columns(4)
    anomalies[0].metric("Unique valid identities", counts["unique_valid_identities"])
    anomalies[1].metric(
        "Duplicate-ambiguous keys",
        counts["duplicate_ambiguous_keys"],
        help="Same composite identity on 2+ rows in one modality; excluded "
        "from pairing, never auto-uniquified.",
    )
    anomalies[2].metric(
        "Missing-identity rows",
        counts["missing_identity_rows"],
        help="Rows with an empty/missing identity component; they never "
        "enter the pairing sets.",
    )
    anomalies[3].metric(
        "Orphan-expected",
        counts["orphan_expected"],
        help="Valid identities not present in all modalities, flagged only "
        "under the fully_paired expectation.",
    )

    if counts["duplicate_ambiguous_keys"] or counts["missing_identity_rows"]:
        st.markdown(
            ":red[Duplicate-ambiguous keys and/or missing-identity rows were "
            "detected and excluded from pairing (fail-closed); see the "
            "anomalies view.]"
        )
    if counts["orphan_expected"]:
        st.markdown(
            ":red[Orphan-expected identities are present under the "
            "fully_paired expectation; under a mosaic design the same "
            "patterns would be legitimate.]"
        )
    accounting = report["row_accounting"]
    st.caption(
        f"Row accounting: {accounting['classified_rows']} of "
        f"{accounting['input_rows']} input rows classified; "
        f"{accounting['unaccounted_rows']} unaccounted."
    )


def pairwise_table(report: Report) -> None:
    """Pairwise overlap counts with directional coverage (view A table)."""
    modalities = [str(modality) for modality in report["modalities"]]
    valid = _valid_counts(report)
    rows: list[dict[str, Any]] = []
    for index, first in enumerate(modalities):
        for second in modalities[index + 1 :]:
            rows.append(
                {
                    "pair": f"{first} / {second}",
                    "shared identities": report["pairwise_overlap"].get(
                        f"{first}|{second}", 0
                    ),
                    f"coverage {first} to {second}": _fraction_text(
                        report["pairwise_coverage"].get(f"{first}->{second}")
                    ),
                    f"coverage {second} to {first}": _fraction_text(
                        report["pairwise_coverage"].get(f"{second}->{first}")
                    ),
                }
            )
    _show_table(rows)
    complete_rows = [
        {
            "modality": modality,
            "valid identities": valid[modality],
            "complete coverage": _fraction_text(
                report["complete_coverage"].get(modality)
            ),
        }
        for modality in modalities
    ]
    st.caption("Complete coverage: share of a modality's valid identities "
               "present in all modalities (n/a when it has none).")
    _show_table(complete_rows)


def membership_patterns_table(report: Report) -> None:
    """Membership pattern counts and classifications (view B table)."""
    rows = [
        {
            "modalities": "+".join(str(m) for m in pattern["modalities"]),
            "count": pattern["count"],
            "classification": pattern["classification"],
            "orphan-expected": "yes" if pattern["orphan_expected"] else "no",
        }
        for pattern in report["membership_patterns"]
    ]
    if rows:
        _show_table(rows)
    else:
        st.info("No valid identities: there are no membership patterns.")


def batch_coverage_table(report: Report) -> None:
    """Batch/strata coverage entries (view C table)."""
    rows = [
        {
            "modality": entry["modality"],
            "strata field": entry["strata_field"],
            "strata value": (
                "(missing stratum)"
                if entry["strata_value"] == "<missing>"
                else entry["strata_value"]
            ),
            "raw rows": entry["raw_rows"],
            "valid identities": entry["valid_identities"],
            "complete": entry["complete_identities"],
            "paired": entry["paired_identities"],
            "complete coverage": _fraction_text(entry["complete_coverage"]),
            "paired coverage": _fraction_text(entry["paired_coverage"]),
        }
        for entry in report["batch_coverage"]
    ]
    if rows:
        st.caption(
            "Strata labels are aggregate group labels (the declared strata "
            "values), shown per modality; labels are not cross-matched "
            "between modalities."
        )
        _show_table(rows)
    else:
        st.info(
            "No strata configured: set a strata key in the sidebar and "
            "re-run to see batch coverage."
        )


def metadata_audit_table(report: Report) -> None:
    """Declared shared-field audit with drift flags (view D table)."""
    rows = [
        {
            "field": entry["field"],
            "type-family drift": "DRIFT" if entry["family_drift"] else "no",
            "value conflicts": entry["value_conflict_count"],
            "missingness differences": entry["missingness_difference_count"],
            "dtypes by modality": _joined(entry["dtypes_by_modality"]),
            "type families by modality": _joined(
                entry["type_families_by_modality"]
            ),
            "missing fraction by modality": _joined(entry["missing_fractions"]),
        }
        for entry in report["metadata_audit"]
    ]
    if rows:
        st.caption(
            "Only declared shared fields are compared. DRIFT means the "
            "observed type families differ across modalities; dtype "
            "differences alone do not prove value disagreement."
        )
        _show_table(rows)
    else:
        st.info(
            "No shared fields declared: add shared fields in the sidebar "
            "and re-run to audit metadata."
        )


def anomaly_tables(report: Report, *, include_row_ids: bool = False) -> None:
    """Anomaly aggregates and detail tables (view D).

    Duplicate/missing/orphan figures are aggregates. Metadata conflict
    example values appear only when ``include_row_ids`` is true and
    the report carries them; otherwise counts alone are shown,
    mirroring the default export redaction.
    """
    counts = report["counts"]
    diagnostics = report["identity_diagnostics"]

    st.markdown("**Anomaly aggregates**")
    _show_table(
        [
            {
                "anomaly": "Duplicate-ambiguous identity keys",
                "count": diagnostics["duplicate_ambiguous"]["keys"],
                "detail": f"{diagnostics['duplicate_ambiguous']['rows']} rows "
                "in duplicate groups; excluded from pairing (fail-closed)",
            },
            {
                "anomaly": "Missing-identity rows",
                "count": diagnostics["missing_identity"]["rows"],
                "detail": "empty/missing identity component; never paired",
            },
            {
                "anomaly": "Orphan-expected identities",
                "count": counts["orphan_expected"],
                "detail": "not present in all modalities; flagged only under "
                "fully_paired",
            },
            {
                "anomaly": "Disconnected modality pairs",
                "count": len(report["overlap_graph"]["disconnected_pairs"]),
                "detail": "; ".join(
                    f"{first} / {second}"
                    for first, second in report["overlap_graph"][
                        "disconnected_pairs"
                    ]
                )
                or "overlap graph is connected",
            },
        ]
    )

    orphan_rows = [
        {
            "modalities": "+".join(str(m) for m in pattern["modalities"]),
            "count": pattern["count"],
            "classification": pattern["classification"],
        }
        for pattern in report["membership_patterns"]
        if pattern["orphan_expected"]
    ]
    st.markdown("**Orphan-expected patterns**")
    if orphan_rows:
        _show_table(orphan_rows)
    elif report["expectation"] == "fully_paired":
        st.markdown(":green[None: every valid identity is complete.]")
    else:
        st.info(
            "Not flagged under the mosaic expectation: partial and "
            "modality-only patterns are legitimate mosaic members."
        )

    mismatch_rows = [
        {
            "identity field": item["field"],
            "type families by modality": _joined(item["families_by_modality"]),
        }
        for item in diagnostics["type_family_mismatches"]
    ]
    st.markdown("**Identity type-family mismatches**")
    if mismatch_rows:
        st.caption(
            "Differently-typed identity components never pair and were not "
            "coerced (for example the string \"1\" is not the number 1)."
        )
        _show_table(mismatch_rows)
    else:
        st.markdown(":green[None detected under the declared identity rule.]")

    st.markdown("**Metadata conflicts**")
    metadata_audit_table(report)

    example_rows: list[dict[str, Any]] = []
    if include_row_ids:
        for entry in report["metadata_audit"]:
            for example in entry.get("conflict_examples", []):
                example_rows.append(
                    {
                        "field": entry["field"],
                        "values by modality": _joined(
                            example["values_by_modality"]
                        ),
                    }
                )
    if example_rows:
        st.markdown("**Conflict examples (row-level values, opted in)**")
        st.caption(
            "Shown only because row-level detail was explicitly enabled "
            "for this run; keep this page and any export local."
        )
        _show_table(example_rows)

    # Diagnostic lines embed modality/field names verbatim; escape
    # the whole line so no name can become markdown (P1-01).
    for line in report.get("diagnostics", []):
        st.markdown(f"- {escape_markdown(line)}")


def retention_preview_table(report: Report) -> None:
    """Intersection vs union retention counts (view E table)."""
    retention = report["retention_preview"]
    intersection = int(retention["intersection_retained"])
    union = int(retention["union_retained"])
    _show_table(
        [
            {
                "strategy": "Intersection only",
                "retained identities": intersection,
                "retention": _fraction_text(retention["intersection_retention"]),
                "note": f"{union - intersection} union identities would be "
                "excluded",
            },
            {
                "strategy": "Union",
                "retained identities": union,
                "retention": "100.0%" if union else "n/a",
                "note": "missing modalities need an explicit mask/padding "
                "representation downstream",
            },
        ]
    )
    st.caption(
        "ModalityMap reports these counts only; it does not subset, pad, "
        "or otherwise modify the data."
    )


def limitations_block(report: Report | None = None) -> None:
    """Interpretation limits (book sections 4.3 and 10).

    The fixed wording is always shown; a report's own limitation
    notes are appended when a report is available.
    """
    st.subheader("Limitations and interpretation")
    st.markdown(
        "- :green[Green] means no conflict was detected under the declared "
        "identity rule and shared fields. It does **not** mean the pairing "
        "is biologically correct.\n"
        "- :orange[Yellow] marks partial pairing, type drift, and "
        "missingness differences that need your review.\n"
        "- :red[Red] marks duplicate-identity ambiguity, missing "
        "identities, and orphan-expected identities under the "
        "fully_paired expectation.\n"
        "- There is no single health score: every status shows its count "
        "and the rule that produced it.\n"
        "- This is a structural identity/metadata preflight, not a "
        "model-registration validation; it does not guarantee any "
        "specific model or version will accept the data.\n"
        "- Everything runs locally on this machine: inputs are opened "
        "read-only, only obs_names/obs metadata is read, and the default "
        "report contains no raw cell IDs."
    )
    if report is not None:
        # Limitation notes embed field names; escape each whole note
        # (the fixed block above keeps its intended formatting).
        for note in report["limitations"]:
            st.markdown(f"- {escape_markdown(note)}")

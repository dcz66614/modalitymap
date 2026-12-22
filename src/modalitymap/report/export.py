"""Export a modalitymap.report/v1 report to disk (P060, T007).

Writes the book section 6.4 bundle: ``report.json``,
``pairwise_matrix.csv``, ``membership_patterns.csv``,
``batch_coverage.csv``, ``metadata_conflicts.csv`` and a static
offline ``index.html`` (inline CSS only, no external resources, no
scripts, every interpolated value HTML-escaped). Row-level
``observations.csv`` is written only on explicit opt-in
(``include_row_ids=True`` with an identity index); a default export
also removes a stale ``observations.csv`` left in the output
directory by an earlier opt-in export, so the default bundle never
silently retains row-level IDs.

All bytes are deterministic: JSON is sorted-key, 2-space indented,
UTF-8 with a trailing newline; CSVs use stable headers, report row
order, ``\\n`` line endings and empty cells for null coverages. The
report is schema-validated before anything is written (fail closed).

Safety properties (FIX-P060-05):

- CSV formula neutralization: any string cell (header or data) whose
  first character is one of ``= + - @ \\t \\r``, or whose first
  non-whitespace character (after spaces, newlines, carriage returns
  or tabs) is one of ``= + - @``, is prefixed with a
  single quote ``'`` so a spreadsheet cannot evaluate an
  attacker-controlled modality/field name as a formula. Numeric
  cells are unaffected (counts/coverages never carry those leading
  characters). ``report.json`` and ``index.html`` keep values
  verbatim (HTML-escaped where interpolated); only CSVs neutralize.
- Privacy-flag consistency: ``include_row_ids`` must agree with both
  ``report["privacy"]`` flags, otherwise the export is refused with
  ``MM_EXPORT_PRIVACY_FLAG_MISMATCH`` -- a bundle must never claim
  raw IDs are absent while shipping ``observations.csv``, nor claim
  they are present in a default bundle.
- Symlink refusal: if any bundle member path (the six fixed names
  plus ``observations.csv``) already exists as a symlink, or as a
  non-file, the export is refused and nothing is written, so an
  export can never overwrite a file outside the output directory
  through a pre-planted link.
- Atomic bundle swap: payloads are fully written to a staging
  directory inside the output directory, existing bundle files are
  copied aside as backups, and only then are the new files renamed
  into place (same-filesystem renames). A failure while staging or
  swapping rolls back: a pre-existing bundle stays byte-for-byte
  intact and no partial new bundle remains. Stale
  ``observations.csv`` removal on a default re-export happens inside
  the same swap, so it is rolled back too if the swap fails. (A hard
  process/machine crash mid-swap can still leave the staging
  directory behind; it is named ``.modalitymap-export-*``.)
"""

from __future__ import annotations

import csv
import hashlib
import html
import io
import json
import os
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from modalitymap.core.types import IdentityIndex, ModalityMapError
from modalitymap.report.schema import validate_report

__all__ = ["ExportManifest", "export_report"]

DEFAULT_FILES: tuple[str, ...] = (
    "report.json",
    "pairwise_matrix.csv",
    "membership_patterns.csv",
    "batch_coverage.csv",
    "metadata_conflicts.csv",
    "index.html",
)
OBSERVATIONS_FILE = "observations.csv"


@dataclass(frozen=True)
class ExportManifest:
    """Written export files with their SHA-256 digests (by file name)."""

    output_dir: Path
    files: tuple[Path, ...]
    sha256: dict[str, str]


#: Leading characters that make a spreadsheet evaluate a cell as a
#: formula (CSV/DDE injection). Cells starting with one of these are
#: neutralized with a leading single quote in every exported CSV.
_FORMULA_LEADING: frozenset[str] = frozenset("=+-@\t\r")


def _neutralize_csv_cell(cell: str) -> str:
    if cell and cell[0] in _FORMULA_LEADING:
        return "'" + cell
    # R1 P3-04: spreadsheets also evaluate cells like " =1+1" or
    # "\n=1+1" after trimming leading whitespace, so check the first
    # non-whitespace character too.
    stripped = cell.lstrip(" \n\r\t")
    if stripped and stripped[0] in "=+-@":
        return "'" + cell
    return cell


def _csv_bytes(header: list[str], rows: list[list[str]]) -> bytes:
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow([_neutralize_csv_cell(cell) for cell in header])
    writer.writerows(
        [[_neutralize_csv_cell(cell) for cell in row] for row in rows]
    )
    return buffer.getvalue().encode("utf-8")


def _number(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def _valid_counts(report: dict[str, Any]) -> dict[str, int]:
    """Per-modality valid identity counts, derived from the patterns."""
    counts = {modality: 0 for modality in report["modalities"]}
    for pattern in report["membership_patterns"]:
        for modality in pattern["modalities"]:
            counts[modality] += int(pattern["count"])
    return counts


def _pairwise_matrix_csv(report: dict[str, Any]) -> bytes:
    modalities: list[str] = report["modalities"]
    valid = _valid_counts(report)
    overlap: dict[str, int] = report["pairwise_overlap"]
    rows: list[list[str]] = []
    for row_modality in modalities:
        row = [row_modality]
        for col_modality in modalities:
            if row_modality == col_modality:
                row.append(str(valid[row_modality]))
            else:
                key = (
                    f"{row_modality}|{col_modality}"
                    if modalities.index(row_modality) < modalities.index(col_modality)
                    else f"{col_modality}|{row_modality}"
                )
                row.append(str(overlap.get(key, 0)))
        rows.append(row)
    return _csv_bytes(["modality", *modalities], rows)


def _membership_patterns_csv(report: dict[str, Any]) -> bytes:
    rows = [
        [
            "+".join(pattern["modalities"]),
            str(pattern["count"]),
            pattern["classification"],
            _number(pattern["orphan_expected"]),
        ]
        for pattern in report["membership_patterns"]
    ]
    return _csv_bytes(
        ["modalities", "count", "classification", "orphan_expected"], rows
    )


def _batch_coverage_csv(report: dict[str, Any]) -> bytes:
    rows = [
        [
            entry["modality"],
            entry["strata_field"],
            entry["strata_value"],
            str(entry["raw_rows"]),
            str(entry["valid_identities"]),
            str(entry["complete_identities"]),
            str(entry["paired_identities"]),
            _number(entry["complete_coverage"]),
            _number(entry["paired_coverage"]),
        ]
        for entry in report["batch_coverage"]
    ]
    return _csv_bytes(
        [
            "modality",
            "strata_field",
            "strata_value",
            "raw_rows",
            "valid_identities",
            "complete_identities",
            "paired_identities",
            "complete_coverage",
            "paired_coverage",
        ],
        rows,
    )


def _joined(mapping: dict[str, Any]) -> str:
    parts: list[str] = []
    for key in sorted(mapping):
        value = mapping[key]
        if isinstance(value, list):
            value = "+".join(str(item) for item in value)
        parts.append(f"{key}={_number(value)}")
    return ";".join(parts)


def _metadata_conflicts_csv(report: dict[str, Any]) -> bytes:
    rows = [
        [
            entry["field"],
            _number(entry["family_drift"]),
            str(entry["value_conflict_count"]),
            str(entry["missingness_difference_count"]),
            _joined(entry["dtypes_by_modality"]),
            _joined(entry["type_families_by_modality"]),
            _joined(entry["missing_fractions"]),
        ]
        for entry in report["metadata_audit"]
    ]
    return _csv_bytes(
        [
            "field",
            "family_drift",
            "value_conflict_count",
            "missingness_difference_count",
            "dtypes_by_modality",
            "type_families_by_modality",
            "missing_fractions",
        ],
        rows,
    )


def _observations_csv(identity_index: IdentityIndex) -> bytes:
    rows = [
        [
            record.modality,
            str(record.row_index),
            repr(record.key) if record.key is not None else "",
            record.status.value,
            record.reason.value,
        ]
        for record in identity_index.row_records
    ]
    return _csv_bytes(
        ["modality", "row_index", "identity_key", "status", "reason"], rows
    )


# ---------------------------------------------------------------------------
# Static HTML (offline, inline CSS, no scripts, escaped values)
# ---------------------------------------------------------------------------

_CSS = """
body { font-family: system-ui, sans-serif; margin: 2rem auto; max-width: 62rem;
  padding: 0 1rem; color: #1a1a1a; line-height: 1.45; }
h1 { font-size: 1.5rem; } h2 { font-size: 1.15rem; margin-top: 2rem; }
table { border-collapse: collapse; margin: 0.5rem 0 1rem; }
th, td { border: 1px solid #c9c9c9; padding: 0.3rem 0.6rem; text-align: left; }
th { background: #f0f0f0; }
.ok { color: #146c2e; font-weight: 600; }
.warn { color: #8a5a00; font-weight: 600; }
.bad { color: #a11212; font-weight: 600; }
.muted { color: #555; }
""".strip()


def _esc(value: Any) -> str:
    return html.escape(_number(value), quote=True)


def _table(headers: list[str], rows: list[list[str]]) -> str:
    head = "".join(f"<th>{_esc(header)}</th>" for header in headers)
    body_rows = []
    for row in rows:
        cells = "".join(f"<td>{cell}</td>" for cell in row)
        body_rows.append(f"<tr>{cells}</tr>")
    return f"<table><thead><tr>{head}</tr></thead><tbody>{''.join(body_rows)}</tbody></table>"


def _status_cell(count: int, *, level: str) -> str:
    """Count with a book 4.3 status class; text carries the meaning."""
    css = "ok" if count == 0 else level
    label = "none detected" if count == 0 else level
    return f'<span class="{css}">{count} ({label})</span>'


def _fraction(value: Any) -> str:
    if value is None:
        return "n/a (zero denominator)"
    return f"{float(value):.4f}"


def _index_html(report: dict[str, Any]) -> bytes:
    counts = report["counts"]
    modalities: list[str] = report["modalities"]
    valid = _valid_counts(report)
    identity = report["identity"]
    diagnostics = report["identity_diagnostics"]
    retention = report["retention_preview"]
    accounting = report["row_accounting"]
    privacy = report["privacy"]

    overview_rows = [
        ["Run ID", _esc(report["run_id"])],
        ["Expectation", _esc(report["expectation"])],
        ["Modalities", _esc(", ".join(modalities))],
        [
            "Identity",
            _esc(
                f"source={identity['source']}, "
                f"scope_fields={', '.join(identity['scope_fields']) or '(none)'}, "
                f"normalization={identity['normalization']}"
            ),
        ],
        ["Raw observations", _esc(counts["raw_observations"])],
        ["Unique valid identities (union)", _esc(counts["union"])],
        ["All-modality intersection", _esc(counts["all_modalities_intersection"])],
        ["Complete", _esc(counts["complete"])],
        ["Partial paired", _esc(counts["partial_paired"])],
        ["Modality-only", _esc(counts["modality_only"])],
        ["Orphan-expected", _status_cell(int(counts["orphan_expected"]), level="bad")],
        [
            "Duplicate-ambiguous keys",
            _status_cell(int(counts["duplicate_ambiguous_keys"]), level="bad"),
        ],
        [
            "Missing-identity rows",
            _status_cell(int(counts["missing_identity_rows"]), level="bad"),
        ],
        [
            "Row accounting",
            _esc(
                f"{accounting['classified_rows']} of {accounting['input_rows']} "
                f"rows classified; {accounting['unaccounted_rows']} unaccounted"
            ),
        ],
        [
            "Privacy",
            _esc(
                f"raw_ids_included={_number(privacy['raw_ids_included'])}, "
                "raw_metadata_values_included="
                f"{_number(privacy['raw_metadata_values_included'])}, "
                "strata_labels_included="
                f"{_number(privacy['strata_labels_included'])}"
            ),
        ],
    ]

    overlap: dict[str, int] = report["pairwise_overlap"]
    coverage: dict[str, Any] = report["pairwise_coverage"]
    pairwise_rows: list[list[str]] = []
    for index, first in enumerate(modalities):
        for second in modalities[index + 1 :]:
            pairwise_rows.append(
                [
                    _esc(f"{first} / {second}"),
                    _esc(overlap.get(f"{first}|{second}", 0)),
                    _esc(_fraction(coverage.get(f"{first}->{second}"))),
                    _esc(_fraction(coverage.get(f"{second}->{first}"))),
                ]
            )
    raw_by_modality: dict[str, int] = counts["raw_by_modality"]
    complete_rows = [
        [
            _esc(modality),
            _esc(raw_by_modality[modality]),
            _esc(valid[modality]),
            _esc(_fraction(report["complete_coverage"].get(modality))),
        ]
        for modality in modalities
    ]

    pattern_rows = [
        [
            _esc("+".join(pattern["modalities"])),
            _esc(pattern["count"]),
            _esc(pattern["classification"]),
            _esc(_number(pattern["orphan_expected"])),
        ]
        for pattern in report["membership_patterns"]
    ]

    batch_rows = [
        [
            _esc(entry["modality"]),
            _esc(entry["strata_field"]),
            _esc(entry["strata_value"]),
            _esc(entry["raw_rows"]),
            _esc(entry["valid_identities"]),
            _esc(entry["complete_identities"]),
            _esc(entry["paired_identities"]),
            _esc(_fraction(entry["complete_coverage"])),
            _esc(_fraction(entry["paired_coverage"])),
        ]
        for entry in report["batch_coverage"]
    ] or [['<span class="muted">No strata configured.</span>'] + [""] * 8]

    metadata_rows = [
        [
            _esc(entry["field"]),
            _esc(_number(entry["family_drift"])),
            _status_cell(int(entry["value_conflict_count"]), level="warn"),
            _esc(entry["missingness_difference_count"]),
            _esc(_joined(entry["dtypes_by_modality"])),
            _esc(_joined(entry["type_families_by_modality"])),
        ]
        for entry in report["metadata_audit"]
    ] or [['<span class="muted">No shared fields declared.</span>'] + [""] * 5]

    mismatch_rows = [
        [
            _esc(item["field"]),
            _esc(_joined(item["families_by_modality"])),
        ]
        for item in diagnostics["type_family_mismatches"]
    ] or [['<span class="ok">none detected</span>', ""]]

    limitation_items = "".join(
        f"<li>{_esc(note)}</li>" for note in report["limitations"]
    )
    diagnostic_items = "".join(
        f"<li>{_esc(line)}</li>" for line in report.get("diagnostics", [])
    )

    document = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>ModalityMap preflight report {_esc(report["run_id"])}</title>
<style>{_CSS}</style>
</head>
<body>
<h1>ModalityMap pairing preflight</h1>
<p class="muted">Aggregate structural preflight under the declared identity
rule. Status wording follows the project book: green means no conflict was
detected under the declared rules, not that the pairing is biologically
correct; yellow needs review; red is an anomaly under the declared
expectation. No single health score is computed -- every status shows its
count and rule.</p>
<h2>Overview</h2>
{_table(["Item", "Value"], overview_rows)}
<h2>Pairwise overlap and directional coverage</h2>
{_table(["Pair", "Shared identities", "Coverage first to second",
          "Coverage second to first"], pairwise_rows)}
{_table(["Modality", "Raw rows", "Valid identities", "Complete coverage"],
         complete_rows)}
<h2>Membership patterns</h2>
{_table(["Modalities", "Count", "Classification", "Orphan-expected"],
         pattern_rows)}
<h2>Batch coverage</h2>
{_table(["Modality", "Strata field", "Strata value", "Raw rows",
          "Valid identities", "Complete", "Paired", "Complete coverage",
          "Paired coverage"], batch_rows)}
<h2>Metadata conflicts</h2>
{_table(["Field", "Family drift", "Value conflicts",
          "Missingness differences", "Dtypes", "Type families"],
         metadata_rows)}
<h2>Retention preview</h2>
{_table(["Strategy", "Retained identities", "Retention"], [
    ["Intersection only", _esc(retention["intersection_retained"]),
     _esc(_fraction(retention["intersection_retention"]))],
    ["Union (explicit mask/padding downstream)",
     _esc(retention["union_retained"]),
     _esc("1.0000" if retention["union_retained"] else "n/a (zero denominator)")],
])}
<p class="muted">ModalityMap reports row counts for both strategies only;
it does not subset, pad or otherwise modify the data.</p>
<h2>Anomalies</h2>
{_table(["Identity field", "Type families by modality"], mismatch_rows)}
{_table(["Anomaly", "Count"], [
    ["Duplicate-ambiguous keys",
     _status_cell(int(diagnostics["duplicate_ambiguous"]["keys"]), level="bad")],
    ["Rows in duplicate-ambiguous groups",
     _esc(diagnostics["duplicate_ambiguous"]["rows"])],
    ["Missing-identity rows",
     _status_cell(int(diagnostics["missing_identity"]["rows"]), level="bad")],
    ["Orphan-expected identities",
     _status_cell(int(counts["orphan_expected"]), level="bad")],
])}
<ul>{diagnostic_items}</ul>
<h2>Limitations</h2>
<ul>{limitation_items}</ul>
</body>
</html>
"""
    return document.encode("utf-8")


def _check_bundle_member(destination: Path, name: str) -> None:
    """Refuse symlinked or non-file bundle members (write nothing)."""
    target = destination / name
    if target.is_symlink():
        raise ModalityMapError(
            f"refusing to export through symlinked bundle member "
            f"{name} in {destination}",
            code="MM_EXPORT_SYMLINK_REFUSED",
        )
    if target.exists() and not target.is_file():
        raise ModalityMapError(
            f"bundle member {name} in {destination} exists and is "
            f"not a regular file",
            code="MM_EXPORT_TARGET_NOT_FILE",
        )


def _write_bundle_atomically(
    destination: Path, names: list[str], payloads: dict[str, bytes]
) -> None:
    """Stage, back up, then rename the bundle into place.

    On any failure the destination keeps its previous bundle
    byte-for-byte (including a stale ``observations.csv`` that a
    default export would have removed) and no partial new bundle or
    staging directory remains.
    """
    staging_root = Path(
        tempfile.mkdtemp(prefix=".modalitymap-export-", dir=destination)
    )
    try:
        staging = staging_root / "new"
        backup = staging_root / "backup"
        staging.mkdir()
        backup.mkdir()
        for name in names:
            (staging / name).write_bytes(payloads[name])

        backed_up: list[str] = []
        for name in (*DEFAULT_FILES, OBSERVATIONS_FILE):
            _check_bundle_member(destination, name)
            existing = destination / name
            if existing.is_file():
                shutil.copyfile(existing, backup / name)
                backed_up.append(name)

        placed: list[str] = []
        try:
            for name in names:
                os.replace(staging / name, destination / name)
                placed.append(name)
            if OBSERVATIONS_FILE not in names:
                stale = destination / OBSERVATIONS_FILE
                if stale.is_symlink():
                    raise ModalityMapError(
                        f"refusing to remove symlinked bundle member "
                        f"{OBSERVATIONS_FILE} in {destination}",
                        code="MM_EXPORT_SYMLINK_REFUSED",
                    )
                if stale.exists():
                    stale.unlink()
        except BaseException:
            for name in placed:
                (destination / name).unlink(missing_ok=True)
            for name in backed_up:
                os.replace(backup / name, destination / name)
            raise
    finally:
        shutil.rmtree(staging_root, ignore_errors=True)


def _validate_index_row_counts(
    report: dict[str, Any], identity_index: IdentityIndex
) -> None:
    """Refuse an identity index whose row counts contradict the report.

    R1 P3-04: matching modality names alone would let observations.csv
    ship rows from a different run than report.json describes. Every
    count the report carries about rows -- raw per modality, valid per
    modality, duplicate-ambiguous rows, missing-identity rows -- must
    agree with the index (both its raw_counts and its row records).
    """
    counts = report["counts"]
    diagnostics = report["identity_diagnostics"]
    problems: list[str] = []
    if dict(identity_index.raw_counts) != dict(counts["raw_by_modality"]):
        problems.append(
            f"raw_counts {dict(identity_index.raw_counts)} != "
            f"counts.raw_by_modality {dict(counts['raw_by_modality'])}"
        )
    records_by_modality: dict[str, int] = {}
    valid_by_modality: dict[str, int] = {}
    for record in identity_index.row_records:
        records_by_modality[record.modality] = (
            records_by_modality.get(record.modality, 0) + 1
        )
        if record.status.value == "valid":
            valid_by_modality[record.modality] = (
                valid_by_modality.get(record.modality, 0) + 1
            )
    for modality in report["modalities"]:
        if records_by_modality.get(modality, 0) != counts["raw_by_modality"][modality]:
            problems.append(
                f"row records for {modality!r}: "
                f"{records_by_modality.get(modality, 0)} != raw rows "
                f"{counts['raw_by_modality'][modality]}"
            )
        if valid_by_modality.get(modality, 0) != counts["valid_by_modality"][modality]:
            problems.append(
                f"valid row records for {modality!r}: "
                f"{valid_by_modality.get(modality, 0)} != valid identities "
                f"{counts['valid_by_modality'][modality]}"
            )
    if len(identity_index.row_records) != counts["raw_observations"]:
        problems.append(
            f"total row records {len(identity_index.row_records)} != "
            f"counts.raw_observations {counts['raw_observations']}"
        )
    duplicate_rows = sum(
        len(rows)
        for groups in identity_index.duplicate_groups.values()
        for rows in groups.values()
    )
    if duplicate_rows != diagnostics["duplicate_ambiguous"]["rows"]:
        problems.append(
            f"duplicate-ambiguous rows {duplicate_rows} != report "
            f"{diagnostics['duplicate_ambiguous']['rows']}"
        )
    if identity_index.missing_identity_rows != counts["missing_identity_rows"]:
        problems.append(
            f"missing-identity rows {identity_index.missing_identity_rows} "
            f"!= report {counts['missing_identity_rows']}"
        )
    if problems:
        raise ModalityMapError(
            "identity index row counts do not match the report: "
            + "; ".join(problems),
            code="MM_EXPORT_INDEX_ROW_COUNT_MISMATCH",
        )


def export_report(
    report: dict[str, Any],
    output_dir: str | Path,
    include_row_ids: bool = False,
    identity_index: IdentityIndex | None = None,
) -> ExportManifest:
    """Write the export bundle for a validated report; return a manifest.

    Raises ``SchemaError`` for an invalid report and
    ``ModalityMapError`` with stable ``MM_EXPORT_*`` codes when the
    output path is an existing file (or a symlink to one),
    ``include_row_ids`` contradicts the report's privacy flags,
    row-level export was requested without an identity index (or
    with a mismatched one), or a bundle member path is a symlink or
    non-file. All refusals happen before anything is written; the
    bundle itself is swapped in atomically (see module docstring).
    """
    validate_report(report)
    privacy = report["privacy"]
    if (
        bool(privacy["raw_ids_included"]) != include_row_ids
        or bool(privacy["raw_metadata_values_included"]) != include_row_ids
    ):
        raise ModalityMapError(
            f"include_row_ids={include_row_ids} contradicts report "
            f"privacy flags raw_ids_included="
            f"{privacy['raw_ids_included']}, "
            f"raw_metadata_values_included="
            f"{privacy['raw_metadata_values_included']}; rebuild the "
            f"report with the matching include_row_ids setting",
            code="MM_EXPORT_PRIVACY_FLAG_MISMATCH",
        )
    destination = Path(output_dir)
    if destination.is_symlink() and not destination.is_dir():
        raise ModalityMapError(
            f"output path {destination} is a symlink to a non-directory",
            code="MM_EXPORT_OUTPUT_NOT_DIRECTORY",
        )
    if destination.exists() and not destination.is_dir():
        raise ModalityMapError(
            f"output path {destination} exists and is not a directory",
            code="MM_EXPORT_OUTPUT_NOT_DIRECTORY",
        )
    if include_row_ids:
        if identity_index is None:
            raise ModalityMapError(
                "include_row_ids=True requires an identity_index for "
                "observations.csv",
                code="MM_EXPORT_ROW_IDS_REQUIRE_INDEX",
            )
        if list(identity_index.modalities) != list(report["modalities"]):
            raise ModalityMapError(
                f"identity index modalities {identity_index.modalities} do "
                f"not match report modalities {report['modalities']}",
                code="MM_EXPORT_INDEX_MODALITY_MISMATCH",
            )
        _validate_index_row_counts(report, identity_index)
    if destination.is_dir():
        for name in (*DEFAULT_FILES, OBSERVATIONS_FILE):
            _check_bundle_member(destination, name)

    payloads: dict[str, bytes] = {
        "report.json": (
            json.dumps(report, sort_keys=True, indent=2, ensure_ascii=False)
            + "\n"
        ).encode("utf-8"),
        "pairwise_matrix.csv": _pairwise_matrix_csv(report),
        "membership_patterns.csv": _membership_patterns_csv(report),
        "batch_coverage.csv": _batch_coverage_csv(report),
        "metadata_conflicts.csv": _metadata_conflicts_csv(report),
        "index.html": _index_html(report),
    }
    if include_row_ids:
        assert identity_index is not None  # checked above
        payloads[OBSERVATIONS_FILE] = _observations_csv(identity_index)

    names = [
        *DEFAULT_FILES,
        *([OBSERVATIONS_FILE] if include_row_ids else []),
    ]
    destination.mkdir(parents=True, exist_ok=True)
    _write_bundle_atomically(destination, names, payloads)

    files = [destination / name for name in names]
    digests = {
        name: hashlib.sha256(payloads[name]).hexdigest() for name in names
    }
    return ExportManifest(
        output_dir=destination, files=tuple(files), sha256=digests
    )

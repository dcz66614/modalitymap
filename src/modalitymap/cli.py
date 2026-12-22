"""Command-line interface for ModalityMap (P060, T008).

Four commands share one pipeline (identity -> pairing -> metadata ->
coverage -> report -> export):

* ``inspect`` -- a ``.h5mu`` file, or 2-3 ``.h5ad`` files named with
  repeatable ``--modality NAME=PATH`` options. Inputs are opened
  backed read-only by the ``modalitymap.io`` loaders; only
  ``obs_names``/``obs`` metadata is ever read.
* ``demo`` -- a fixed synthetic preset (MM-A..MM-H) built in memory.
* ``benchmark`` -- timing of the core pipeline on in-memory synthetic
  tables; prints one JSON object and always exits 0 on valid input.
* ``validate-report`` -- schema- and semantics-check an exported
  ``report.json`` (duplicate JSON keys are rejected, ADR-002).

Expected failures (``InputError``/``ConfigError``/``SchemaError`` and
other ``ModalityMapError``s) print ``error [CODE]: message`` to stderr
and exit nonzero without a traceback. Usage mistakes (mixing the two
inspect input modes, an unknown preset, an out-of-range benchmark
modality count, ...) are Typer usage errors and also exit nonzero.

Privacy: the default export is aggregate-only. ``--include-row-ids``
opts in to row-level ``observations.csv`` plus metadata conflict
examples and prints a stderr privacy warning first. Strata group
labels are aggregate labels and do appear in the default report, so a
sample/donor/subject/patient/individual/batch-like ``--strata-key``
also prints a stderr warning.
"""

from __future__ import annotations

import dataclasses
import json
import math
import platform
import random
import statistics
import time
from pathlib import Path
from typing import Annotated, Any, NoReturn

import pandas as pd  # type: ignore[import-untyped]
import typer

from modalitymap import __version__
from modalitymap.config import MAIN_SEED, validate_run_config
from modalitymap.core.coverage import compute_batch_coverage
from modalitymap.core.identity import build_identity_keys
from modalitymap.core.metadata import audit_metadata
from modalitymap.core.pairing import analyze_pairing
from modalitymap.core.types import (
    OBS_NAMES_FIELD,
    Expectation,
    IdentityConfig,
    IdentitySource,
    MetadataAudit,
    ModalityInput,
    ModalityMapError,
    Normalization,
    PairingResult,
    RunConfig,
)
from modalitymap.report.build import build_report
from modalitymap.report.export import ExportManifest, export_report
from modalitymap.report.schema import validate_report

__all__ = ["app", "main"]

#: Synthetic presets exposed by ``demo`` (book section 7.1). The fixed
#: section 7.2 example is a test fixture, not a demo preset.
DEMO_PRESETS: tuple[str, ...] = (
    "MM-A",
    "MM-B",
    "MM-C",
    "MM-D",
    "MM-E",
    "MM-F",
    "MM-G",
    "MM-H",
)

app = typer.Typer(
    name="modalitymap",
    help=(
        "ModalityMap (P060) -- multi-omics cell identity pairing "
        "preflight checker. Local-only and read-only: inputs are "
        "opened backed, only obs_names/obs metadata is read, and the "
        "default report is aggregate-only."
    ),
    no_args_is_help=True,
    add_completion=False,
)


def _version_callback(value: bool) -> None:
    if value:
        typer.echo(f"modalitymap {__version__}")
        raise typer.Exit(0)


@app.callback()
def _root(
    version: Annotated[
        bool,
        typer.Option(
            "--version",
            callback=_version_callback,
            is_eager=True,
            help="Show the version and exit.",
        ),
    ] = False,
) -> None:
    """ModalityMap preflight commands."""


# ---------------------------------------------------------------------------
# Shared pipeline / summary / error handling
# ---------------------------------------------------------------------------


def _fail(error: ModalityMapError) -> NoReturn:
    """Print an expected error with its stable code; exit nonzero."""
    typer.echo(f"error [{error.code}]: {error.message}", err=True)
    raise typer.Exit(1)


def _run_pipeline(
    inputs: list[ModalityInput], config: RunConfig, out: Path
) -> tuple[PairingResult, MetadataAudit, dict[str, Any], ExportManifest]:
    """identity -> pairing -> metadata -> coverage -> report -> export."""
    validate_run_config(config)
    index = build_identity_keys(inputs, config.identity)
    pairing = analyze_pairing(index)
    metadata = audit_metadata(inputs, index, config.shared_field_map)
    coverage = compute_batch_coverage(inputs, index, pairing, config.strata_field_map)
    report = build_report(pairing, metadata, coverage, index, config)
    try:
        manifest = export_report(
            report,
            out,
            include_row_ids=config.include_row_ids,
            identity_index=index,
        )
    except OSError as exc:
        raise ModalityMapError(
            f"could not write report bundle to {out}: {exc}",
            code="MM_EXPORT_IO",
        ) from exc
    return pairing, metadata, report, manifest


def _print_summary(
    pairing: PairingResult,
    metadata: MetadataAudit,
    report: dict[str, Any],
    manifest: ExportManifest,
) -> None:
    counts = report["counts"]
    typer.echo(f"run_id: {report['run_id']}")
    typer.echo("modalities:")
    for modality in pairing.modalities:
        typer.echo(
            f"  {modality}: raw={pairing.raw_counts[modality]} "
            f"valid={pairing.modality_counts[modality]}"
        )
    typer.echo(f"union: {counts['union']}")
    typer.echo(f"intersection: {counts['all_modalities_intersection']}")
    typer.echo(f"complete: {counts['complete']}")
    typer.echo(f"partial_paired: {counts['partial_paired']}")
    typer.echo(f"modality_only: {counts['modality_only']}")
    typer.echo(f"orphan_expected: {counts['orphan_expected']}")
    typer.echo(f"duplicate_ambiguous_keys: {counts['duplicate_ambiguous_keys']}")
    typer.echo(f"missing_identity_rows: {counts['missing_identity_rows']}")
    typer.echo(
        "metadata_value_conflicts: "
        f"{sum(field.value_conflict_count for field in metadata.fields)}"
    )
    # Surface report diagnostics (identity scope, no valid
    # identities, disconnected pairs, type-family mismatches) in the
    # summary, not only inside report.json (T011 P2-15/P3-06).
    if report["diagnostics"]:
        typer.echo("diagnostics:")
        for line in report["diagnostics"]:
            typer.echo(f"  {line}")
    typer.echo(f"output_dir: {manifest.output_dir}")
    typer.echo(f"report_json: {manifest.output_dir / 'report.json'}")


def _warn_include_row_ids() -> None:
    typer.echo(
        "warning: --include-row-ids exports row-level identity data "
        "(observations.csv and metadata conflict examples) that may "
        "contain sensitive cell/sample identifiers; keep the output "
        "directory local and private.",
        err=True,
    )


#: Substrings (case-insensitive) marking a strata field whose group
#: labels are likely sample/donor/batch identifiers rather than
#: innocuous categories (T011 P2-10 heuristic, broadened FIX-P060-07).
_SENSITIVE_STRATA_SUBSTRINGS: tuple[str, ...] = (
    "sample",
    "donor",
    "subject",
    "patient",
    "individual",
    "batch",
)


def _warn_strata_labels(strata_key: str) -> None:
    typer.echo(
        f"warning: --strata-key {strata_key!r} looks like a "
        "sample/donor/batch field; its strata group labels will "
        "appear in the default report (batch_coverage) even without "
        "--include-row-ids.",
        err=True,
    )


# ---------------------------------------------------------------------------
# inspect
# ---------------------------------------------------------------------------


def _parse_modality_options(entries: list[str]) -> dict[str, Path]:
    paths: dict[str, Path] = {}
    for entry in entries:
        name, separator, raw_path = entry.partition("=")
        name = name.strip()
        raw_path = raw_path.strip()
        if not separator or not name or not raw_path:
            raise typer.BadParameter(
                f"--modality expects NAME=PATH, got {entry!r}",
                param_hint="--modality",
            )
        if name in paths:
            raise typer.BadParameter(
                f"duplicate --modality name {name!r}",
                param_hint="--modality",
            )
        paths[name] = Path(raw_path)
    return paths


@app.command("inspect")
def inspect_command(
    out: Annotated[
        Path,
        typer.Option(
            "--out",
            help="Output directory for the report bundle (created if needed).",
        ),
    ],
    input_path: Annotated[
        Path | None,
        typer.Argument(
            help="MuData .h5mu input file. Mutually exclusive with --modality."
        ),
    ] = None,
    modality: Annotated[
        list[str] | None,
        typer.Option(
            "--modality",
            help="AnnData input as NAME=PATH (e.g. rna=rna.h5ad); repeat for 2-3 modalities.",
        ),
    ] = None,
    expectation: Annotated[
        Expectation,
        typer.Option(
            "--expectation",
            help="Pairing expectation; changes orphan interpretation only.",
        ),
    ] = Expectation.MOSAIC,
    id_source: Annotated[
        IdentitySource,
        typer.Option(
            "--id-source",
            help="Identity source: obs_names, or obs columns named by --id-field.",
        ),
    ] = IdentitySource.OBS_NAMES,
    scope_key: Annotated[
        list[str] | None,
        typer.Option(
            "--scope-key",
            help="Obs column added to the identity fields of every modality "
            "(e.g. sample_id); repeatable.",
        ),
    ] = None,
    id_field: Annotated[
        list[str] | None,
        typer.Option(
            "--id-field",
            help="Identity field for --id-source obs_columns, applied to every "
            "modality; repeatable. Use obs_names to include obs_names.",
        ),
    ] = None,
    normalization: Annotated[
        Normalization,
        typer.Option(
            "--normalization",
            help="Identity normalization: exact, or trim surrounding whitespace.",
        ),
    ] = Normalization.EXACT,
    strata_key: Annotated[
        str | None,
        typer.Option(
            "--strata-key",
            help="Single strata (coverage) field for every modality, e.g. batch_id.",
        ),
    ] = None,
    shared_field: Annotated[
        list[str] | None,
        typer.Option(
            "--shared-field",
            help="Shared metadata field compared across modalities (same column "
            "name in every modality, e.g. donor_id); repeatable. Only declared "
            "fields are compared.",
        ),
    ] = None,
    include_row_ids: Annotated[
        bool,
        typer.Option(
            "--include-row-ids",
            help="Also export row-level observations.csv and conflict examples "
            "(prints a privacy warning).",
        ),
    ] = False,
    run_id: Annotated[
        str,
        typer.Option("--run-id", help="Deterministic run identifier for the report."),
    ] = "modalitymap-run",
) -> None:
    """Inspect a .h5mu file or 2-3 .h5ad files and export a preflight report."""
    modality_entries = modality or []
    if input_path is not None and modality_entries:
        raise typer.BadParameter(
            "give either a positional .h5mu file or --modality NAME=PATH "
            "options, not both"
        )
    if input_path is None and not modality_entries:
        raise typer.BadParameter(
            "give a positional .h5mu file or 2-3 --modality NAME=PATH options"
        )
    scope_keys = scope_key or []
    id_fields = id_field or []
    if id_source is IdentitySource.OBS_NAMES and id_fields:
        raise typer.BadParameter(
            "--id-field requires --id-source obs_columns",
            param_hint="--id-field",
        )
    if id_source is IdentitySource.OBS_COLUMNS and not id_fields:
        raise typer.BadParameter(
            "--id-source obs_columns requires at least one --id-field",
            param_hint="--id-field",
        )

    # Lazy import: the io loaders pull in anndata/mudata, which the
    # other commands (and --help) should not have to pay for.
    from modalitymap.io import load_h5ad_inputs, load_h5mu

    try:
        if input_path is not None:
            inputs = load_h5mu(input_path)
        else:
            inputs = load_h5ad_inputs(_parse_modality_options(modality_entries))

        modalities = tuple(modality_input.name for modality_input in inputs)
        if id_source is IdentitySource.OBS_NAMES:
            identity_fields = [*scope_keys, OBS_NAMES_FIELD]
        else:
            identity_fields = [*scope_keys, *id_fields]
        shared_fields = list(dict.fromkeys(shared_field or []))
        config = RunConfig(
            modalities=modalities,
            identity=IdentityConfig(
                source=id_source,
                fields_by_modality={name: list(identity_fields) for name in modalities},
                normalization=normalization,
                expectation=expectation,
            ),
            shared_field_map={
                field: {name: field for name in modalities} for field in shared_fields
            },
            strata_field_map=(
                {strata_key: {name: strata_key for name in modalities}}
                if strata_key is not None
                else {}
            ),
            include_row_ids=include_row_ids,
            run_id=run_id,
        )
        validate_run_config(config)
        if include_row_ids:
            _warn_include_row_ids()
        if strata_key is not None and any(
            marker in strata_key.lower()
            for marker in _SENSITIVE_STRATA_SUBSTRINGS
        ):
            _warn_strata_labels(strata_key)
        pairing, metadata, report, manifest = _run_pipeline(inputs, config, out)
    except ModalityMapError as error:
        _fail(error)
    _print_summary(pairing, metadata, report, manifest)


# ---------------------------------------------------------------------------
# demo
# ---------------------------------------------------------------------------


@app.command("demo")
def demo_command(
    out: Annotated[
        Path,
        typer.Option(
            "--out",
            help="Output directory for the report bundle (created if needed).",
        ),
    ],
    preset: Annotated[
        str,
        typer.Option(
            "--preset",
            help="Synthetic preset: MM-A, MM-B, MM-C, MM-D, MM-E, MM-F, MM-G or MM-H.",
        ),
    ] = "MM-A",
    seed: Annotated[
        int,
        typer.Option(
            "--seed",
            help="Seed recorded for reproducibility; presets are fixed "
            "synthetic tables, so the report is deterministic.",
        ),
    ] = MAIN_SEED,
    expectation: Annotated[
        Expectation | None,
        typer.Option(
            "--expectation",
            help="Override the preset's pairing expectation.",
        ),
    ] = None,
) -> None:
    """Run a fixed synthetic preset (MM-A..MM-H) and export its report."""
    if preset not in DEMO_PRESETS:
        raise typer.BadParameter(
            f"unknown preset {preset!r}; valid presets: {', '.join(DEMO_PRESETS)}",
            param_hint="--preset",
        )
    _ = seed  # presets are hand-planted; the seed documents reproducibility

    # Lazy import: keeps --help and validate-report light.
    from modalitymap.synthetic.presets import get_preset

    try:
        scenario = get_preset(preset)
        inputs = [scenario.tables[name].to_modality_input() for name in scenario.modalities]
        config = scenario.run_config(run_id=f"MM-DEMO-{preset}")
        if expectation is not None:
            config = dataclasses.replace(
                config,
                identity=dataclasses.replace(config.identity, expectation=expectation),
            )
        pairing, metadata, report, manifest = _run_pipeline(inputs, config, out)
    except ModalityMapError as error:
        _fail(error)
    typer.echo(f"preset: {preset}")
    _print_summary(pairing, metadata, report, manifest)


# ---------------------------------------------------------------------------
# benchmark
# ---------------------------------------------------------------------------


def _benchmark_inputs(cells: int, modalities: int, seed: int) -> list[ModalityInput]:
    """In-memory synthetic tables whose union is exactly ``cells``."""
    names = ("rna", "atac", "protein")[:modalities]
    rng = random.Random(seed)
    obs_names: dict[str, list[object]] = {name: [] for name in names}
    columns: dict[str, dict[str, list[object]]] = {
        name: {"sample_id": [], "batch_id": [], "donor_id": []} for name in names
    }
    for i in range(cells):
        roll = rng.random()
        if roll < 0.6:
            pattern = names
        elif roll < 0.85 and modalities > 2:
            omitted = rng.choice(names)
            pattern = tuple(name for name in names if name != omitted)
        else:
            pattern = (rng.choice(names),)
        for name in pattern:
            obs_names[name].append(f"C{i:06d}")
            columns[name]["sample_id"].append(f"s{i % 4}")
            columns[name]["batch_id"].append(f"b{i % 8}")
            columns[name]["donor_id"].append(f"d{i % 16}")
    return [
        ModalityInput(
            name=name,
            source_path=f"synthetic://benchmark/{name}",
            obs_names=obs_names[name],
            obs=pd.DataFrame(columns[name]),
            n_vars=0,
        )
        for name in names
    ]


@app.command("benchmark")
def benchmark_command(
    cells: Annotated[
        int,
        typer.Option("--cells", help="Union size (distinct identities) to generate."),
    ] = 10000,
    modalities: Annotated[
        int,
        typer.Option("--modalities", help="Number of modalities (2-3)."),
    ] = 3,
    repeat: Annotated[
        int,
        typer.Option("--repeat", help="Timed repetitions of the core pipeline."),
    ] = 20,
    seed: Annotated[
        int,
        typer.Option("--seed", help="Seed for the synthetic tables."),
    ] = MAIN_SEED,
) -> None:
    """Time identity+pairing+metadata+coverage on synthetic tables (JSON out)."""
    if modalities not in (2, 3):
        raise typer.BadParameter(
            f"--modalities must be 2 or 3, got {modalities}",
            param_hint="--modalities",
        )
    if cells < 1:
        raise typer.BadParameter(
            f"--cells must be positive, got {cells}", param_hint="--cells"
        )
    if repeat < 1:
        raise typer.BadParameter(
            f"--repeat must be positive, got {repeat}", param_hint="--repeat"
        )

    inputs = _benchmark_inputs(cells, modalities, seed)
    names = tuple(modality_input.name for modality_input in inputs)
    config = RunConfig(
        modalities=names,
        identity=IdentityConfig(
            source=IdentitySource.OBS_NAMES,
            fields_by_modality={name: [OBS_NAMES_FIELD] for name in names},
            normalization=Normalization.EXACT,
            expectation=Expectation.MOSAIC,
        ),
        shared_field_map={
            field: {name: field for name in names}
            for field in ("sample_id", "batch_id", "donor_id")
        },
        strata_field_map={"batch_id": {name: "batch_id" for name in names}},
        include_row_ids=False,
        run_id="MM-BENCHMARK",
    )

    # Generation and I/O are excluded; only the core pipeline is timed.
    durations: list[float] = []
    try:
        validate_run_config(config)
        for _ in range(repeat):
            start = time.perf_counter()
            index = build_identity_keys(inputs, config.identity)
            pairing = analyze_pairing(index)
            audit_metadata(inputs, index, config.shared_field_map)
            compute_batch_coverage(inputs, index, pairing, config.strata_field_map)
            durations.append(time.perf_counter() - start)
    except ModalityMapError as error:
        _fail(error)

    ordered = sorted(durations)
    p95 = ordered[max(0, math.ceil(0.95 * len(ordered)) - 1)]
    typer.echo(
        json.dumps(
            {
                "cells": cells,
                "modalities": modalities,
                "repeat": repeat,
                "seed": seed,
                "median_s": statistics.median(durations),
                "p95_s": p95,
                "max_s": max(durations),
                "python_version": platform.python_version(),
                "platform": platform.platform(),
            }
        )
    )


# ---------------------------------------------------------------------------
# validate-report
# ---------------------------------------------------------------------------


@app.command("validate-report")
def validate_report_command(
    report_path: Annotated[
        Path,
        typer.Argument(help="Path to an exported report.json."),
    ],
) -> None:
    """Validate a report.json against the modalitymap.report/v1 schema."""
    if not report_path.exists():
        typer.echo(
            f"error [MM_INPUT_FILE_NOT_FOUND]: report file not found: {report_path}",
            err=True,
        )
        raise typer.Exit(1)
    if not report_path.is_file():
        typer.echo(
            f"error [MM_INPUT_NOT_A_FILE]: report path is not a regular "
            f"file: {report_path}",
            err=True,
        )
        raise typer.Exit(1)
    try:
        text = report_path.read_text(encoding="utf-8")
    except OSError as exc:
        typer.echo(
            f"error [MM_INPUT_UNREADABLE]: could not read {report_path}: {exc}",
            err=True,
        )
        raise typer.Exit(1) from exc
    except UnicodeDecodeError as exc:
        typer.echo(
            f"error [MM_SCHEMA_INVALID_JSON]: {report_path}: not valid "
            f"UTF-8 JSON: {exc}",
            err=True,
        )
        raise typer.Exit(1) from exc
    def _no_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        # ADR-002: a duplicated key (e.g. a first bogus "schema" hidden
        # by a second) must fail closed, not last-key-wins.
        obj: dict[str, Any] = {}
        for key, value in pairs:
            if key in obj:
                raise ModalityMapError(
                    f"{report_path}: duplicate JSON object key {key!r}",
                    code="MM_REPORT_DUPLICATE_KEY",
                )
            obj[key] = value
        return obj

    try:
        report = json.loads(text, object_pairs_hook=_no_duplicate_keys)
    except ModalityMapError as error:
        _fail(error)
    except json.JSONDecodeError as exc:
        typer.echo(
            f"error [MM_SCHEMA_INVALID_JSON]: {report_path}: invalid JSON "
            f"at line {exc.lineno} column {exc.colno}: {exc.msg}",
            err=True,
        )
        raise typer.Exit(1) from exc
    try:
        validate_report(report)
    except ModalityMapError as error:
        _fail(error)
    typer.echo(f"OK {report['schema']} run_id={report['run_id']}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    """Console-script / ``python -m modalitymap`` entry point.

    Returns the process exit code instead of raising ``SystemExit`` so
    both entry points (and tests) can use it directly.
    """
    command = typer.main.get_command(app)
    try:
        # Standalone mode gives Typer's own usage-error formatting and
        # exit codes (2 for usage errors, the Exit code otherwise);
        # converting SystemExit back to a return value keeps main()
        # usable as both the console script and `python -m` entry.
        command.main(args=list(argv) if argv is not None else None)
    except SystemExit as exc:
        return int(exc.code) if isinstance(exc.code, int) else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Streamlit single-page UI for ModalityMap (P060, T009).

Run locally with::

    uv run streamlit run src/modalitymap/ui/app.py \
        --server.address 127.0.0.1 --server.headless true \
        --browser.gatherUsageStats false

The flags bind the server to loopback and turn usage stats off.
``.streamlit/config.toml`` sets the same values but Streamlit only
picks it up when launched from the repository root, so the flags
above are the cwd-independent form; do not drop them.

The page is a thin shell over the core API. After input selection it
shows the pre-run structure inspection (book section 4.1 step 2:
per-modality ``n_obs``/``n_vars``, ``obs_names`` uniqueness, ``.obs``
columns with dtypes) from the backed readers, which read only
``obs_names``/``obs`` metadata and never ``X``. On **Run** it loads
inputs (demo preset tables in memory, or local ``.h5mu`` / ``.h5ad``
paths opened backed read-only by ``modalitymap.io``), then runs
identity -> pairing -> metadata -> coverage -> report exactly as the
CLI does, stores the report dict and identity index in session state,
and renders overview metrics plus views A-E from that stored report.
No preflight computation happens until Run is clicked; changing a
widget only re-renders the stored state (with a "settings changed"
note) and refreshes the structure inspection when the selected input
changes.

Privacy (book section 10): local paths only -- there is no upload
widget copying user data; the server binds loopback and usage stats
are off (``.streamlit/config.toml``); this module contains no
external URLs and makes no network calls. Row-level detail
(``observations.csv`` and metadata conflict examples) is produced
only when the include-row-ids box was checked for the run, mirroring
the report redaction.
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any, Literal

import streamlit as st

from modalitymap.config import validate_run_config
from modalitymap.core.coverage import compute_batch_coverage
from modalitymap.core.identity import build_identity_keys
from modalitymap.core.metadata import audit_metadata
from modalitymap.core.pairing import analyze_pairing
from modalitymap.core.types import (
    OBS_NAMES_FIELD,
    Expectation,
    IdentityConfig,
    IdentityIndex,
    IdentitySource,
    ModalityInput,
    ModalityMapError,
    Normalization,
    RunConfig,
)
from modalitymap.report.build import build_report
from modalitymap.report.export import export_report
from modalitymap.synthetic.presets import get_preset
from modalitymap.ui import charts, components

__all__ = ["main"]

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

INPUT_MODE_DEMO = "Demo preset"
INPUT_MODE_H5MU = "Local .h5mu path"
INPUT_MODE_H5AD = "Local .h5ad paths"
INPUT_MODES: tuple[str, ...] = (INPUT_MODE_DEMO, INPUT_MODE_H5MU, INPUT_MODE_H5AD)

_MIME_TYPES = {
    ".json": "application/json",
    ".csv": "text/csv",
    ".html": "text/html",
}


def _parse_csv(text: str) -> list[str]:
    """Comma-separated text to a de-duplicated ordered field list."""
    fields: list[str] = []
    for part in text.split(","):
        field = part.strip()
        if field and field not in fields:
            fields.append(field)
    return fields


def _sync_demo_defaults(preset: str) -> None:
    """Prefill config widgets from a demo preset when it changes.

    Each preset plants a specific scenario (MM-C needs the sample_id
    scope, MM-E/MM-H need trim, MM-G excludes batch_id from the shared
    fields); syncing the widgets to the preset's own configuration
    keeps the demo truthful while leaving every value editable. The
    sync runs only when the selected preset changes, so manual edits
    survive reruns.
    """
    if st.session_state.get("mm_demo_preset_synced") == preset:
        return
    scenario = get_preset(preset)
    identity = scenario.identity_config
    scope_fields = [
        field
        for field in identity.fields_by_modality[scenario.modalities[0]]
        if field != OBS_NAMES_FIELD
    ]
    st.session_state["expectation"] = identity.expectation.value
    st.session_state["normalization"] = identity.normalization.value
    st.session_state["scope_key"] = ", ".join(scope_fields)
    st.session_state["strata_key"] = next(iter(scenario.strata_field_map), "")
    st.session_state["shared_fields"] = ", ".join(scenario.shared_field_map)
    st.session_state["mm_demo_preset_synced"] = preset


def _sync_input_mode_defaults(input_mode: str) -> None:
    """Reset config widgets to sane defaults when the mode changes.

    Demo mode prefills from the selected preset (see
    ``_sync_demo_defaults``); local modes start from the CLI defaults
    (mosaic, exact, no scope/strata/shared fields) so a first local
    run does not fail on demo columns the user's file may not have.
    Paths and modality names are separate widgets and are kept.
    """
    if st.session_state.get("mm_input_mode_synced") == input_mode:
        return
    st.session_state["mm_input_mode_synced"] = input_mode
    if input_mode == INPUT_MODE_DEMO:
        st.session_state.pop("mm_demo_preset_synced", None)
    else:
        st.session_state["expectation"] = Expectation.MOSAIC.value
        st.session_state["normalization"] = Normalization.EXACT.value
        st.session_state["scope_key"] = ""
        st.session_state["strata_key"] = ""
        st.session_state["shared_fields"] = ""


def _sidebar() -> dict[str, Any]:
    """Render the configuration sidebar; return the widget values."""
    st.sidebar.header("Configuration")
    input_mode = st.sidebar.selectbox(
        "Input mode", INPUT_MODES, key="input_mode"
    )
    _sync_input_mode_defaults(input_mode)

    preset = "MM-B"
    h5mu_path = ""
    h5ad_entries: list[tuple[str, str]] = []
    if input_mode == INPUT_MODE_DEMO:
        preset = st.sidebar.selectbox(
            "Demo preset (synthetic, in memory)",
            DEMO_PRESETS,
            index=DEMO_PRESETS.index("MM-B"),
            key="demo_preset",
            help="MM-A fully paired; MM-B mosaic; MM-C barcode reuse "
            "across samples; MM-D duplicates; MM-E missing identities; "
            "MM-F metadata drift/conflicts; MM-G modality-specific "
            "batch labels; MM-H trim collision. Selecting a preset "
            "prefills the configuration below with its planted setup.",
        )
        _sync_demo_defaults(preset)
    elif input_mode == INPUT_MODE_H5MU:
        h5mu_path = st.sidebar.text_input(
            "Local .h5mu path",
            key="h5mu_path",
            help="Path on this machine. The file is opened backed "
            "read-only; only obs_names/obs metadata is read and "
            "nothing is copied or uploaded.",
        )
    else:
        st.sidebar.caption(
            "Two or three local .h5ad paths, one per modality. Leave "
            "the third path empty for two modalities. Files are opened "
            "backed read-only; nothing is copied or uploaded."
        )
        for slot, default_name in enumerate(("rna", "atac", "protein")):
            name = st.sidebar.text_input(
                f"Modality {slot + 1} name",
                value=default_name,
                key=f"h5ad_name_{slot}",
            )
            path = st.sidebar.text_input(
                f"Modality {slot + 1} .h5ad path",
                key=f"h5ad_path_{slot}",
            )
            h5ad_entries.append((name.strip(), path.strip()))

    expectation = st.sidebar.selectbox(
        "Expectation",
        [Expectation.MOSAIC.value, Expectation.FULLY_PAIRED.value],
        key="expectation",
        help="fully_paired flags non-complete identities as "
        "orphan-expected; mosaic treats them as legitimate members. "
        "This changes interpretation only, never the data.",
    )
    normalization = st.sidebar.selectbox(
        "Identity normalization",
        [Normalization.EXACT.value, Normalization.TRIM.value],
        key="normalization",
        help="exact keeps identity strings untouched; trim strips "
        "leading/trailing whitespace. No case folding or fuzzy "
        "matching is ever applied.",
    )
    scope_key = st.sidebar.text_input(
        "Scope key(s), comma-separated (optional)",
        key="scope_key",
        help="Obs column(s) added to the identity key of every "
        "modality, e.g. sample_id when barcodes repeat across "
        "samples. Batch is not added unless you name it here.",
    )
    strata_key = st.sidebar.text_input(
        "Strata key (optional)",
        key="strata_key",
        help="Obs column for per-group coverage, e.g. batch_id. "
        "Strata group labels appear in the report as aggregate "
        "labels, so think twice before using a sample/donor field.",
    )
    shared_fields = st.sidebar.text_input(
        "Shared metadata fields, comma-separated (optional)",
        key="shared_fields",
        help="Only these declared fields are compared across "
        "modalities (same column name in each), e.g. "
        "sample_id, batch_id, donor_id.",
    )
    include_row_ids = st.sidebar.checkbox(
        "Include row-level IDs in exports",
        key="include_row_ids",
        help="Off by default: exports are aggregate-only.",
    )
    if include_row_ids:
        st.sidebar.warning(
            "Privacy warning: row-level export adds observations.csv "
            "with identity keys and shows metadata conflict example "
            "values. These may contain sensitive cell/sample "
            "identifiers -- keep downloads local and private."
        )
    run_clicked = st.sidebar.button("Run preflight", key="run_button", type="primary")

    return {
        "input_mode": input_mode,
        "preset": preset,
        "h5mu_path": h5mu_path.strip(),
        "h5ad_entries": h5ad_entries,
        "expectation": expectation,
        "normalization": normalization,
        "scope_key": scope_key,
        "strata_key": strata_key.strip(),
        "shared_fields": shared_fields,
        "include_row_ids": include_row_ids,
        "run_clicked": run_clicked,
    }


def _fingerprint(config: dict[str, Any]) -> tuple[Any, ...]:
    """Widget values that define a run (for the stale-settings note)."""
    return (
        config["input_mode"],
        config["preset"],
        config["h5mu_path"],
        tuple(config["h5ad_entries"]),
        config["expectation"],
        config["normalization"],
        config["scope_key"],
        config["strata_key"],
        config["shared_fields"],
        config["include_row_ids"],
    )


def _load_inputs(config: dict[str, Any]) -> tuple[list[ModalityInput], str]:
    """Load modality inputs for the selected mode; return (inputs, run_id)."""
    if config["input_mode"] == INPUT_MODE_DEMO:
        scenario = get_preset(config["preset"])
        inputs = [
            scenario.tables[name].to_modality_input() for name in scenario.modalities
        ]
        return inputs, f"MM-DEMO-{config['preset']}"

    # Lazy import: the io loaders pull in anndata/mudata, which demo
    # mode and the initial page render should not have to pay for.
    from modalitymap.io import load_h5ad_inputs, load_h5mu

    if config["input_mode"] == INPUT_MODE_H5MU:
        if not config["h5mu_path"]:
            raise ModalityMapError(
                "enter a local .h5mu path before running",
                code="MM_UI_PATH_REQUIRED",
            )
        return load_h5mu(Path(config["h5mu_path"])), "MM-UI-RUN"

    paths: dict[str, Path] = {}
    for name, path in config["h5ad_entries"]:
        if not path:
            continue
        if not name:
            raise ModalityMapError(
                f"modality name is empty for path {path!r}",
                code="MM_UI_MODALITY_NAME_REQUIRED",
            )
        if name in paths:
            raise ModalityMapError(
                f"duplicate modality name {name!r}",
                code="MM_UI_DUPLICATE_MODALITY",
            )
        paths[name] = Path(path)
    if len(paths) < 2:
        raise ModalityMapError(
            "enter local .h5ad paths for at least two modalities",
            code="MM_UI_PATH_REQUIRED",
        )
    return load_h5ad_inputs(paths), "MM-UI-RUN"


def _path_signature(path: str) -> tuple[Any, ...]:
    """(size, mtime_ns) for cache invalidation; missing files marked."""
    try:
        stat = Path(path).stat()
    except OSError:
        return ("missing", path)
    return (path, stat.st_size, stat.st_mtime_ns)


def _inspection_key(config: dict[str, Any]) -> tuple[Any, ...] | None:
    """Cache key for the pre-run structure inspection, or None.

    None means the current selection cannot be loaded yet (no path,
    fewer than two ``.h5ad`` entries, empty/duplicate modality
    names); the inspection is then skipped silently and Run remains
    the authoritative error surface.
    """
    if config["input_mode"] == INPUT_MODE_DEMO:
        return ("demo", config["preset"])
    if config["input_mode"] == INPUT_MODE_H5MU:
        if not config["h5mu_path"]:
            return None
        return ("h5mu", _path_signature(config["h5mu_path"]))
    entries = [(name, path) for name, path in config["h5ad_entries"] if path]
    names = [name for name, _ in entries]
    if len(entries) < 2 or not all(names) or len(set(names)) != len(names):
        return None
    return (
        "h5ad",
        tuple((name, _path_signature(path)) for name, path in entries),
    )


def _render_structure_inspection(config: dict[str, Any]) -> None:
    """Show book section 4.1 step 2 structure for the selected input.

    Inputs are loaded through the same backed readers as Run (never
    ``X``) and cached in session state keyed by the selection plus
    file size/mtime, so widget reruns do not re-read files. A load
    failure is a caption, not an error: Run reports it authoritatively.
    """
    key = _inspection_key(config)
    if key is None:
        return
    cached: (
        tuple[tuple[Any, ...], list[ModalityInput] | None, ModalityMapError | None]
        | None
    ) = st.session_state.get("mm_inspection")
    if cached is None or cached[0] != key:
        try:
            inputs, _run_id = _load_inputs(config)
            cached = (key, inputs, None)
        except ModalityMapError as error:
            cached = (key, None, error)
        st.session_state["mm_inspection"] = cached
    _key, cached_inputs, cached_error = cached
    if cached_error is not None:
        st.caption(
            "Input structure unavailable: "
            f"[{cached_error.code}] "
            f"{components.escape_markdown(cached_error.message)}"
        )
        return
    if cached_inputs is not None:
        components.structure_inspection(cached_inputs)


def _run(config: dict[str, Any]) -> None:
    """Run the core pipeline and store report + index in session state."""
    inputs, run_id = _load_inputs(config)
    modalities = tuple(modality_input.name for modality_input in inputs)
    identity_fields = [*_parse_csv(config["scope_key"]), OBS_NAMES_FIELD]
    shared_fields = _parse_csv(config["shared_fields"])
    strata_key = config["strata_key"]
    run_config = RunConfig(
        modalities=modalities,
        identity=IdentityConfig(
            source=IdentitySource.OBS_NAMES,
            fields_by_modality={name: list(identity_fields) for name in modalities},
            normalization=Normalization(config["normalization"]),
            expectation=Expectation(config["expectation"]),
        ),
        shared_field_map={
            field: {name: field for name in modalities} for field in shared_fields
        },
        strata_field_map=(
            {strata_key: {name: strata_key for name in modalities}}
            if strata_key
            else {}
        ),
        include_row_ids=bool(config["include_row_ids"]),
        run_id=run_id,
    )
    validate_run_config(run_config)
    index: IdentityIndex = build_identity_keys(inputs, run_config.identity)
    pairing = analyze_pairing(index)
    metadata = audit_metadata(inputs, index, run_config.shared_field_map)
    coverage = compute_batch_coverage(
        inputs, index, pairing, run_config.strata_field_map
    )
    report = build_report(pairing, metadata, coverage, index, run_config)

    # Generate the export bundle once, here, so widget reruns never
    # recompute anything; downloads serve these stored bytes.
    with tempfile.TemporaryDirectory(prefix="modalitymap-ui-") as tmp_dir:
        manifest = export_report(
            report,
            Path(tmp_dir),
            include_row_ids=run_config.include_row_ids,
            identity_index=index,
        )
        export_files = {
            path.name: path.read_bytes() for path in manifest.files
        }

    st.session_state["mm_report"] = report
    st.session_state["mm_identity_index"] = index
    st.session_state["mm_export_files"] = export_files
    st.session_state["mm_run_include_row_ids"] = run_config.include_row_ids
    st.session_state["mm_run_fingerprint"] = _fingerprint(config)


def _render_report(report: dict[str, Any]) -> None:
    """Render overview, views A-E, limitations, and export downloads."""
    index: IdentityIndex = st.session_state["mm_identity_index"]
    include_row_ids = bool(st.session_state.get("mm_run_include_row_ids", False))

    components.overview_metrics(report, raw_counts=index.raw_counts)

    tab_a, tab_b, tab_c, tab_d, tab_e = st.tabs(
        [
            "A · Pairwise matrix",
            "B · Membership patterns",
            "C · Batch coverage",
            "D · Anomalies",
            "E · Retention preview",
        ]
    )
    with tab_a:
        mode_value = st.radio(
            "Matrix values",
            ["counts", "coverage"],
            format_func=lambda value: (
                "Shared identity counts"
                if value == "counts"
                else "Directional coverage"
            ),
            horizontal=True,
            key="pairwise_mode",
        )
        mode: Literal["counts", "coverage"] = (
            "coverage" if mode_value == "coverage" else "counts"
        )
        st.plotly_chart(
            charts.pairwise_matrix_figure(report, mode=mode), width="stretch"
        )
        components.pairwise_table(report)
    with tab_b:
        st.plotly_chart(
            charts.membership_patterns_figure(report), width="stretch"
        )
        components.membership_patterns_table(report)
    with tab_c:
        st.plotly_chart(charts.batch_coverage_figure(report), width="stretch")
        components.batch_coverage_table(report)
    with tab_d:
        components.anomaly_tables(report, include_row_ids=include_row_ids)
    with tab_e:
        st.plotly_chart(charts.retention_figure(report), width="stretch")
        components.retention_preview_table(report)

    components.limitations_block(report)

    st.subheader("Export")
    st.caption(
        "Aggregate report bundle generated by the last run"
        + (
            ", including row-level observations.csv (opted in)."
            if include_row_ids
            else " (no raw cell IDs)."
        )
    )
    export_files: dict[str, bytes] = st.session_state.get("mm_export_files", {})
    columns = st.columns(max(1, len(export_files)))
    for column, (name, data) in zip(columns, export_files.items(), strict=False):
        column.download_button(
            f"Download {components.escape_markdown(name)}",
            data=data,
            file_name=name,
            mime=_MIME_TYPES.get(Path(name).suffix, "application/octet-stream"),
            key=f"download_{name}",
        )


def main() -> None:
    """Single-page ModalityMap preflight app."""
    st.set_page_config(page_title="ModalityMap preflight", layout="wide")
    st.title("ModalityMap — multi-omics pairing preflight")
    st.caption(
        "Local-only structural preflight: cell identity pairing, "
        "missing/duplicate identities, batch coverage, and declared "
        "metadata conflicts, before data enters an integration "
        "pipeline. Inputs stay on this machine and are opened "
        "read-only; only obs_names/obs metadata is read."
    )

    config = _sidebar()
    _render_structure_inspection(config)

    if config["run_clicked"]:
        try:
            _run(config)
        except ModalityMapError as error:
            # Clear any stale report so an error never sits next to
            # results from an earlier, different configuration.
            for key in (
                "mm_report",
                "mm_identity_index",
                "mm_export_files",
                "mm_run_include_row_ids",
                "mm_run_fingerprint",
            ):
                st.session_state.pop(key, None)
            # Error messages can embed untrusted names/paths; st.error
            # renders markdown, so escape the message (P1-01). The
            # code is an internal stable constant, shown verbatim.
            st.error(f"[{error.code}] {components.escape_markdown(error.message)}")

    report = st.session_state.get("mm_report")
    if report is None:
        st.info(
            "Configure the input in the sidebar, check the input "
            "structure above, then click **Run preflight**. No "
            "preflight runs until Run is clicked. The demo presets "
            "are synthetic and safe to explore."
        )
        components.limitations_block()
        return

    if st.session_state.get("mm_run_fingerprint") != _fingerprint(config):
        st.info(
            "Settings have changed since the last run; the results "
            "below are from that run. Click **Run preflight** to "
            "apply the new settings."
        )
    _render_report(report)


if __name__ == "__main__":
    main()

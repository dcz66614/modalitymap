"""Deterministic synthetic scenario generator (P060, T002).

Scenarios are built from planted identity *tokens*: each token carries a
canonical identity key, the set of modalities it belongs to (its
membership pattern), and canonical shared-metadata values. Family
builders then inject faults (duplicates, missing identities, barcode
reuse, dtype drift, value conflicts, trim collisions) as explicit
rendering overrides on top of the tokens.

The truth manifest is computed BY CONSTRUCTION from the planted tokens
and injections -- pattern arithmetic over the token list, never by
scanning the materialized tables with pairing logic and never by
calling the test oracle. The oracle independently re-derives the same
numbers from the tables; the T002 gate asserts they agree on all 1,000
scenarios.

Determinism: all randomness comes from ``random.Random`` seeded with
integers derived from the main seed; no set-iteration order leaks into
the output (patterns and columns are always built in modality order),
so the same seed produces byte-identical serializations across runs
and processes. See ``serialize_scenario`` / ``scenario_hash``.
"""

from __future__ import annotations

import hashlib
import json
import random
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import date, datetime

import numpy as np
import pandas as pd  # type: ignore[import-untyped]

from modalitymap.config import MAIN_SEED
from modalitymap.core.types import (
    OBS_NAMES_FIELD,
    Expectation,
    IdentityConfig,
    IdentitySource,
    ModalityInput,
    Normalization,
    RunConfig,
)

__all__ = [
    "ALL_MODALITIES",
    "FAMILY_COUNTS",
    "MissingRowSpec",
    "RawModalityTable",
    "Scenario",
    "TokenSpec",
    "TruthManifest",
    "build_scenario",
    "default_metadata",
    "generate_scenarios",
    "scenario_hash",
    "serialize_scenario",
]

ALL_MODALITIES: tuple[str, ...] = ("rna", "atac", "protein")

#: Plan section 8.1 family distribution for the 1,000-scenario gate.
FAMILY_COUNTS: dict[str, int] = {
    "fully_paired": 150,
    "mosaic": 200,
    "modality_only": 100,
    "duplicate": 120,
    "missing_empty": 100,
    "barcode_reused": 100,
    "dtype_drift": 80,
    "value_conflict": 80,
    "trim_collision": 40,
    "mixed_adversarial": 30,
}

SHARED_FIELDS: tuple[str, ...] = ("sample_id", "batch_id", "donor_id")

_FAMILY_ORDER: tuple[str, ...] = tuple(FAMILY_COUNTS)

# Canonical family ordering for stable type-family tuples.
_FAMILY_RANK: dict[str, int] = {
    name: rank
    for rank, name in enumerate(
        ("boolean", "integer", "numeric", "string", "categorical", "datetime", "mixed", "null")
    )
}


# ---------------------------------------------------------------------------
# Public data shapes
# ---------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class RawModalityTable:
    """In-memory synthetic modality table (T003 turns these into files)."""

    name: str
    obs_names: list[object]
    obs: pd.DataFrame
    n_vars: int = 0

    @property
    def n_obs(self) -> int:
        return len(self.obs)

    def to_modality_input(self, source_path: str | None = None) -> ModalityInput:
        return ModalityInput(
            name=self.name,
            source_path=source_path or f"synthetic://{self.name}",
            obs_names=list(self.obs_names),
            obs=self.obs.copy(),
            n_vars=self.n_vars,
        )


@dataclass(frozen=True)
class TruthManifest:
    """Expected results computed by construction from planted ground truth."""

    raw_observations: int
    modality_raw_counts: dict[str, int]
    modality_valid_counts: dict[str, int]
    union: int
    intersection: int
    complete: int
    partial_paired: int
    modality_only: int
    duplicate_ambiguous_keys: int
    missing_identity_rows: int
    pairwise_overlap: dict[str, int]
    membership_patterns: dict[str, int]  # "rna+atac" -> count
    row_accounting: dict[str, int]
    metadata_value_conflicts: dict[str, int]
    metadata_missingness_differences: dict[str, int]
    metadata_type_families: dict[str, dict[str, tuple[str, ...]]]
    metadata_missing_counts: dict[str, dict[str, int]]


@dataclass(frozen=True)
class TokenSpec:
    """One planted identity: canonical key, membership pattern, metadata.

    ``identity_render`` overrides the raw identity components rendered
    in one modality (e.g. a whitespace variant under TRIM).
    ``metadata_render`` overrides one shared field's rendered value in
    one modality (dtype drift / value conflicts / nulls).
    ``duplicates`` maps a modality to ``(extra_rows, render_or_None)``:
    that many extra rows carrying the same identity key are planted in
    the modality, making the key duplicate-ambiguous there.
    """

    key_components: tuple[object, ...]
    pattern: tuple[str, ...]
    metadata: dict[str, object]
    identity_render: dict[str, tuple[object, ...]] = field(default_factory=dict)
    metadata_render: dict[tuple[str, str], object] = field(default_factory=dict)
    duplicates: dict[str, tuple[int, tuple[object, ...] | None]] = field(default_factory=dict)


@dataclass(frozen=True)
class MissingRowSpec:
    """One planted row whose identity has a missing component."""

    modality: str
    components: tuple[object, ...]
    metadata: dict[str, object]


@dataclass(frozen=True, eq=False)
class Scenario:
    scenario_id: str
    family: str
    modalities: tuple[str, ...]
    tables: dict[str, RawModalityTable]
    identity_config: IdentityConfig
    shared_field_map: dict[str, dict[str, str]]
    strata_field_map: dict[str, dict[str, str]]
    truth: TruthManifest
    seed: int

    def run_config(self, run_id: str | None = None) -> RunConfig:
        return RunConfig(
            modalities=self.modalities,
            identity=self.identity_config,
            shared_field_map={k: dict(v) for k, v in self.shared_field_map.items()},
            strata_field_map={k: dict(v) for k, v in self.strata_field_map.items()},
            include_row_ids=False,
            run_id=run_id or self.scenario_id,
        )


def default_metadata(
    sample_id: object = "s1", batch_id: object = "b1", donor_id: object = "d1"
) -> dict[str, object]:
    return {"sample_id": sample_id, "batch_id": batch_id, "donor_id": donor_id}


# ---------------------------------------------------------------------------
# Construction-side value helpers (independent of the test oracle)
# ---------------------------------------------------------------------------


def _is_null(value: object) -> bool:
    if value is None:
        return True
    if isinstance(value, float) and np.isnan(value):
        return True
    return value is pd.NA or value is pd.NaT


def _value_family(value: object) -> str:
    if _is_null(value):
        return "null"
    if isinstance(value, (bool, np.bool_)):
        return "boolean"
    if isinstance(value, (int, np.integer)):
        return "integer"
    if isinstance(value, (float, np.floating)):
        return "numeric"
    if isinstance(value, str):
        return "string"
    if isinstance(value, (datetime, date, np.datetime64)):
        return "datetime"
    return "string"


def _metadata_equal(left: object, right: object) -> bool:
    """Book section 5.8 equality for two non-null metadata values."""
    left_family = _value_family(left)
    right_family = _value_family(right)
    if left_family in ("integer", "numeric") and right_family in ("integer", "numeric"):
        return float(left) == float(right)  # type: ignore[arg-type]
    if left_family != right_family:
        return False
    return bool(left == right)


def _families_of(values: Sequence[object], *, categorical: bool) -> tuple[str, ...]:
    non_null = [v for v in values if not _is_null(v)]
    if not non_null:
        return ("null",)
    if categorical:
        return ("categorical",)
    families = {_value_family(v) for v in non_null}
    if len(families) > 1:
        families.add("mixed")
    return tuple(sorted(families, key=lambda name: _FAMILY_RANK[name]))


def _encode_canonical(
    components: tuple[object, ...], normalization: Normalization
) -> tuple[tuple[str, object], ...]:
    """Generator-side typed encoding, used only for collision sanity checks."""
    encoded: list[tuple[str, object]] = []
    for value in components:
        if isinstance(value, (bool, np.bool_)):
            encoded.append(("bool", bool(value)))
        elif isinstance(value, (int, np.integer)):
            encoded.append(("int", int(value)))
        elif isinstance(value, (float, np.floating)):
            encoded.append(("float", float(value)))
        elif isinstance(value, str):
            text = value.strip() if normalization is Normalization.TRIM else value
            encoded.append(("str", text))
        else:
            encoded.append(("other", repr(value)))
    return tuple(encoded)


# ---------------------------------------------------------------------------
# Scenario construction
# ---------------------------------------------------------------------------


def build_scenario(
    *,
    scenario_id: str,
    family: str,
    modalities: Sequence[str],
    identity_fields: Sequence[str],
    tokens: Sequence[TokenSpec],
    missing_rows: Sequence[MissingRowSpec] = (),
    source: IdentitySource = IdentitySource.OBS_NAMES,
    normalization: Normalization = Normalization.EXACT,
    expectation: Expectation = Expectation.MOSAIC,
    shared_fields: Sequence[str] = SHARED_FIELDS,
    categorical_columns: frozenset[tuple[str, str]] = frozenset(),
    seed: int = MAIN_SEED,
) -> Scenario:
    """Materialize tables from planted tokens and compute truth by construction."""
    modality_tuple = tuple(modalities)
    fields = list(identity_fields)
    modality_rank = {name: rank for rank, name in enumerate(modality_tuple)}

    def ordered(pattern: Sequence[str]) -> tuple[str, ...]:
        return tuple(sorted(pattern, key=lambda name: modality_rank[name]))

    # Sanity: canonical keys must be unique, patterns non-empty and known.
    seen_keys: set[tuple[tuple[str, object], ...]] = set()
    for token in tokens:
        if len(token.key_components) != len(fields):
            raise ValueError(f"{scenario_id}: token key arity != identity fields")
        if not token.pattern or not set(token.pattern) <= set(modality_tuple):
            raise ValueError(f"{scenario_id}: token pattern outside modalities")
        encoded = _encode_canonical(token.key_components, normalization)
        if encoded in seen_keys:
            raise ValueError(f"{scenario_id}: duplicate canonical token key {encoded}")
        seen_keys.add(encoded)

    # Materialize rows per modality: (identity components, metadata dict).
    # The standard metadata columns are always materialized (batch_id is
    # needed as a stratum even when it is not a declared shared field);
    # ``shared_fields`` only controls the shared-field map and truth.
    materialized_fields = list(SHARED_FIELDS) + [
        f for f in shared_fields if f not in SHARED_FIELDS
    ]
    rows: dict[str, list[tuple[tuple[object, ...], dict[str, object]]]] = {
        m: [] for m in modality_tuple
    }
    for token in tokens:
        for modality in ordered(token.pattern):
            components = token.identity_render.get(modality, token.key_components)
            metadata = {
                f: token.metadata_render.get((f, modality), token.metadata[f])
                for f in materialized_fields
            }
            rows[modality].append((components, metadata))
            if modality in token.duplicates:
                extra_rows, render = token.duplicates[modality]
                dup_components = render if render is not None else components
                for _ in range(extra_rows):
                    rows[modality].append((dup_components, dict(metadata)))
    for missing in missing_rows:
        rows[missing.modality].append(
            (missing.components, {f: missing.metadata[f] for f in materialized_fields})
        )

    tables: dict[str, RawModalityTable] = {}
    for modality in modality_tuple:
        modality_rows = rows[modality]
        obs_names: list[object] = []
        columns: dict[str, list[object]] = {}
        column_order: list[str] = []
        for name in fields:
            if name != OBS_NAMES_FIELD:
                columns[name] = []
                column_order.append(name)
        for name in materialized_fields:
            if name not in columns:
                columns[name] = []
                column_order.append(name)
        for row_index, (components, metadata) in enumerate(modality_rows):
            component_by_field = dict(zip(fields, components, strict=True))
            if OBS_NAMES_FIELD in component_by_field:
                obs_names.append(component_by_field[OBS_NAMES_FIELD])
            else:
                obs_names.append(f"{modality}_obs{row_index}")
            for name in column_order:
                if name in component_by_field:
                    columns[name].append(component_by_field[name])
                else:
                    columns[name].append(metadata[name])
        frame_data: dict[str, object] = {}
        for name in column_order:
            values = columns[name]
            if (modality, name) in categorical_columns:
                frame_data[name] = pd.Categorical(values)
            else:
                frame_data[name] = values
        tables[modality] = RawModalityTable(
            name=modality,
            obs_names=obs_names,
            obs=pd.DataFrame(frame_data),
            n_vars=50,
        )

    truth = _truth_by_construction(
        modality_tuple=modality_tuple,
        tokens=tokens,
        missing_rows=missing_rows,
        rows=rows,
        identity_fields=fields,
        shared_fields=list(shared_fields),
        categorical_columns=categorical_columns,
        ordered=ordered,
    )

    return Scenario(
        scenario_id=scenario_id,
        family=family,
        modalities=modality_tuple,
        tables=tables,
        identity_config=IdentityConfig(
            source=source,
            fields_by_modality={m: list(fields) for m in modality_tuple},
            normalization=normalization,
            expectation=expectation,
        ),
        shared_field_map={f: {m: f for m in modality_tuple} for f in shared_fields},
        strata_field_map={"batch_id": {m: "batch_id" for m in modality_tuple}},
        truth=truth,
        seed=seed,
    )


def _truth_by_construction(
    *,
    modality_tuple: tuple[str, ...],
    tokens: Sequence[TokenSpec],
    missing_rows: Sequence[MissingRowSpec],
    rows: dict[str, list[tuple[tuple[object, ...], dict[str, object]]]],
    identity_fields: list[str],
    shared_fields: list[str],
    categorical_columns: frozenset[tuple[str, str]],
    ordered: object,
) -> TruthManifest:
    """Derive expected counts from planted patterns and injections only."""
    order = ordered  # callable: pattern -> modality-ordered tuple
    k = len(modality_tuple)

    def row_field_value(
        components: tuple[object, ...], metadata: dict[str, object], logical: str
    ) -> object:
        # A shared field that is also an identity field takes its value
        # from the identity component (e.g. sample_id scope), not from
        # the row's metadata dict.
        if logical in identity_fields:
            return components[identity_fields.index(logical)]
        return metadata[logical]

    def token_field_value(token: TokenSpec, modality: str, logical: str) -> object:
        if logical in identity_fields:
            components = token.identity_render.get(modality, token.key_components)
            return components[identity_fields.index(logical)]
        return token.metadata_render.get((logical, modality), token.metadata[logical])

    effective_patterns: list[tuple[str, ...]] = []
    duplicate_groups = 0
    for token in tokens:
        duplicated = set(token.duplicates)
        duplicate_groups += len(duplicated & set(token.pattern))
        effective = order(tuple(m for m in token.pattern if m not in duplicated))  # type: ignore[operator]
        effective_patterns.append(effective)

    live = [pattern for pattern in effective_patterns if pattern]
    union = len(live)
    complete = sum(1 for p in live if len(p) == k)
    partial = sum(1 for p in live if 2 <= len(p) < k)
    only = sum(1 for p in live if len(p) == 1)

    pairwise: dict[str, int] = {}
    for i, first in enumerate(modality_tuple):
        for second in modality_tuple[i + 1 :]:
            pairwise[f"{first}|{second}"] = sum(
                1 for p in live if first in p and second in p
            )

    patterns: dict[str, int] = {}
    for pattern in live:
        key = "+".join(pattern)
        patterns[key] = patterns.get(key, 0) + 1

    modality_raw = {m: len(rows[m]) for m in modality_tuple}
    modality_valid = {m: sum(1 for p in live if m in p) for m in modality_tuple}
    raw_total = sum(modality_raw.values())
    missing_total = len(missing_rows)

    # Metadata truth from planted renderings (construction data, not tables).
    conflicts: dict[str, int] = {}
    missingness_diffs: dict[str, int] = {}
    families: dict[str, dict[str, tuple[str, ...]]] = {}
    missing_counts: dict[str, dict[str, int]] = {}
    for logical in shared_fields:
        families[logical] = {}
        missing_counts[logical] = {}
        for modality in modality_tuple:
            values = [
                row_field_value(components, metadata, logical)
                for components, metadata in rows[modality]
            ]
            families[logical][modality] = _families_of(
                values, categorical=(modality, logical) in categorical_columns
            )
            missing_counts[logical][modality] = sum(1 for v in values if _is_null(v))
        conflict_count = 0
        diff_count = 0
        for token, effective in zip(tokens, effective_patterns, strict=True):
            if len(effective) < 2:
                continue
            rendered = [token_field_value(token, m, logical) for m in effective]
            non_null = [v for v in rendered if not _is_null(v)]
            if non_null and len(non_null) < len(rendered):
                diff_count += 1
            if len(non_null) >= 2 and not all(
                _metadata_equal(non_null[0], other) for other in non_null[1:]
            ):
                conflict_count += 1
        conflicts[logical] = conflict_count
        missingness_diffs[logical] = diff_count

    return TruthManifest(
        raw_observations=raw_total,
        modality_raw_counts=modality_raw,
        modality_valid_counts=modality_valid,
        union=union,
        intersection=complete,
        complete=complete,
        partial_paired=partial,
        modality_only=only,
        duplicate_ambiguous_keys=duplicate_groups,
        missing_identity_rows=missing_total,
        pairwise_overlap=pairwise,
        membership_patterns=patterns,
        row_accounting={
            "input_rows": raw_total,
            "classified_rows": raw_total,
            "unaccounted_rows": 0,
        },
        metadata_value_conflicts=conflicts,
        metadata_missingness_differences=missingness_diffs,
        metadata_type_families=families,
        metadata_missing_counts=missing_counts,
    )


# ---------------------------------------------------------------------------
# Stable serialization (determinism evidence)
# ---------------------------------------------------------------------------


def _encode_value(value: object) -> dict[str, object]:
    if value is None:
        return {"t": "null"}
    if value is pd.NA:
        return {"t": "pd_na"}
    if value is pd.NaT:
        return {"t": "nat"}
    if isinstance(value, (bool, np.bool_)):
        return {"t": "bool", "v": bool(value)}
    if isinstance(value, (int, np.integer)):
        return {"t": "int", "v": int(value)}
    if isinstance(value, (float, np.floating)):
        number = float(value)
        return {"t": "float", "v": "nan" if np.isnan(number) else repr(number)}
    if isinstance(value, str):
        return {"t": "str", "v": value}
    if isinstance(value, (datetime, date, np.datetime64)):
        return {"t": "datetime", "v": str(value)}
    return {"t": "other", "v": repr(value)}


def serialize_scenario(scenario: Scenario) -> bytes:
    """Serialize a scenario deterministically (stable across processes)."""
    tables_payload: dict[str, object] = {}
    for modality in scenario.modalities:
        table = scenario.tables[modality]
        columns_payload: list[object] = []
        for column in table.obs.columns:
            series = table.obs[column]
            columns_payload.append(
                {
                    "name": str(column),
                    "dtype": str(series.dtype),
                    "values": [_encode_value(v) for v in series.tolist()],
                }
            )
        tables_payload[modality] = {
            "obs_names": [_encode_value(v) for v in table.obs_names],
            "columns": columns_payload,
            "n_vars": table.n_vars,
        }
    payload = {
        "scenario_id": scenario.scenario_id,
        "family": scenario.family,
        "modalities": list(scenario.modalities),
        "identity": {
            "source": scenario.identity_config.source.value,
            "fields_by_modality": scenario.identity_config.fields_by_modality,
            "normalization": scenario.identity_config.normalization.value,
            "expectation": scenario.identity_config.expectation.value,
        },
        "shared_field_map": scenario.shared_field_map,
        "tables": tables_payload,
    }
    return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")


def scenario_hash(scenario: Scenario) -> str:
    return hashlib.sha256(serialize_scenario(scenario)).hexdigest()


# ---------------------------------------------------------------------------
# Family builders
# ---------------------------------------------------------------------------


def _all_patterns(modalities: tuple[str, ...]) -> list[tuple[str, ...]]:
    patterns: list[tuple[str, ...]] = []
    for mask in range(1, 1 << len(modalities)):
        patterns.append(tuple(m for i, m in enumerate(modalities) if mask & (1 << i)))
    return patterns


def _token_metadata(index: int) -> dict[str, object]:
    return default_metadata(
        sample_id=f"s{1 + index % 2}",
        batch_id=f"b{1 + index % 2}",
        donor_id=f"d{1 + index % 2}",
    )


def _simple_tokens(
    patterns: Sequence[tuple[str, ...]], *, prefix: str = "C"
) -> list[TokenSpec]:
    return [
        TokenSpec(
            key_components=(f"{prefix}{index:03d}",),
            pattern=pattern,
            metadata=_token_metadata(index),
        )
        for index, pattern in enumerate(patterns)
    ]


def _mosaic_patterns(
    rng: random.Random, modalities: tuple[str, ...], count: int
) -> list[tuple[str, ...]]:
    pool = _all_patterns(modalities)
    patterns: list[tuple[str, ...]] = [modalities]
    if len(modalities) == 3:
        patterns.append((modalities[0], modalities[1]))
        patterns.append((modalities[0],))
    while len(patterns) < count:
        patterns.append(rng.choice(pool))
    rng.shuffle(patterns)
    return patterns[:count]


def _build_family(
    family: str,
    family_index: int,
    scenario_id: str,
    seed: int,
    rng: random.Random,
) -> Scenario:
    modalities = ALL_MODALITIES[:2] if family_index % 5 == 4 else ALL_MODALITIES
    builder = _FAMILY_BUILDERS[family]
    return builder(scenario_id, seed, rng, modalities, family_index)


def _family_fully_paired(
    scenario_id: str, seed: int, rng: random.Random, modalities: tuple[str, ...], idx: int
) -> Scenario:
    count = rng.randint(4, 10)
    tokens = _simple_tokens([modalities] * count)
    return build_scenario(
        scenario_id=scenario_id,
        family="fully_paired",
        modalities=modalities,
        identity_fields=[OBS_NAMES_FIELD],
        tokens=tokens,
        expectation=Expectation.FULLY_PAIRED,
        seed=seed,
    )


def _family_mosaic(
    scenario_id: str, seed: int, rng: random.Random, modalities: tuple[str, ...], idx: int
) -> Scenario:
    patterns = _mosaic_patterns(rng, modalities, rng.randint(6, 12))
    return build_scenario(
        scenario_id=scenario_id,
        family="mosaic",
        modalities=modalities,
        identity_fields=[OBS_NAMES_FIELD],
        tokens=_simple_tokens(patterns),
        seed=seed,
    )


def _family_modality_only(
    scenario_id: str, seed: int, rng: random.Random, modalities: tuple[str, ...], idx: int
) -> Scenario:
    count = rng.randint(4, 9)
    patterns = [(modalities[i % len(modalities)],) for i in range(count)]
    rng.shuffle(patterns)
    return build_scenario(
        scenario_id=scenario_id,
        family="modality_only",
        modalities=modalities,
        identity_fields=[OBS_NAMES_FIELD],
        tokens=_simple_tokens(patterns),
        seed=seed,
    )


def _family_duplicate(
    scenario_id: str, seed: int, rng: random.Random, modalities: tuple[str, ...], idx: int
) -> Scenario:
    patterns = _mosaic_patterns(rng, modalities, rng.randint(5, 9))
    tokens = _simple_tokens(patterns)
    duplicate_targets = rng.sample(range(len(tokens)), k=min(len(tokens), rng.randint(1, 3)))
    for token_index in duplicate_targets:
        token = tokens[token_index]
        modality = rng.choice(list(token.pattern))
        extra = 2 if rng.random() < 0.25 else 1
        tokens[token_index] = TokenSpec(
            key_components=token.key_components,
            pattern=token.pattern,
            metadata=token.metadata,
            duplicates={modality: (extra, None)},
        )
    return build_scenario(
        scenario_id=scenario_id,
        family="duplicate",
        modalities=modalities,
        identity_fields=[OBS_NAMES_FIELD],
        tokens=tokens,
        seed=seed,
    )


def _family_missing_empty(
    scenario_id: str, seed: int, rng: random.Random, modalities: tuple[str, ...], idx: int
) -> Scenario:
    patterns = _mosaic_patterns(rng, modalities, rng.randint(4, 8))
    tokens = _simple_tokens(patterns)
    missing_values: list[object] = [None, "", float("nan"), pd.NA]
    missing_rows: list[MissingRowSpec] = []
    for j in range(rng.randint(1, 4)):
        missing_rows.append(
            MissingRowSpec(
                modality=rng.choice(list(modalities)),
                components=(missing_values[j % len(missing_values)],),
                metadata=_token_metadata(j),
            )
        )
    return build_scenario(
        scenario_id=scenario_id,
        family="missing_empty",
        modalities=modalities,
        identity_fields=["cell_id"],
        tokens=tokens,
        missing_rows=missing_rows,
        source=IdentitySource.OBS_COLUMNS,
        seed=seed,
    )


def _family_barcode_reused(
    scenario_id: str, seed: int, rng: random.Random, modalities: tuple[str, ...], idx: int
) -> Scenario:
    barcodes = [f"BC{j:02d}" for j in range(rng.randint(2, 4))]
    samples = ["s1", "s2"]
    combos = [(sample, barcode) for sample in samples for barcode in barcodes]
    rng.shuffle(combos)
    combos = combos[: rng.randint(4, len(combos))]
    patterns = _mosaic_patterns(rng, modalities, len(combos))
    tokens = [
        TokenSpec(
            key_components=(sample, barcode),
            pattern=pattern,
            metadata=default_metadata(
                sample_id=sample,
                batch_id=f"b{1 + i % 2}",
                donor_id=f"d{1 + i % 2}",
            ),
        )
        for i, ((sample, barcode), pattern) in enumerate(zip(combos, patterns, strict=True))
    ]
    return build_scenario(
        scenario_id=scenario_id,
        family="barcode_reused",
        modalities=modalities,
        identity_fields=["sample_id", OBS_NAMES_FIELD],
        tokens=tokens,
        seed=seed,
    )


def _family_dtype_drift(
    scenario_id: str, seed: int, rng: random.Random, modalities: tuple[str, ...], idx: int
) -> Scenario:
    if idx % 2 == 0:
        # Metadata dtype drift: batch_id rendered int / str / float.
        patterns = _mosaic_patterns(rng, modalities, rng.randint(4, 8))
        tokens: list[TokenSpec] = []
        for i, pattern in enumerate(patterns):
            batch_number = 1 + i % 2
            renders: dict[tuple[str, str], object] = {}
            for modality in modalities:
                if modality == modalities[0]:
                    renders[("batch_id", modality)] = batch_number
                elif modality == modalities[1]:
                    renders[("batch_id", modality)] = str(batch_number)
                else:
                    renders[("batch_id", modality)] = float(batch_number)
            tokens.append(
                TokenSpec(
                    key_components=(f"C{i:03d}",),
                    pattern=pattern,
                    metadata=default_metadata(
                        sample_id=f"s{1 + i % 2}",
                        batch_id=batch_number,
                        donor_id=f"d{1 + i % 2}",
                    ),
                    metadata_render=renders,
                )
            )
        categorical = (
            frozenset({(modalities[1], "batch_id")}) if idx % 4 == 0 else frozenset()
        )
        return build_scenario(
            scenario_id=scenario_id,
            family="dtype_drift",
            modalities=modalities,
            identity_fields=[OBS_NAMES_FIELD],
            tokens=tokens,
            categorical_columns=categorical,
            seed=seed,
        )
    # Identity type mismatch: int 1 / "1" / 1.0 never pair (strict typing).
    tokens = []
    numbers = list(range(1, rng.randint(3, 5) + 1))
    counter = 0
    for number in numbers:
        for modality in modalities:
            if modality == modalities[0]:
                key: tuple[object, ...] = (number,)
            elif modality == modalities[1]:
                key = (str(number),)
            else:
                key = (float(number),)
            tokens.append(
                TokenSpec(
                    key_components=key,
                    pattern=(modality,),
                    metadata=_token_metadata(counter),
                )
            )
            counter += 1
    for j in range(rng.randint(1, 2)):
        tokens.append(
            TokenSpec(
                key_components=(f"S{j}",),
                pattern=modalities,
                metadata=_token_metadata(counter),
            )
        )
        counter += 1
    return build_scenario(
        scenario_id=scenario_id,
        family="dtype_drift",
        modalities=modalities,
        identity_fields=["cell_id"],
        tokens=tokens,
        source=IdentitySource.OBS_COLUMNS,
        seed=seed,
    )


def _family_value_conflict(
    scenario_id: str, seed: int, rng: random.Random, modalities: tuple[str, ...], idx: int
) -> Scenario:
    count = rng.randint(5, 9)
    patterns = [modalities] * min(3, count) + _mosaic_patterns(
        rng, modalities, max(0, count - 3)
    )
    tokens = _simple_tokens(patterns[:count])
    # Token 0: donor conflict in the second modality. Token 1: null donor
    # in the last modality (missingness difference, not a conflict).
    first = tokens[0]
    tokens[0] = TokenSpec(
        key_components=first.key_components,
        pattern=first.pattern,
        metadata=first.metadata,
        metadata_render={("donor_id", modalities[1]): "d9"},
    )
    second = tokens[1]
    tokens[1] = TokenSpec(
        key_components=second.key_components,
        pattern=second.pattern,
        metadata=second.metadata,
        metadata_render={("donor_id", modalities[-1]): None},
    )
    if rng.random() < 0.5 and len(tokens) > 2:
        third = tokens[2]
        tokens[2] = TokenSpec(
            key_components=third.key_components,
            pattern=third.pattern,
            metadata=third.metadata,
            metadata_render={("sample_id", modalities[0]): "s9"},
        )
    return build_scenario(
        scenario_id=scenario_id,
        family="value_conflict",
        modalities=modalities,
        identity_fields=[OBS_NAMES_FIELD],
        tokens=tokens,
        seed=seed,
    )


def _family_trim_collision(
    scenario_id: str, seed: int, rng: random.Random, modalities: tuple[str, ...], idx: int
) -> Scenario:
    count = rng.randint(4, 7)
    patterns = [modalities] * 2 + _mosaic_patterns(rng, modalities, count - 2)
    tokens = _simple_tokens(patterns[:count])
    # Token 0: whitespace variant in the second modality still pairs
    # under TRIM. Token 1: an extra whitespace row in the first modality
    # collides with the clean row -> duplicate-ambiguous under TRIM.
    first = tokens[0]
    barcode0 = str(first.key_components[0])
    tokens[0] = TokenSpec(
        key_components=first.key_components,
        pattern=first.pattern,
        metadata=first.metadata,
        identity_render={modalities[1]: (f" {barcode0} ",)},
    )
    second = tokens[1]
    barcode1 = str(second.key_components[0])
    tokens[1] = TokenSpec(
        key_components=second.key_components,
        pattern=second.pattern,
        metadata=second.metadata,
        duplicates={modalities[0]: (1, (f" {barcode1}",))},
    )
    return build_scenario(
        scenario_id=scenario_id,
        family="trim_collision",
        modalities=modalities,
        identity_fields=[OBS_NAMES_FIELD],
        tokens=tokens,
        normalization=Normalization.TRIM,
        seed=seed,
    )


def _family_mixed_adversarial(
    scenario_id: str, seed: int, rng: random.Random, modalities: tuple[str, ...], idx: int
) -> Scenario:
    combos = [
        ("s1", "BC01"),
        ("s1", "BC02"),
        ("s2", "BC01"),
        ("s2", "BC02"),
        ("s1", "BC03"),
        ("s2", "BC03"),
    ]
    patterns = [modalities, modalities, modalities] + _mosaic_patterns(rng, modalities, 3)
    tokens: list[TokenSpec] = []
    for i, ((sample, barcode), pattern) in enumerate(zip(combos, patterns, strict=True)):
        tokens.append(
            TokenSpec(
                key_components=(sample, barcode),
                pattern=pattern,
                metadata=default_metadata(
                    sample_id=sample,
                    batch_id=f"b{1 + i % 2}",
                    donor_id=f"d{1 + i % 2}",
                ),
            )
        )
    # Disjoint injections: token 0 duplicate, token 1 donor conflict,
    # token 2 trim-variant rendering in the second modality.
    t0 = tokens[0]
    tokens[0] = TokenSpec(
        key_components=t0.key_components,
        pattern=t0.pattern,
        metadata=t0.metadata,
        duplicates={modalities[0]: (1, None)},
    )
    t1 = tokens[1]
    tokens[1] = TokenSpec(
        key_components=t1.key_components,
        pattern=t1.pattern,
        metadata=t1.metadata,
        metadata_render={("donor_id", modalities[1]): "d9"},
    )
    t2 = tokens[2]
    tokens[2] = TokenSpec(
        key_components=t2.key_components,
        pattern=t2.pattern,
        metadata=t2.metadata,
        identity_render={modalities[1]: (str(t2.key_components[0]), f" {t2.key_components[1]} ")},
    )
    missing_rows = [
        MissingRowSpec(
            modality=modalities[0],
            components=(None, "BC09"),
            metadata=_token_metadata(0),
        ),
        MissingRowSpec(
            modality=modalities[-1],
            components=("s1", "   "),
            metadata=_token_metadata(1),
        ),
    ]
    return build_scenario(
        scenario_id=scenario_id,
        family="mixed_adversarial",
        modalities=modalities,
        identity_fields=["sample_id", OBS_NAMES_FIELD],
        tokens=tokens,
        missing_rows=missing_rows,
        normalization=Normalization.TRIM,
        seed=seed,
    )


_FAMILY_BUILDERS = {
    "fully_paired": _family_fully_paired,
    "mosaic": _family_mosaic,
    "modality_only": _family_modality_only,
    "duplicate": _family_duplicate,
    "missing_empty": _family_missing_empty,
    "barcode_reused": _family_barcode_reused,
    "dtype_drift": _family_dtype_drift,
    "value_conflict": _family_value_conflict,
    "trim_collision": _family_trim_collision,
    "mixed_adversarial": _family_mixed_adversarial,
}


def _allocate(count: int) -> dict[str, int]:
    """Family counts for ``count`` scenarios (exact plan split at 1000)."""
    total = sum(FAMILY_COUNTS.values())
    if count == total:
        return dict(FAMILY_COUNTS)
    raw = {family: FAMILY_COUNTS[family] * count / total for family in _FAMILY_ORDER}
    allocation = {family: int(raw[family]) for family in _FAMILY_ORDER}
    remainder = count - sum(allocation.values())
    by_fraction = sorted(
        _FAMILY_ORDER, key=lambda f: (-(raw[f] - allocation[f]), _FAMILY_ORDER.index(f))
    )
    for family in by_fraction[:remainder]:
        allocation[family] += 1
    return allocation


def generate_scenarios(count: int = 1000, seed: int = MAIN_SEED) -> list[Scenario]:
    """Generate ``count`` deterministic scenarios (plan section 8.1 split)."""
    if count < 0:
        raise ValueError("count must be non-negative")
    allocation = _allocate(count)
    scenarios: list[Scenario] = []
    global_index = 0
    for family in _FAMILY_ORDER:
        for family_index in range(allocation[family]):
            rng = random.Random(seed * 1_000_003 + global_index)
            scenarios.append(
                _build_family(
                    family,
                    family_index,
                    f"MM-S{global_index + 1:04d}",
                    seed,
                    rng,
                )
            )
            global_index += 1
    return scenarios

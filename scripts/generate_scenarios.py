#!/usr/bin/env python3
"""Generate the deterministic synthetic-scenario manifest (P060, T010).

Writes a JSON manifest describing ``--count`` scenarios from
``modalitymap.synthetic.generator.generate_scenarios``: family counts,
per-scenario family/identity configuration/truth counts, the
per-scenario ``scenario_hash`` and an aggregate digest over those
hashes. The same ``--count``/``--seed`` always produces a
byte-identical manifest, in any process.

This script deliberately imports no production pairing code: it only
materializes synthetic scenarios and records their by-construction
truth. Pairing/oracle parity is checked by
``tests/e2e/test_scenarios_1000.py``.

Usage:
    uv run python scripts/generate_scenarios.py \
        --count 1000 --seed 20261129 --out <dir>

Without ``--out`` the manifest JSON is printed to stdout. With
``--out DIR`` it is written to ``DIR/scenario_manifest.json`` and a
one-line summary is printed instead.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from modalitymap.config import MAIN_SEED
from modalitymap.synthetic.generator import (
    FAMILY_COUNTS,
    Scenario,
    generate_scenarios,
    scenario_hash,
)

MANIFEST_SCHEMA = "modalitymap.scenario-manifest/v1"
MANIFEST_FILENAME = "scenario_manifest.json"


def aggregate_digest(scenario_hashes: list[str]) -> str:
    """SHA-256 over the newline-joined per-scenario hashes.

    The trailing newline makes the empty list and a list containing
    one empty string hash differently; scenario order is significant.
    """
    payload = "".join(f"{digest}\n" for digest in scenario_hashes)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _truth_payload(scenario: Scenario) -> dict[str, Any]:
    truth = scenario.truth
    return {
        "raw_observations": truth.raw_observations,
        "modality_raw_counts": dict(truth.modality_raw_counts),
        "modality_valid_counts": dict(truth.modality_valid_counts),
        "union": truth.union,
        "intersection": truth.intersection,
        "complete": truth.complete,
        "partial_paired": truth.partial_paired,
        "modality_only": truth.modality_only,
        "duplicate_ambiguous_keys": truth.duplicate_ambiguous_keys,
        "missing_identity_rows": truth.missing_identity_rows,
        "pairwise_overlap": dict(truth.pairwise_overlap),
        "membership_patterns": dict(truth.membership_patterns),
        "row_accounting": dict(truth.row_accounting),
        "metadata_value_conflicts": dict(truth.metadata_value_conflicts),
        "metadata_missingness_differences": dict(
            truth.metadata_missingness_differences
        ),
        "metadata_type_families": {
            field: {
                modality: list(families)
                for modality, families in per_modality.items()
            }
            for field, per_modality in truth.metadata_type_families.items()
        },
        "metadata_missing_counts": {
            field: dict(per_modality)
            for field, per_modality in truth.metadata_missing_counts.items()
        },
    }


def build_manifest(scenarios: list[Scenario], *, seed: int) -> dict[str, Any]:
    """Build the manifest dict for already-generated ``scenarios``."""
    counts = Counter(scenario.family for scenario in scenarios)
    # Every plan family is listed (zero when a small --count allocates
    # none) so consumers never guess whether a family was omitted.
    family_counts = {family: counts.get(family, 0) for family in FAMILY_COUNTS}
    for family in sorted(counts):
        family_counts.setdefault(family, counts[family])

    entries: list[dict[str, Any]] = []
    hashes: list[str] = []
    for scenario in scenarios:
        digest = scenario_hash(scenario)
        hashes.append(digest)
        entries.append(
            {
                "scenario_id": scenario.scenario_id,
                "family": scenario.family,
                "modalities": list(scenario.modalities),
                "identity": {
                    "source": scenario.identity_config.source.value,
                    "fields_by_modality": {
                        modality: list(fields)
                        for modality, fields in (
                            scenario.identity_config.fields_by_modality.items()
                        )
                    },
                    "normalization": scenario.identity_config.normalization.value,
                    "expectation": scenario.identity_config.expectation.value,
                },
                "shared_fields": sorted(scenario.shared_field_map),
                "truth": _truth_payload(scenario),
                "scenario_hash": digest,
            }
        )

    return {
        "schema": MANIFEST_SCHEMA,
        "project": "P060",
        "count": len(scenarios),
        "seed": seed,
        "family_counts": family_counts,
        "aggregate_digest": aggregate_digest(hashes),
        "scenarios": entries,
    }


def manifest_bytes(manifest: dict[str, Any]) -> bytes:
    """Canonical manifest serialization (stable across runs/processes)."""
    text = json.dumps(manifest, sort_keys=True, indent=2, ensure_ascii=False)
    return f"{text}\n".encode()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Write the deterministic ModalityMap synthetic-scenario "
            "manifest (family counts, per-scenario truth counts, "
            "aggregate hash digest)."
        )
    )
    parser.add_argument(
        "--count",
        type=int,
        default=1000,
        help="number of scenarios to generate (default: 1000)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=MAIN_SEED,
        help=f"main seed (default: {MAIN_SEED})",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help=(
            "output directory; the manifest is written to "
            f"DIR/{MANIFEST_FILENAME} (default: print to stdout)"
        ),
    )
    args = parser.parse_args(argv)
    if args.count < 0:
        parser.error("--count must be non-negative")

    scenarios = generate_scenarios(args.count, args.seed)
    manifest = build_manifest(scenarios, seed=args.seed)
    payload = manifest_bytes(manifest)

    if args.out is None:
        sys.stdout.write(payload.decode("utf-8"))
        return 0

    args.out.mkdir(parents=True, exist_ok=True)
    destination = args.out / MANIFEST_FILENAME
    destination.write_bytes(payload)
    print(
        f"scenarios: {manifest['count']} seed: {manifest['seed']} "
        f"aggregate_digest: {manifest['aggregate_digest']} "
        f"manifest: {destination}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

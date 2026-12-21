"""Deterministic synthetic data generator and presets (P060, T002)."""

from modalitymap.synthetic.generator import (
    FAMILY_COUNTS,
    RawModalityTable,
    Scenario,
    TruthManifest,
    generate_scenarios,
    scenario_hash,
    serialize_scenario,
)
from modalitymap.synthetic.presets import PRESETS, fixed_example_7_2, get_preset

__all__ = [
    "FAMILY_COUNTS",
    "PRESETS",
    "RawModalityTable",
    "Scenario",
    "TruthManifest",
    "fixed_example_7_2",
    "generate_scenarios",
    "get_preset",
    "scenario_hash",
    "serialize_scenario",
]

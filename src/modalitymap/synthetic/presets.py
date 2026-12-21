"""Fixed synthetic presets MM-A..MM-H plus the book section 7.2 example.

Each preset is hand-planted token by token so its expected counts can be
verified by eye against the project book; the unit tests assert those
hand-computed numbers through the independent oracle.
"""

from __future__ import annotations

from collections.abc import Callable

from modalitymap.config import MAIN_SEED
from modalitymap.core.types import OBS_NAMES_FIELD, Expectation, Normalization
from modalitymap.synthetic.generator import (
    ALL_MODALITIES,
    MissingRowSpec,
    Scenario,
    TokenSpec,
    build_scenario,
    default_metadata,
)

__all__ = [
    "PRESETS",
    "fixed_example_7_2",
    "get_preset",
    "preset_mm_a",
    "preset_mm_b",
    "preset_mm_c",
    "preset_mm_d",
    "preset_mm_e",
    "preset_mm_f",
    "preset_mm_g",
    "preset_mm_h",
]

RNA, ATAC, PROTEIN = ALL_MODALITIES
ALL = ALL_MODALITIES


def _token(
    barcode: str,
    pattern: tuple[str, ...],
    *,
    sample: str = "s1",
    batch: str = "b1",
    donor: str = "d1",
) -> TokenSpec:
    return TokenSpec(
        key_components=(barcode,),
        pattern=pattern,
        metadata=default_metadata(sample_id=sample, batch_id=batch, donor_id=donor),
    )


def preset_mm_a() -> Scenario:
    """MM-A: fully paired baseline -- 6 identities in all 3 modalities."""
    tokens = [_token(f"C{i:03d}", ALL) for i in range(1, 7)]
    return build_scenario(
        scenario_id="MM-A",
        family="preset_mm_a",
        modalities=ALL,
        identity_fields=[OBS_NAMES_FIELD],
        tokens=tokens,
        expectation=Expectation.FULLY_PAIRED,
        seed=MAIN_SEED,
    )


def preset_mm_b() -> Scenario:
    """MM-B: mosaic mix -- complete, partial and modality-only patterns."""
    tokens = [
        _token("C001", ALL),
        _token("C002", ALL),
        _token("C003", (RNA, ATAC)),
        _token("C004", (RNA, PROTEIN)),
        _token("C005", (ATAC, PROTEIN)),
        _token("C006", (RNA,)),
        _token("C007", (ATAC,)),
        _token("C008", (PROTEIN,)),
    ]
    return build_scenario(
        scenario_id="MM-B",
        family="preset_mm_b",
        modalities=ALL,
        identity_fields=[OBS_NAMES_FIELD],
        tokens=tokens,
        seed=MAIN_SEED,
    )


def preset_mm_c() -> Scenario:
    """MM-C: barcode reuse across samples; sample_id scope separates them.

    Barcodes BC1/BC2 recur in samples s1/s2. With identity
    ``sample_id + obs_names`` the four (sample, barcode) identities pair
    cleanly; with bare ``obs_names`` every modality sees duplicate
    barcodes and pairing collapses.
    """
    combos: list[tuple[str, str, tuple[str, ...]]] = [
        ("s1", "BC1", ALL),
        ("s1", "BC2", (RNA, ATAC)),
        ("s2", "BC1", (RNA, PROTEIN)),
        ("s2", "BC2", (ATAC,)),
    ]
    tokens = [
        TokenSpec(
            key_components=(sample, barcode),
            pattern=pattern,
            metadata=default_metadata(sample_id=sample),
        )
        for sample, barcode, pattern in combos
    ]
    return build_scenario(
        scenario_id="MM-C",
        family="preset_mm_c",
        modalities=ALL,
        identity_fields=["sample_id", OBS_NAMES_FIELD],
        tokens=tokens,
        seed=MAIN_SEED,
    )


def preset_mm_d() -> Scenario:
    """MM-D: within-modality duplicate identities (fail-closed isolation).

    C002 is duplicated in RNA and C003 in ATAC, so both keys drop out of
    those modalities' valid sets: C002 becomes ATAC+protein and C003
    becomes RNA+protein. Expected: union 4, intersection 1 (C001),
    complete 1, partial 3, duplicate_ambiguous_keys 2, raw 13.
    """
    tokens = [
        _token("C001", ALL),
        TokenSpec(
            key_components=("C002",),
            pattern=ALL,
            metadata=default_metadata(),
            duplicates={RNA: (1, None)},
        ),
        TokenSpec(
            key_components=("C003",),
            pattern=ALL,
            metadata=default_metadata(),
            duplicates={ATAC: (1, None)},
        ),
        _token("C004", (RNA, ATAC)),
    ]
    return build_scenario(
        scenario_id="MM-D",
        family="preset_mm_d",
        modalities=ALL,
        identity_fields=[OBS_NAMES_FIELD],
        tokens=tokens,
        seed=MAIN_SEED,
    )


def preset_mm_e() -> Scenario:
    """MM-E: empty / blank / null identities under TRIM normalization.

    Two valid identities (C001 complete, C002 RNA+ATAC) plus five
    missing-identity rows: RNA "" and "   ", ATAC None, protein "  "
    and "". Expected: union 2, intersection 1, missing rows 5, raw 10.
    """
    tokens = [_token("C001", ALL), _token("C002", (RNA, ATAC))]
    missing_rows = [
        MissingRowSpec(modality=RNA, components=("",), metadata=default_metadata()),
        MissingRowSpec(modality=RNA, components=("   ",), metadata=default_metadata()),
        MissingRowSpec(modality=ATAC, components=(None,), metadata=default_metadata()),
        MissingRowSpec(modality=PROTEIN, components=("  ",), metadata=default_metadata()),
        MissingRowSpec(modality=PROTEIN, components=("",), metadata=default_metadata()),
    ]
    return build_scenario(
        scenario_id="MM-E",
        family="preset_mm_e",
        modalities=ALL,
        identity_fields=[OBS_NAMES_FIELD],
        tokens=tokens,
        missing_rows=missing_rows,
        normalization=Normalization.TRIM,
        seed=MAIN_SEED,
    )


def preset_mm_f() -> Scenario:
    """MM-F: batch/sample dtype drift and donor value conflicts.

    Four complete identities. ``batch_id`` is int in RNA, string in ATAC
    and float in protein (dtype drift; string "1" conflicts with numeric
    1 per book section 5.8, so all 4 identities conflict on batch_id).
    ``donor_id``: C002 disagrees (d1 vs d9 -> 1 conflict) and C004 is
    null in RNA only (1 missingness difference). ``sample_id`` is clean.
    """
    tokens: list[TokenSpec] = []
    batch_numbers = [1, 1, 2, 2]
    donors = ["d1", "d1", "d2", "d3"]
    for i in range(4):
        renders: dict[tuple[str, str], object] = {
            ("batch_id", RNA): batch_numbers[i],
            ("batch_id", ATAC): str(batch_numbers[i]),
            ("batch_id", PROTEIN): float(batch_numbers[i]),
        }
        if i == 1:
            renders[("donor_id", ATAC)] = "d9"
        if i == 3:
            renders[("donor_id", RNA)] = None
        tokens.append(
            TokenSpec(
                key_components=(f"C{i + 1:03d}",),
                pattern=ALL,
                metadata=default_metadata(
                    sample_id="s1", batch_id=batch_numbers[i], donor_id=donors[i]
                ),
                metadata_render=renders,
            )
        )
    return build_scenario(
        scenario_id="MM-F",
        family="preset_mm_f",
        modalities=ALL,
        identity_fields=[OBS_NAMES_FIELD],
        tokens=tokens,
        seed=MAIN_SEED,
    )


def preset_mm_g() -> Scenario:
    """MM-G: modality-specific batch labels must not be cross-matched.

    Each modality uses its own batch label space (rna_batch_A,
    atac_batch_X, prot_batch_1). batch_id is a per-modality stratum
    only: it is not part of the identity key and is not declared a
    shared field, so pairing is unaffected (3 complete + 1 RNA-only).
    """
    tokens: list[TokenSpec] = []
    patterns: list[tuple[str, ...]] = [ALL, ALL, ALL, (RNA,)]
    for i, pattern in enumerate(patterns):
        tokens.append(
            TokenSpec(
                key_components=(f"C{i + 1:03d}",),
                pattern=pattern,
                metadata=default_metadata(sample_id="s1", batch_id="unused", donor_id="d1"),
                metadata_render={
                    ("batch_id", RNA): "rna_batch_A",
                    ("batch_id", ATAC): "atac_batch_X",
                    ("batch_id", PROTEIN): "prot_batch_1",
                },
            )
        )
    scenario = build_scenario(
        scenario_id="MM-G",
        family="preset_mm_g",
        modalities=ALL,
        identity_fields=[OBS_NAMES_FIELD],
        tokens=tokens,
        shared_fields=("sample_id", "donor_id"),
        seed=MAIN_SEED,
    )
    return scenario


def preset_mm_h() -> Scenario:
    """MM-H: trim-induced collision (visible only under TRIM).

    RNA carries both "A1" and " A1"; ATAC and protein carry "A1"; C009
    is a clean complete identity. Under TRIM the two RNA rows collide
    (duplicate-ambiguous, A1 drops out of RNA): union 2, intersection 1
    (C009), complete 1, partial 1, duplicate keys 1, raw 7. Under EXACT
    there is no collision: union 3, intersection 2, complete 2,
    modality-only 1 (" A1"), duplicate keys 0.
    """
    tokens = [
        TokenSpec(
            key_components=("A1",),
            pattern=ALL,
            metadata=default_metadata(),
            duplicates={RNA: (1, (" A1",))},
        ),
        _token("C009", ALL),
    ]
    return build_scenario(
        scenario_id="MM-H",
        family="preset_mm_h",
        modalities=ALL,
        identity_fields=[OBS_NAMES_FIELD],
        tokens=tokens,
        normalization=Normalization.TRIM,
        seed=MAIN_SEED,
    )


def fixed_example_7_2() -> Scenario:
    """Book section 7.2 fixed example (identity = sample_id + obs_names).

    RNA s1:A,s1:B,s1:C,s2:A; ATAC s1:A,s1:B,s2:B; Protein s1:A,s1:C,s2:A.
    Expected: union 5, intersection 1, complete 1, partial 3,
    modality-only 1, raw 10, row accounting 10 = 10.
    """
    combos: list[tuple[str, str, tuple[str, ...]]] = [
        ("s1", "A", ALL),
        ("s1", "B", (RNA, ATAC)),
        ("s1", "C", (RNA, PROTEIN)),
        ("s2", "A", (RNA, PROTEIN)),
        ("s2", "B", (ATAC,)),
    ]
    tokens = [
        TokenSpec(
            key_components=(sample, barcode),
            pattern=pattern,
            metadata=default_metadata(sample_id=sample),
        )
        for sample, barcode, pattern in combos
    ]
    return build_scenario(
        scenario_id="MM-FIXED-7.2",
        family="fixed_example_7_2",
        modalities=ALL,
        identity_fields=["sample_id", OBS_NAMES_FIELD],
        tokens=tokens,
        seed=MAIN_SEED,
    )


PRESETS: dict[str, Callable[[], Scenario]] = {
    "MM-A": preset_mm_a,
    "MM-B": preset_mm_b,
    "MM-C": preset_mm_c,
    "MM-D": preset_mm_d,
    "MM-E": preset_mm_e,
    "MM-F": preset_mm_f,
    "MM-G": preset_mm_g,
    "MM-H": preset_mm_h,
    "MM-FIXED-7.2": fixed_example_7_2,
}


def get_preset(name: str) -> Scenario:
    try:
        return PRESETS[name]()
    except KeyError:
        raise ValueError(f"unknown preset {name!r}; expected one of {sorted(PRESETS)}") from None

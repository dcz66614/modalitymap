# ADR-001 — Report orphan flags, identity diagnostics and coverage fields

Status: accepted (T007, coordinator-authorized). Date: 2026-12-21.

## Context

The T002 `modalitymap.report/v1` schema
(`schemas/modalitymap.report.v1.schema.json`) froze the aggregate
report shape before the pairing/metadata engines existed. Building the
report in T007 exposed gaps between that schema and the frozen
project book (SPEC 1.0.0):

- Book §4.2 view D (anomaly list) and §4.3 (status wording) require
  orphan risk under a fully-paired expectation and duplicate/missing
  anomalies to be explicit. The T002 schema had no orphan field and no
  identity-diagnostic section; duplicate/missing appeared only as two
  counts, with no duplicate row total and no type-family mismatch
  record (book §3.4/§5.1 make mismatches reportable diagnostics, and
  T004 records them on `IdentityIndex.type_family_mismatches`).
- Book §4.2 view A shows directional coverage beside the pairwise
  matrix and §5.3 defines per-modality complete coverage; T005
  exposes both (`PairingResult.pairwise_coverage`,
  `pairing.complete_coverage`) but the schema had nowhere to put
  them, so an exported report could not reproduce view A.
- Book §5.8 makes metadata type-family drift a first-class audit
  result; T006 exposes it via `metadata.has_family_drift`, but the
  schema's `metadata_audit` items had no drift flag.

The schema is pre-release: no consumer outside this repository reads
it, and no report has been published. The SPEC 1.0.0 product
contract is unchanged — this amendment completes the report contract
so the exported artifact can carry what the book already requires.

## Decision

Amend `schemas/modalitymap.report.v1.schema.json` minimally, keeping
`additionalProperties: false` and every existing field:

1. `counts.orphan_expected` (required, non-negative integer):
   identities flagged orphan-expected under the run expectation
   (partial + modality-only under `fully_paired`; 0 under `mosaic`).
2. `membership_patterns[]` items gain `orphan_expected` (required
   boolean) with the same expectation-relative meaning.
3. New required top-level `identity_diagnostics`:
   `{type_family_mismatches: [{field, families_by_modality}],
   duplicate_ambiguous: {keys, rows}, missing_identity: {rows}}`.
   Aggregates only — counts and type families, never raw identity
   values, so the default report stays redacted (book §10).
4. New required top-level `pairwise_coverage` (directional
   `"a->b"` fractions, null on a zero denominator) and
   `complete_coverage` (per-modality fraction, null likewise), so
   view A is reproducible from `report.json` alone.
5. `metadata_audit[]` items gain `family_drift` (required boolean).

The report builder (`report/build.py`) always emits the new fields
and validates against the embedded schema copy
(`report/schema.py`, drift-tested against the schema file) before
returning. The §6.3-derived fixture in `tests/unit/test_contracts.py`
was completed with the new fields derived from the §7.2 example
(mosaic, so orphan counts are 0).

## Consequences

- Reports built before this amendment would not validate; none were
  published, and the schema name stays `modalitymap.report/v1`
  because the amendment is pre-release completion, not a breaking
  change to a released contract. Any future field change after
  release requires a new schema version instead.
- Orphan interpretation is now explicit in the artifact and remains
  expectation-relative: identical input yields `orphan_expected > 0`
  under `fully_paired` and 0 under `mosaic`, with all other counts
  unchanged (book §4.1 step 4).
- Privacy is unchanged: diagnostics are aggregates; conflict example
  values and row-level observations still require explicit opt-in.
  Batch/strata labels remain aggregate group labels in the report, as
  the T002 schema already required, and the builder adds a limitation
  note saying so whenever batch coverage is present.
- The CLI (T008) and UI (T009) can render views A–E from the report
  dict alone, without recomputing coverage or drift.

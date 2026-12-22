# ADR-002 — Report schema amendments and semantic validation

Status: accepted (FIX-P060-06, coordinator-authorized). Date: 2026-12-22.

## Context

The T011 independent review found that `validate-report` accepted
hand-edited reports that were internally inconsistent or contradicted
their own privacy flags (P2-01): inflated union counts, unaccounted
rows, raw conflict-example values under
`raw_metadata_values_included=false`, sections naming unknown
modalities, the mandatory limitation notice deleted, and
`overlap_graph` / `diagnostics` / `identity.fields_by_modality`
removed entirely — all passed, because JSON Schema cannot express
cross-field arithmetic and those three sections were not `required`.
A duplicated top-level JSON key was also silently accepted
(last-key-wins in the CLI loader).

Two smaller findings are schema-shape gaps rather than validation
gaps:

- P3-01: metadata `missing_fractions` reported `0.0` for a modality
  with no rows, where every coverage fraction in the report uses
  `null` on a zero denominator. `0.0` reads as "nothing missing";
  the truth is "undefined".
- P3-02: the report carried only the total raw observation count.
  Book §4.2 view A wants raw counts per modality; the CLI summary
  and UI show them (from the identity index), but the exported
  bundle did not, so `report.json` alone could not reproduce the
  overview or check per-modality arithmetic.
- P2-10 (flag part): batch/strata group labels are the declared
  strata values, shown raw in the default report, while both privacy
  flags read `false`. Showing user-declared stratum labels is
  required by book §5.7/§4.2 view C, but no flag said they were
  there, so the privacy block understated the report's contents.

The schema is still pre-release: no consumer outside this repository
reads it and no report has been published (same basis as ADR-001).

## Decision

Amend `schemas/modalitymap.report.v1.schema.json` (and its embedded
copy in `report/schema.py`, drift-tested) minimally, keeping
`additionalProperties: false` and every existing field:

1. `overlap_graph` and `diagnostics` become required top-level keys,
   and `identity.fields_by_modality` becomes required. The builder
   has always emitted all three; the schema now says so.
2. `privacy` gains required boolean `strata_labels_included`: true
   exactly when the report's `batch_coverage` section carries strata
   group labels (the declared strata values, in typed string form).
   The builder sets it from the emitted section, so the flag tells
   the truth in the default report instead of leaving labels
   unacknowledged under two `false` flags.
3. `metadata_audit[].missing_fractions` values become
   `number | null`: `null` when the modality has no raw rows (the
   fraction's denominator), matching the null-on-zero-denominator
   convention of every coverage fraction. The builder converts the
   audit's placeholder `0.0` to `null` in exactly that case; a
   modality with rows but no valid identities keeps its real
   fraction, which is well-defined.
4. `counts` gains required `raw_by_modality` and
   `valid_by_modality` objects (non-negative integers keyed by
   modality), so per-modality raw/valid counts are in the artifact
   and the overview is reproducible from `report.json` alone.

The schema name stays `modalitymap.report/v1` and the report
version stays `1.0.0`: this is pre-release completion of the report
contract, not a breaking change to a released one, and there are no
external consumers to migrate. Any field change after release
requires a new schema version instead (ADR-001 rule).

`validate_report` additionally runs a semantic layer after JSON
Schema passes, collecting stable `MM_REPORT_*` errors for:
counts arithmetic (union/intersection/pattern sums, per-modality
valid ≤ raw, pairwise overlap ≤ min(valid), retention and coverage
fractions consistent with the counts), row accounting
(classified + unaccounted = input = raw observations, unaccounted
= 0), modality-set consistency (every modality named in the
pairwise, batch-coverage, metadata-audit and `fields_by_modality`
sections exists in `modalities`, and per-modality sections cover
exactly that set; `diagnostics` entries are free-text strings and
are required to be present, but their text is not parsed for
modality names), privacy consistency (flags false ⇒ no conflict examples;
`strata_labels_included` true iff batch labels are present), and
presence of the mandatory preflight-only / not-a-model-registration
limitation notice. The CLI `validate-report` loader rejects
duplicate JSON object keys (`MM_REPORT_DUPLICATE_KEY`) instead of
last-key-wins.

## Consequences

- Reports built before this amendment do not validate (missing
  required keys); none were published. Hand-edited reports that
  contradict themselves now fail with a named `MM_REPORT_*` code
  instead of passing as evidence.
- `missing_fractions` consumers must tolerate `null`. The UI table
  renders it as text and the CSV/HTML exporters render it empty;
  neither crashes. A prettier UI rendering is left to the UI card.
- The privacy block now discloses strata labels explicitly. The
  labels themselves are unchanged (book §5.7 requires per-strata
  coverage); only the flag semantics are fixed. The CLI warning
  heuristic for sensitive-looking strata field names is a separate
  P2-10 remainder, not part of this amendment.
- Semantic validation is deliberately limited to invariants the
  builder guarantees for every report it emits (all MM-A…MM-H
  examples and the 1,000-scenario/property reports validate
  unchanged), so `build_report` still fails closed on its own
  output rather than emitting a report its validator rejects.
- Scope limit (wording aligned at T012 freeze, T011R finding N3):
  `validate-report` is an internal-consistency check, not an
  authenticity check — reports carry no signature. It does not
  parse `diagnostics` free text, does not recompute every derived
  counter from first principles (for example a hand-edited
  `value_conflict_count` or `family_drift` flag that stays
  arithmetically plausible can pass), and does not forbid extra
  limitation strings alongside the mandatory notice. A passing
  report is self-consistent; it is not thereby proven to be the
  output of a real run.

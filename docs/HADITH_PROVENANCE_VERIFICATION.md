# Hadith Source and Variant Provenance Verification

This document defines the production provenance contract, failure modes,
configuration, observability, and rollback plan for the bundled Hadith grading
datasets (`data/hadith/*.json`) and cross-collection variant map
(`data/hadith/variants.json`), satisfying `[PROD-AUDIT AI-039]`.

## Production contract

All bundled Hadith metadata is verified offline against a versioned baseline at
`data/eval/hadith_provenance_baseline.json` using `python hadith_provenance.py`.
No network access or API secrets are required.

The verifier enforces five invariants:

1. **Baseline governance**: `data/eval/hadith_provenance_baseline.json` must
   declare a non-empty `baseline_version`, named `owner`, `rollback_plan`,
   measurable `thresholds`, and an append-only `history` entry containing the
   active `baseline_version`.
2. **Collection inventory and source provenance**:
   - Every committed `data/hadith/<collection>.json` file (excluding
     `variants.json`) must be explicitly tracked in the baseline (no untracked
     or missing collections).
   - Every collection file must match its LF-normalized SHA-256 digest and
     pinned record count (`hadith_count >= min_hadith_count`).
   - Every collection's `source.repo` must be in `source_policy.allowed_repos`
     (`fawazahmed0/hadith-api`), `source.ref` must match `pinned_ref` (`"1"`),
     and `source.fetched` must be a valid ISO date (`YYYY-MM-DD`).
3. **Schema and copyright/no-text policy**:
   - Records may carry grading metadata only (`n`, `book`, `bn`, `an`, `grade`,
     `chain`, `graders`). Any disallowed text/translation field (`text`,
     `arabic`, `translation`, `matn`, `body`) fails the check.
   - All `grade` values must be valid `hadith.Strength` members, all `chain`
     values must be valid `hadith.ChainType` members, and hadith numbers `n`
     must be unique within each collection.
   - Consensus collections (`bukhari`, `muslim`, `nawawi`, `qudsi`) must carry
     consensus `SAHIH` grades, and `dehlawi` must carry `UNKNOWN` grades rather
     than invented grades.
4. **Variant provenance and cross-reference integrity**:
   - `data/hadith/variants.json` must match its LF-normalized SHA-256 digest
     and declare a non-empty `provenance` note naming an allowed upstream repo.
   - Variant IDs and per-variant `(collection, number)` references must be
     unique.
   - 100% of variant references must resolve to real records in the bundled
     collection JSON files with matching `book` and `book_number` (`bn`) and
     succeed through `hadith.BundledGradingSource.get(...)`.
5. **Secret and PII hygiene**:
   - Neither the baseline nor `variants.json` may contain email addresses,
     API keys, or private keys. Violations report only the pattern category,
     never the matched text.

## Configuration and thresholds

Thresholds are configured in `data/eval/hadith_provenance_baseline.json` under
`thresholds`:

| Threshold | Production value | Meaning |
| --- | --- | --- |
| `min_collections` | `10` | Minimum bundled Hadith collections |
| `min_total_hadiths` | `36512` | Minimum total graded Hadith records |
| `min_variants` | `7` | Minimum curated cross-collection variants |
| `min_variant_references` | `21` | Minimum cross-collection variant references |
| `source_provenance_coverage_min` | `1.0` | 100% of collections pass provenance checks |
| `variant_resolution_rate_min` | `1.0` | 100% of variant references resolve cleanly |
| `max_unknown_variant_references` | `0` | Zero unresolved variant references allowed |

## Failure modes

`python hadith_provenance.py` exits with status `1` and writes one actionable
`FAIL [CODE] (target): <reason> -> <remediation>` line per violation to
`stderr`, including:

- `MISSING_FILE` / `UNTRACKED_COLLECTION` / `INVALID_JSON`
- `SHA256_MISMATCH` / `COUNT_DRIFT` / `COUNT_BELOW_THRESHOLD`
- `MISSING_SOURCE_PROVENANCE` / `UNALLOWED_SOURCE_REPO` / `UNPINNED_SOURCE_REF` / `INVALID_FETCH_DATE`
- `BUNDLED_TEXT_POLICY` / `DUPLICATE_HADITH_NUMBER` / `INVALID_GRADE_SCHEMA` / `CONSENSUS_POLICY_VIOLATION`
- `MISSING_VARIANT_PROVENANCE` / `VARIANT_PROVENANCE_SOURCE` / `DUPLICATE_VARIANT_ID` / `DUPLICATE_VARIANT_REFERENCE`
- `UNRESOLVED_VARIANT_COLLECTION` / `UNRESOLVED_VARIANT_NUMBER` / `VARIANT_BOOK_MISMATCH` / `VARIANT_BOOK_NUMBER_MISMATCH` / `RUNTIME_LOOKUP_FAILED`
- `SENSITIVE_CONTENT` / `BASELINE_GOVERNANCE` / `THRESHOLD_*`

## Observability

- **Stdout**: single-line JSON summary containing `ok`, `baseline_version`,
  `owner`, `collections_checked`, `collections_verified`,
  `source_provenance_coverage`, `total_hadiths`, `variants_checked`,
  `variant_references`, `variant_resolution_rate`, and `failed`.
- **CI integration**: `.github/workflows/ci.yml` executes both
  `python hadith_provenance.py` and `pytest -q tests/test_hadith_provenance.py`
  on every pull request and push to `main`/`dev`.

## Data handling

- Runs 100% offline against committed JSON files; no user prompts, personal
  data, or provider secrets are read or emitted.
- Preserves the repository's metadata-only policy (no copyrighted third-party
  hadith translations bundled).

## Ownership, updates, and rollback

- **Owner**: `deenbridge-ai-quality`
- **Updating data**: When refreshing `data/hadith/*.json` via
  `python scripts/build_hadith_data.py` or updating `data/hadith/variants.json`,
  bump `baseline_version` in `data/eval/hadith_provenance_baseline.json`, update
  the affected hashes/counts, append a new entry to `history`, and verify
  `python hadith_provenance.py` passes before merging.
- **Rollback plan**: Revert the commit(s) that modified `data/hadith/*` and
  `data/eval/hadith_provenance_baseline.json` together, confirm the restored
  digests match the prior entry in `history`, and re-run
  `python hadith_provenance.py`. Because this verifier is CI/evaluation tooling
  only and adds no runtime API state, reverting the PR cleanly restores the
  prior CI state with zero runtime risk.

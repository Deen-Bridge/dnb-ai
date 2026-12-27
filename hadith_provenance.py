"""Offline provenance verification for bundled Hadith collections and variants.

Verifies that every bundled collection under ``data/hadith/*.json`` and the
curated cross-collection map in ``data/hadith/variants.json`` satisfy the
production provenance contract pinned in
``data/eval/hadith_provenance_baseline.json``:

1. Baseline governance: versioned manifest with named owner, rollback plan,
   measurable thresholds, and append-only version history.
2. Source provenance: every collection declares an allowed upstream repo,
   pinned ref, ISO fetch date, canonical name, expected record count, and
   matches its LF-normalized SHA-256 digest (detecting silent drift).
3. Schema & copyright invariants: records contain grading metadata only (never
   disallowed text/translation fields), valid ``Strength`` / ``ChainType``
   values, no duplicate hadith numbers, and policy-compliant consensus /
   unverified collection grades.
4. Variant provenance: ``variants.json`` carries provenance metadata, matches
   its pinned digest, defines unique variant IDs and references, and 100% of
   variant references resolve to real bundled records with matching book and
   book-local numbers through ``hadith.BundledGradingSource``.
5. Secret / PII hygiene: neither the baseline nor ``variants.json`` embeds
   personal email addresses or credential-like tokens (only category names are
   reported, never matched text).

Runs completely offline with no secrets:

    python hadith_provenance.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

import hadith

ROOT = Path(__file__).resolve().parent
DEFAULT_DATA_DIR = ROOT / "data" / "hadith"
DEFAULT_BASELINE_PATH = ROOT / "data" / "eval" / "hadith_provenance_baseline.json"

VALID_STRENGTHS = {s.value for s in hadith.Strength}
VALID_CHAINS = {c.value for c in hadith.ChainType}
DISALLOWED_TEXT_FIELDS = frozenset({"text", "arabic", "translation", "matn", "body"})

_SENSITIVE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("email_address", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
    ("api_key", re.compile(r"\b(?:AIza[0-9A-Za-z\-_]{35}|sk-[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{36})\b")),
    ("private_key", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")),
)


@dataclass(frozen=True)
class ProvenanceFailure:
    code: str
    target: str
    message: str
    remediation: str

    def format_line(self) -> str:
        return f"FAIL [{self.code}] ({self.target}): {self.message} -> {self.remediation}"


@dataclass(frozen=True)
class CollectionAudit:
    collection: str
    hadith_count: int
    sha256: str
    source_repo: str | None
    source_ref: str | None
    fetched: str | None
    verified: bool


@dataclass(frozen=True)
class VariantAudit:
    variant_count: int
    reference_count: int
    resolved_references: int
    unknown_references: int
    sha256: str
    verified: bool


@dataclass
class ProvenanceReport:
    baseline_version: str
    owner: str
    collections: list[CollectionAudit] = field(default_factory=list)
    variants: VariantAudit | None = None
    failures: list[ProvenanceFailure] = field(default_factory=list)

    @property
    def total_hadiths(self) -> int:
        return sum(c.hadith_count for c in self.collections)

    @property
    def source_provenance_coverage(self) -> float:
        if not self.collections:
            return 0.0
        verified_count = sum(1 for c in self.collections if c.verified)
        return verified_count / len(self.collections)

    @property
    def variant_resolution_rate(self) -> float:
        if self.variants is None or self.variants.reference_count == 0:
            return 0.0
        return self.variants.resolved_references / self.variants.reference_count

    @property
    def ok(self) -> bool:
        return len(self.failures) == 0

    def summary_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "baseline_version": self.baseline_version,
            "owner": self.owner,
            "collections_checked": len(self.collections),
            "collections_verified": sum(1 for c in self.collections if c.verified),
            "source_provenance_coverage": round(self.source_provenance_coverage, 4),
            "total_hadiths": self.total_hadiths,
            "variants_checked": self.variants.variant_count if self.variants else 0,
            "variant_references": self.variants.reference_count if self.variants else 0,
            "variant_resolution_rate": round(self.variant_resolution_rate, 4),
            "failed": len(self.failures),
        }


def sha256_lf(path: Path) -> str:
    """Compute SHA-256 over file bytes with CRLF folded to LF for cross-platform determinism."""
    raw = path.read_bytes().replace(b"\r\n", b"\n")
    return hashlib.sha256(raw).hexdigest()


def compute_collections_digest(collection_hashes: dict[str, str]) -> str:
    """Deterministic aggregate digest across sorted collection hashes."""
    joined = "\n".join(f"{k}:{collection_hashes[k]}" for k in sorted(collection_hashes))
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()


def _scan_sensitive_text(text: str, target: str) -> list[ProvenanceFailure]:
    findings: list[ProvenanceFailure] = []
    for kind, pattern in _SENSITIVE_PATTERNS:
        if pattern.search(text):
            findings.append(
                ProvenanceFailure(
                    code="SENSITIVE_CONTENT",
                    target=target,
                    message=f"detected disallowed sensitive pattern category '{kind}'",
                    remediation="Remove secrets or personal data from provenance metadata and re-run.",
                )
            )
    return findings


def _is_valid_iso_date(value: Any) -> bool:
    if not isinstance(value, str):
        return False
    try:
        date.fromisoformat(value)
    except ValueError:
        return False
    return True


def _load_json_file(path: Path, failures: list[ProvenanceFailure], target: str) -> Any | None:
    if not path.exists():
        failures.append(
            ProvenanceFailure(
                code="MISSING_FILE",
                target=target,
                message=f"required file does not exist: {path.name}",
                remediation="Restore the missing file from git or regenerate via scripts/build_hadith_data.py.",
            )
        )
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        failures.append(
            ProvenanceFailure(
                code="INVALID_JSON",
                target=target,
                message=f"failed to parse JSON: {exc}",
                remediation="Fix malformed JSON or restore the pinned file from git.",
            )
        )
        return None


def _validate_baseline_governance(baseline: dict[str, Any], failures: list[ProvenanceFailure]) -> None:
    for required_str in ("baseline_version", "owner", "rollback_plan"):
        val = baseline.get(required_str)
        if not isinstance(val, str) or not val.strip():
            failures.append(
                ProvenanceFailure(
                    code="BASELINE_GOVERNANCE",
                    target="baseline",
                    message=f"missing or empty required governance field '{required_str}'",
                    remediation=f"Populate '{required_str}' in data/eval/hadith_provenance_baseline.json.",
                )
            )

    history = baseline.get("history")
    if not isinstance(history, list) or not history:
        failures.append(
            ProvenanceFailure(
                code="BASELINE_GOVERNANCE",
                target="baseline",
                message="baseline 'history' must be a non-empty append-only list",
                remediation="Record the active baseline_version and digests in 'history'.",
            )
        )
    else:
        versions = [entry.get("baseline_version") for entry in history if isinstance(entry, dict)]
        if baseline.get("baseline_version") not in versions:
            failures.append(
                ProvenanceFailure(
                    code="BASELINE_GOVERNANCE",
                    target="baseline",
                    message="active baseline_version is not recorded in 'history'",
                    remediation="Append the current baseline_version and digests to 'history'.",
                )
            )


def _audit_collection(
    collection_key: str,
    spec: dict[str, Any],
    data_dir: Path,
    source_policy: dict[str, Any],
    failures: list[ProvenanceFailure],
) -> tuple[CollectionAudit, dict[int | float, dict[str, Any]]]:
    path = data_dir / f"{collection_key}.json"
    target = f"collection:{collection_key}"
    before_count = len(failures)

    payload = _load_json_file(path, failures, target)
    if not isinstance(payload, dict):
        if payload is not None:
            failures.append(
                ProvenanceFailure(
                    code="SCHEMA_ERROR",
                    target=target,
                    message="collection payload must be a JSON object",
                    remediation="Regenerate collection file via scripts/build_hadith_data.py.",
                )
            )
        return CollectionAudit(collection_key, 0, "", None, None, None, False), {}

    actual_sha = sha256_lf(path)
    expected_sha = spec.get("sha256")
    if expected_sha and actual_sha != expected_sha:
        failures.append(
            ProvenanceFailure(
                code="SHA256_MISMATCH",
                target=target,
                message=f"SHA-256 drift detected (expected {expected_sha[:12]}..., got {actual_sha[:12]}...)",
                remediation="Bump baseline_version and update data/eval/hadith_provenance_baseline.json if intentional, or revert the data change.",
            )
        )

    if payload.get("collection") != collection_key:
        failures.append(
            ProvenanceFailure(
                code="COLLECTION_MISMATCH",
                target=target,
                message=f"payload collection '{payload.get('collection')}' does not match expected '{collection_key}'",
                remediation="Ensure payload 'collection' matches the filename stem.",
            )
        )

    expected_name = spec.get("name")
    if expected_name and payload.get("name") != expected_name:
        failures.append(
            ProvenanceFailure(
                code="NAME_MISMATCH",
                target=target,
                message=f"display name '{payload.get('name')}' does not match baseline '{expected_name}'",
                remediation="Align canonical name with scripts/build_hadith_data.py and baseline.",
            )
        )

    source = payload.get("source")
    source_repo: str | None = None
    source_ref: str | None = None
    fetched: str | None = None
    allowed_repos = set(source_policy.get("allowed_repos", []))
    pinned_ref = source_policy.get("pinned_ref")

    if not isinstance(source, dict):
        failures.append(
            ProvenanceFailure(
                code="MISSING_SOURCE_PROVENANCE",
                target=target,
                message="missing 'source' provenance object",
                remediation="Include source.repo, source.ref, and source.fetched via scripts/build_hadith_data.py.",
            )
        )
    else:
        source_repo = source.get("repo") if isinstance(source.get("repo"), str) else None
        source_ref = source.get("ref") if isinstance(source.get("ref"), str) else None
        fetched = source.get("fetched") if isinstance(source.get("fetched"), str) else None

        if not source_repo or (allowed_repos and source_repo not in allowed_repos):
            failures.append(
                ProvenanceFailure(
                    code="UNALLOWED_SOURCE_REPO",
                    target=target,
                    message=f"source.repo '{source_repo}' is not in allowed_repos {sorted(allowed_repos)}",
                    remediation="Use the approved upstream source repo or update baseline source_policy with review.",
                )
            )
        if pinned_ref is not None and source_ref != pinned_ref:
            failures.append(
                ProvenanceFailure(
                    code="UNPINNED_SOURCE_REF",
                    target=target,
                    message=f"source.ref '{source_ref}' does not match pinned_ref '{pinned_ref}'",
                    remediation="Pin SOURCE_TAG in scripts/build_hadith_data.py and update baseline intentionally.",
                )
            )
        if not _is_valid_iso_date(fetched):
            failures.append(
                ProvenanceFailure(
                    code="INVALID_FETCH_DATE",
                    target=target,
                    message=f"source.fetched '{fetched}' is not a valid ISO YYYY-MM-DD date",
                    remediation="Record an ISO date in source.fetched when regenerating the dataset.",
                )
            )

    hadiths = payload.get("hadiths")
    if not isinstance(hadiths, list):
        failures.append(
            ProvenanceFailure(
                code="SCHEMA_ERROR",
                target=target,
                message="'hadiths' must be a JSON array",
                remediation="Regenerate collection file via scripts/build_hadith_data.py.",
            )
        )
        return CollectionAudit(collection_key, 0, actual_sha, source_repo, source_ref, fetched, False), {}

    count = len(hadiths)
    min_count = int(spec.get("min_hadith_count", 1))
    pinned_count = spec.get("hadith_count")
    if count < min_count:
        failures.append(
            ProvenanceFailure(
                code="COUNT_BELOW_THRESHOLD",
                target=target,
                message=f"hadith count {count} is below minimum threshold {min_count}",
                remediation="Investigate truncated dataset and restore complete collection records.",
            )
        )
    elif pinned_count is not None and count != int(pinned_count):
        failures.append(
            ProvenanceFailure(
                code="COUNT_DRIFT",
                target=target,
                message=f"hadith count {count} differs from pinned baseline count {pinned_count}",
                remediation="Bump baseline_version and update pinned hadith_count if intentional.",
            )
        )

    disallowed_fields = set(source_policy.get("no_bundled_text_fields", DISALLOWED_TEXT_FIELDS))
    consensus_collections = set(source_policy.get("consensus_collections", []))
    unknown_collections = set(source_policy.get("unknown_grade_collections", []))

    by_number: dict[int | float, dict[str, Any]] = {}
    duplicate_numbers = 0
    disallowed_field_hits = 0
    invalid_grade_hits = 0
    invalid_chain_hits = 0
    policy_grade_violations = 0

    for item in hadiths:
        if not isinstance(item, dict):
            invalid_grade_hits += 1
            continue
        if disallowed_fields.intersection(item.keys()):
            disallowed_field_hits += 1
        num = item.get("n")
        if isinstance(num, bool) or not isinstance(num, int | float):
            invalid_grade_hits += 1
        elif num in by_number:
            duplicate_numbers += 1
        else:
            by_number[num] = item

        grade = item.get("grade")
        chain = item.get("chain")
        if grade not in VALID_STRENGTHS:
            invalid_grade_hits += 1
        if chain not in VALID_CHAINS:
            invalid_chain_hits += 1

        if collection_key in consensus_collections:
            graders = item.get("graders") or []
            has_consensus_grader = any(
                isinstance(g, dict) and "consensus" in str(g.get("g", "")).lower() for g in graders
            )
            if grade != hadith.Strength.SAHIH.value or not has_consensus_grader:
                policy_grade_violations += 1
        elif collection_key in unknown_collections and grade != hadith.Strength.UNKNOWN.value:
            policy_grade_violations += 1

    if disallowed_field_hits:
        failures.append(
            ProvenanceFailure(
                code="BUNDLED_TEXT_POLICY",
                target=target,
                message=f"{disallowed_field_hits} record(s) contain disallowed text/translation fields",
                remediation="Strip translated hadith text fields; bundle grading metadata only per data/hadith/PROVENANCE.md.",
            )
        )
    if duplicate_numbers:
        failures.append(
            ProvenanceFailure(
                code="DUPLICATE_HADITH_NUMBER",
                target=target,
                message=f"found {duplicate_numbers} duplicate hadith number(s)",
                remediation="Ensure each hadith 'n' is unique within its collection file.",
            )
        )
    if invalid_grade_hits or invalid_chain_hits:
        failures.append(
            ProvenanceFailure(
                code="INVALID_GRADE_SCHEMA",
                target=target,
                message=f"invalid schema values detected (grade_errors={invalid_grade_hits}, chain_errors={invalid_chain_hits})",
                remediation="Normalize all grades through hadith.py via scripts/build_hadith_data.py.",
            )
        )
    if policy_grade_violations:
        failures.append(
            ProvenanceFailure(
                code="CONSENSUS_POLICY_VIOLATION",
                target=target,
                message=f"{policy_grade_violations} record(s) violate collection grading policy",
                remediation="Ensure consensus collections carry consensus SAHIH grades and unverified collections carry UNKNOWN.",
            )
        )

    verified = len(failures) == before_count
    return (
        CollectionAudit(
            collection=collection_key,
            hadith_count=count,
            sha256=actual_sha,
            source_repo=source_repo,
            source_ref=source_ref,
            fetched=fetched,
            verified=verified,
        ),
        by_number,
    )


def _audit_variants(
    data_dir: Path,
    baseline: dict[str, Any],
    collection_records: dict[str, dict[int | float, dict[str, Any]]],
    failures: list[ProvenanceFailure],
) -> VariantAudit:
    variants_path = data_dir / "variants.json"
    target = "variants"
    before_count = len(failures)

    payload = _load_json_file(variants_path, failures, target)
    if not isinstance(payload, dict):
        if payload is not None:
            failures.append(
                ProvenanceFailure(
                    code="SCHEMA_ERROR",
                    target=target,
                    message="variants.json must be a JSON object",
                    remediation="Restore valid JSON structure in data/hadith/variants.json.",
                )
            )
        return VariantAudit(0, 0, 0, 0, "", False)

    raw_text = variants_path.read_text(encoding="utf-8")
    failures.extend(_scan_sensitive_text(raw_text, target))

    actual_sha = sha256_lf(variants_path)
    variants_spec = baseline.get("variants", {})
    expected_sha = variants_spec.get("sha256")
    if expected_sha and actual_sha != expected_sha:
        failures.append(
            ProvenanceFailure(
                code="SHA256_MISMATCH",
                target=target,
                message=f"variants.json SHA-256 drift detected (expected {expected_sha[:12]}..., got {actual_sha[:12]}...)",
                remediation="Bump baseline_version and update variants.sha256 in data/eval/hadith_provenance_baseline.json if intentional.",
            )
        )

    provenance_text = payload.get("provenance")
    allowed_repos = baseline.get("source_policy", {}).get("allowed_repos", [])
    if not isinstance(provenance_text, str) or not provenance_text.strip():
        failures.append(
            ProvenanceFailure(
                code="MISSING_VARIANT_PROVENANCE",
                target=target,
                message="variants.json is missing a non-empty 'provenance' statement",
                remediation="Document the pinned upstream verification source in variants.json 'provenance'.",
            )
        )
    elif allowed_repos and not any(repo in provenance_text for repo in allowed_repos):
        failures.append(
            ProvenanceFailure(
                code="VARIANT_PROVENANCE_SOURCE",
                target=target,
                message=f"variants.json provenance does not reference an allowed source repo ({allowed_repos})",
                remediation="Reference the pinned upstream repository in variants.json 'provenance'.",
            )
        )

    variants = payload.get("variants")
    if not isinstance(variants, list):
        failures.append(
            ProvenanceFailure(
                code="SCHEMA_ERROR",
                target=target,
                message="variants.json 'variants' must be a list",
                remediation="Restore the variants array in data/hadith/variants.json.",
            )
        )
        return VariantAudit(0, 0, 0, 0, actual_sha, False)

    grading_source = hadith.BundledGradingSource(data_dir=data_dir)
    seen_variant_ids: set[str] = set()
    total_refs = 0
    resolved_refs = 0
    unknown_refs = 0

    for entry in variants:
        if not isinstance(entry, dict):
            failures.append(
                ProvenanceFailure(
                    code="SCHEMA_ERROR",
                    target=target,
                    message="variant entry must be a JSON object",
                    remediation="Ensure every entry in variants[] is an object with id, title, narration, references.",
                )
            )
            continue

        variant_id = entry.get("id")
        if not isinstance(variant_id, str) or not variant_id.strip():
            failures.append(
                ProvenanceFailure(
                    code="INVALID_VARIANT_ID",
                    target=target,
                    message="variant entry has missing or empty 'id'",
                    remediation="Assign a unique kebab-case 'id' to each variant.",
                )
            )
            continue
        if variant_id in seen_variant_ids:
            failures.append(
                ProvenanceFailure(
                    code="DUPLICATE_VARIANT_ID",
                    target=f"variant:{variant_id}",
                    message=f"duplicate variant id '{variant_id}'",
                    remediation="Deduplicate variant IDs in data/hadith/variants.json.",
                )
            )
        seen_variant_ids.add(variant_id)

        refs = entry.get("references")
        if not isinstance(refs, list) or not refs:
            failures.append(
                ProvenanceFailure(
                    code="EMPTY_VARIANT_REFERENCES",
                    target=f"variant:{variant_id}",
                    message="variant has no references",
                    remediation="Provide at least one verified collection reference per variant.",
                )
            )
            continue

        seen_pairs: set[tuple[str, int]] = set()
        for ref in refs:
            total_refs += 1
            col = ref.get("collection") if isinstance(ref, dict) else None
            num = ref.get("number") if isinstance(ref, dict) else None
            if not isinstance(col, str) or isinstance(num, bool) or not isinstance(num, int):
                unknown_refs += 1
                failures.append(
                    ProvenanceFailure(
                        code="INVALID_VARIANT_REFERENCE",
                        target=f"variant:{variant_id}",
                        message=f"malformed variant reference {ref!r}",
                        remediation="Specify string 'collection' and integer 'number' for every variant reference.",
                    )
                )
                continue

            pair = (col, num)
            if pair in seen_pairs:
                failures.append(
                    ProvenanceFailure(
                        code="DUPLICATE_VARIANT_REFERENCE",
                        target=f"variant:{variant_id}",
                        message=f"duplicate reference ({col}, {num}) inside variant '{variant_id}'",
                        remediation="Remove duplicate (collection, number) references within the same variant.",
                    )
                )
            seen_pairs.add(pair)

            collection_map = collection_records.get(col)
            if collection_map is None:
                unknown_refs += 1
                failures.append(
                    ProvenanceFailure(
                        code="UNRESOLVED_VARIANT_COLLECTION",
                        target=f"variant:{variant_id}",
                        message=f"reference ({col}, {num}) points to unknown collection '{col}'",
                        remediation="Use a canonical bundled collection key in data/hadith/variants.json.",
                    )
                )
                continue

            record = collection_map.get(num)
            if record is None:
                unknown_refs += 1
                failures.append(
                    ProvenanceFailure(
                        code="UNRESOLVED_VARIANT_NUMBER",
                        target=f"variant:{variant_id}",
                        message=f"reference ({col}, {num}) does not exist in bundled {col}.json",
                        remediation="Verify the hadith number against data/hadith/<collection>.json.",
                    )
                )
                continue

            ref_book = ref.get("book")
            ref_bn = ref.get("book_number")
            if ref_book is not None and record.get("book") != ref_book:
                failures.append(
                    ProvenanceFailure(
                        code="VARIANT_BOOK_MISMATCH",
                        target=f"variant:{variant_id}",
                        message=(
                            f"reference ({col}, {num}) declares book={ref_book} "
                            f"but bundled record has book={record.get('book')}"
                        ),
                        remediation="Align variant 'book' metadata with the bundled collection record.",
                    )
                )
                continue
            if ref_bn is not None and record.get("bn") != ref_bn:
                failures.append(
                    ProvenanceFailure(
                        code="VARIANT_BOOK_NUMBER_MISMATCH",
                        target=f"variant:{variant_id}",
                        message=(
                            f"reference ({col}, {num}) declares book_number={ref_bn} "
                            f"but bundled record has bn={record.get('bn')}"
                        ),
                        remediation="Align variant 'book_number' metadata with the bundled collection record.",
                    )
                )
                continue

            runtime_record = grading_source.get(col, num, ref_book)
            if runtime_record is None:
                unknown_refs += 1
                failures.append(
                    ProvenanceFailure(
                        code="RUNTIME_LOOKUP_FAILED",
                        target=f"variant:{variant_id}",
                        message=f"BundledGradingSource.get({col!r}, {num}, book={ref_book}) returned None",
                        remediation="Ensure hadith.BundledGradingSource can resolve the variant reference.",
                    )
                )
                continue

            resolved_refs += 1

    verified = len(failures) == before_count
    return VariantAudit(
        variant_count=len(variants),
        reference_count=total_refs,
        resolved_references=resolved_refs,
        unknown_references=unknown_refs,
        sha256=actual_sha,
        verified=verified,
    )


def verify_provenance(
    data_dir: Path = DEFAULT_DATA_DIR,
    baseline_path: Path = DEFAULT_BASELINE_PATH,
) -> ProvenanceReport:
    """Verify all Hadith collection sources and variant provenance offline."""
    failures: list[ProvenanceFailure] = []
    baseline = _load_json_file(baseline_path, failures, "baseline")
    if not isinstance(baseline, dict):
        return ProvenanceReport(baseline_version="unknown", owner="unknown", failures=failures)

    failures.extend(_scan_sensitive_text(baseline_path.read_text(encoding="utf-8"), "baseline"))
    _validate_baseline_governance(baseline, failures)

    baseline_version = str(baseline.get("baseline_version", "unknown"))
    owner = str(baseline.get("owner", "unknown"))
    source_policy = baseline.get("source_policy", {})
    expected_collections = baseline.get("collections", {})

    if not isinstance(expected_collections, dict) or not expected_collections:
        failures.append(
            ProvenanceFailure(
                code="BASELINE_COLLECTIONS",
                target="baseline",
                message="baseline 'collections' must be a non-empty mapping",
                remediation="Pin every bundled hadith collection in data/eval/hadith_provenance_baseline.json.",
            )
        )
        expected_collections = {}

    if data_dir.exists():
        on_disk = {p.stem for p in data_dir.glob("*.json") if p.name != "variants.json"}
        untracked = sorted(on_disk - set(expected_collections.keys()))
        for key in untracked:
            failures.append(
                ProvenanceFailure(
                    code="UNTRACKED_COLLECTION",
                    target=f"collection:{key}",
                    message=f"data/hadith/{key}.json is not pinned in the provenance baseline",
                    remediation="Add the collection to data/eval/hadith_provenance_baseline.json or remove the untracked file.",
                )
            )

    collection_audits: list[CollectionAudit] = []
    collection_records: dict[str, dict[int | float, dict[str, Any]]] = {}
    for col_key in sorted(expected_collections.keys()):
        spec = expected_collections[col_key]
        audit, records = _audit_collection(col_key, spec, data_dir, source_policy, failures)
        collection_audits.append(audit)
        collection_records[col_key] = records

    variant_audit = _audit_variants(data_dir, baseline, collection_records, failures)

    report = ProvenanceReport(
        baseline_version=baseline_version,
        owner=owner,
        collections=collection_audits,
        variants=variant_audit,
        failures=failures,
    )

    thresholds = baseline.get("thresholds", {})
    min_collections = int(thresholds.get("min_collections", 1))
    min_total_hadiths = int(thresholds.get("min_total_hadiths", 1))
    min_variants = int(thresholds.get("min_variants", 1))
    min_variant_refs = int(thresholds.get("min_variant_references", 1))
    min_coverage = float(thresholds.get("source_provenance_coverage_min", 1.0))
    min_resolution = float(thresholds.get("variant_resolution_rate_min", 1.0))
    max_unknown = int(thresholds.get("max_unknown_variant_references", 0))

    if len(report.collections) < min_collections:
        failures.append(
            ProvenanceFailure(
                code="THRESHOLD_COLLECTIONS",
                target="thresholds",
                message=f"collection count {len(report.collections)} < min_collections {min_collections}",
                remediation="Restore missing hadith collections or adjust threshold with review.",
            )
        )
    if report.total_hadiths < min_total_hadiths:
        failures.append(
            ProvenanceFailure(
                code="THRESHOLD_TOTAL_HADITHS",
                target="thresholds",
                message=f"total hadiths {report.total_hadiths} < min_total_hadiths {min_total_hadiths}",
                remediation="Check for truncated collection JSON files.",
            )
        )
    if variant_audit.variant_count < min_variants:
        failures.append(
            ProvenanceFailure(
                code="THRESHOLD_VARIANTS",
                target="thresholds",
                message=f"variant count {variant_audit.variant_count} < min_variants {min_variants}",
                remediation="Restore removed variants in data/hadith/variants.json.",
            )
        )
    if variant_audit.reference_count < min_variant_refs:
        failures.append(
            ProvenanceFailure(
                code="THRESHOLD_VARIANT_REFS",
                target="thresholds",
                message=f"variant reference count {variant_audit.reference_count} < min_variant_references {min_variant_refs}",
                remediation="Restore removed variant references in data/hadith/variants.json.",
            )
        )
    if report.source_provenance_coverage < min_coverage:
        failures.append(
            ProvenanceFailure(
                code="THRESHOLD_PROVENANCE_COVERAGE",
                target="thresholds",
                message=(
                    f"source_provenance_coverage {report.source_provenance_coverage:.4f} "
                    f"< minimum {min_coverage:.4f}"
                ),
                remediation="Fix all collection provenance failures reported above.",
            )
        )
    if report.variant_resolution_rate < min_resolution:
        failures.append(
            ProvenanceFailure(
                code="THRESHOLD_VARIANT_RESOLUTION",
                target="thresholds",
                message=(
                    f"variant_resolution_rate {report.variant_resolution_rate:.4f} " f"< minimum {min_resolution:.4f}"
                ),
                remediation="Fix all broken variant references reported above.",
            )
        )
    if variant_audit.unknown_references > max_unknown:
        failures.append(
            ProvenanceFailure(
                code="THRESHOLD_UNKNOWN_VARIANT_REFS",
                target="thresholds",
                message=(
                    f"unknown variant references {variant_audit.unknown_references} "
                    f"> max_unknown_variant_references {max_unknown}"
                ),
                remediation="Ensure every variant reference resolves to an existing bundled hadith.",
            )
        )

    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify Hadith collection source and variant provenance offline.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR, help="Path to data/hadith directory")
    parser.add_argument(
        "--baseline",
        type=Path,
        default=DEFAULT_BASELINE_PATH,
        help="Path to hadith_provenance_baseline.json",
    )
    args = parser.parse_args(argv)

    report = verify_provenance(data_dir=args.data_dir, baseline_path=args.baseline)
    print(json.dumps(report.summary_dict(), sort_keys=True))
    for failure in report.failures:
        print(failure.format_line(), file=sys.stderr)
    return 0 if report.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

"""Unit, integration, and evaluation tests for Hadith source and variant provenance (#816).

Runs completely offline with deterministic fixtures and zero secrets.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

import hadith_provenance as hp
import hadith_research as hr


def _write_json(path: Path, payload: dict[str, Any], *, crlf: bool = False) -> str:
    raw = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    if crlf:
        raw = raw.replace("\n", "\r\n")
    path.write_bytes(raw.encode("utf-8"))
    return hp.sha256_lf(path)


def _build_fixture(tmp_path: Path, *, crlf: bool = False) -> tuple[Path, Path]:
    """Create a minimal deterministic Hadith + variants + baseline fixture."""
    data_dir = tmp_path / "hadith"
    data_dir.mkdir(parents=True, exist_ok=True)
    baseline_path = tmp_path / "hadith_provenance_baseline.json"

    bukhari_payload = {
        "collection": "bukhari",
        "name": "Sahih al-Bukhari",
        "source": {"repo": "fawazahmed0/hadith-api", "ref": "1", "fetched": "2026-08-30"},
        "hadiths": [
            {
                "n": 1,
                "book": 1,
                "bn": 1,
                "an": 1,
                "grade": "SAHIH",
                "chain": "MARFU",
                "graders": [
                    {
                        "g": "Scholarly consensus (Bukhari and Muslim)",
                        "raw": "Sahih (ijma')",
                        "s": "SAHIH",
                        "c": "MARFU",
                    }
                ],
            }
        ],
    }
    abudawud_payload = {
        "collection": "abudawud",
        "name": "Sunan Abu Dawud",
        "source": {"repo": "fawazahmed0/hadith-api", "ref": "1", "fetched": "2026-08-30"},
        "hadiths": [
            {
                "n": 2201,
                "book": 13,
                "bn": 27,
                "an": 2201,
                "grade": "SAHIH",
                "chain": "MARFU",
                "graders": [{"g": "Al-Albani", "raw": "Sahih", "s": "SAHIH", "c": "MARFU"}],
            }
        ],
    }
    dehlawi_payload = {
        "collection": "dehlawi",
        "name": "Forty Hadith of Shah Waliullah al-Dehlawi",
        "source": {"repo": "fawazahmed0/hadith-api", "ref": "1", "fetched": "2026-08-30"},
        "hadiths": [
            {
                "n": 1,
                "book": 1,
                "bn": 1,
                "an": 1,
                "grade": "UNKNOWN",
                "chain": "MARFU",
                "graders": [],
            }
        ],
    }
    variants_payload = {
        "version": 1,
        "description": "Deterministic fixture variant map.",
        "provenance": "Verified against pinned fawazahmed0/hadith-api edition files.",
        "variants": [
            {
                "id": "intentions",
                "title": "Actions are by intentions",
                "narration": "Actions are judged by intentions.",
                "references": [
                    {"collection": "bukhari", "number": 1, "book": 1, "book_number": 1, "note": "Opening"},
                    {"collection": "abudawud", "number": 2201, "book": 13, "book_number": 27, "note": "Talaq"},
                ],
            }
        ],
    }

    hashes = {
        "bukhari": _write_json(data_dir / "bukhari.json", bukhari_payload, crlf=crlf),
        "abudawud": _write_json(data_dir / "abudawud.json", abudawud_payload, crlf=crlf),
        "dehlawi": _write_json(data_dir / "dehlawi.json", dehlawi_payload, crlf=crlf),
    }
    variants_sha = _write_json(data_dir / "variants.json", variants_payload, crlf=crlf)

    baseline_payload = {
        "baseline_version": "1.0.0",
        "schema_version": 1,
        "owner": "deenbridge-ai-quality",
        "rollback_plan": "Revert data/hadith and baseline together.",
        "source_policy": {
            "allowed_repos": ["fawazahmed0/hadith-api"],
            "pinned_ref": "1",
            "license": "The Unlicense",
            "no_bundled_text_fields": ["text", "arabic", "translation", "matn", "body"],
            "consensus_collections": ["bukhari"],
            "unknown_grade_collections": ["dehlawi"],
        },
        "thresholds": {
            "min_collections": 3,
            "min_total_hadiths": 3,
            "min_variants": 1,
            "min_variant_references": 2,
            "source_provenance_coverage_min": 1.0,
            "variant_resolution_rate_min": 1.0,
            "max_unknown_variant_references": 0,
        },
        "collections": {
            "bukhari": {
                "file": "data/hadith/bukhari.json",
                "name": "Sahih al-Bukhari",
                "source_repo": "fawazahmed0/hadith-api",
                "source_ref": "1",
                "fetched": "2026-08-30",
                "hadith_count": 1,
                "min_hadith_count": 1,
                "sha256": hashes["bukhari"],
            },
            "abudawud": {
                "file": "data/hadith/abudawud.json",
                "name": "Sunan Abu Dawud",
                "source_repo": "fawazahmed0/hadith-api",
                "source_ref": "1",
                "fetched": "2026-08-30",
                "hadith_count": 1,
                "min_hadith_count": 1,
                "sha256": hashes["abudawud"],
            },
            "dehlawi": {
                "file": "data/hadith/dehlawi.json",
                "name": "Forty Hadith of Shah Waliullah al-Dehlawi",
                "source_repo": "fawazahmed0/hadith-api",
                "source_ref": "1",
                "fetched": "2026-08-30",
                "hadith_count": 1,
                "min_hadith_count": 1,
                "sha256": hashes["dehlawi"],
            },
        },
        "variants": {
            "file": "data/hadith/variants.json",
            "version": 1,
            "variant_count": 1,
            "reference_count": 2,
            "sha256": variants_sha,
        },
        "history": [
            {
                "baseline_version": "1.0.0",
                "collections_digest": hp.compute_collections_digest(hashes),
                "variants_sha256": variants_sha,
            }
        ],
    }
    _write_json(baseline_path, baseline_payload, crlf=crlf)
    return data_dir, baseline_path


def _codes(report: hp.ProvenanceReport) -> set[str]:
    return {f.code for f in report.failures}


# ---------------------------------------------------------------------------
# Deterministic fixture unit tests
# ---------------------------------------------------------------------------


class TestFixtureProvenance:
    def test_valid_fixture_passes_and_meets_thresholds(self, tmp_path: Path):
        data_dir, baseline_path = _build_fixture(tmp_path)
        report = hp.verify_provenance(data_dir=data_dir, baseline_path=baseline_path)

        assert report.ok is True
        assert report.source_provenance_coverage == 1.0
        assert report.variant_resolution_rate == 1.0
        assert report.total_hadiths == 3
        summary = report.summary_dict()
        assert summary["ok"] is True
        assert summary["failed"] == 0
        assert summary["collections_verified"] == 3
        assert summary["variant_references"] == 2

    def test_crlf_line_endings_produce_identical_hashes(self, tmp_path: Path):
        lf_dir = tmp_path / "lf"
        crlf_dir = tmp_path / "crlf"
        data_lf, base_lf = _build_fixture(lf_dir, crlf=False)
        data_crlf, _ = _build_fixture(crlf_dir, crlf=True)

        # Verify CRLF data files pass against LF baseline hashes.
        report = hp.verify_provenance(data_dir=data_crlf, baseline_path=base_lf)
        assert report.ok is True
        assert hp.sha256_lf(data_lf / "bukhari.json") == hp.sha256_lf(data_crlf / "bukhari.json")

    def test_detects_sha256_drift_without_baseline_update(self, tmp_path: Path):
        data_dir, baseline_path = _build_fixture(tmp_path)
        path = data_dir / "abudawud.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        payload["hadiths"][0]["an"] = 9999
        _write_json(path, payload)

        report = hp.verify_provenance(data_dir=data_dir, baseline_path=baseline_path)
        assert report.ok is False
        assert "SHA256_MISMATCH" in _codes(report)
        assert "THRESHOLD_PROVENANCE_COVERAGE" in _codes(report)

    def test_detects_unpinned_source_ref_and_disallowed_repo(self, tmp_path: Path):
        data_dir, baseline_path = _build_fixture(tmp_path)
        path = data_dir / "abudawud.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        payload["source"] = {"repo": "untrusted/fork", "ref": "main", "fetched": "not-a-date"}
        new_sha = _write_json(path, payload)

        baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
        baseline["collections"]["abudawud"]["sha256"] = new_sha
        _write_json(baseline_path, baseline)

        report = hp.verify_provenance(data_dir=data_dir, baseline_path=baseline_path)
        codes = _codes(report)
        assert "UNALLOWED_SOURCE_REPO" in codes
        assert "UNPINNED_SOURCE_REF" in codes
        assert "INVALID_FETCH_DATE" in codes

    def test_detects_disallowed_bundled_translation_text(self, tmp_path: Path):
        data_dir, baseline_path = _build_fixture(tmp_path)
        path = data_dir / "abudawud.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        payload["hadiths"][0]["text"] = "Translated text should not be bundled."
        new_sha = _write_json(path, payload)

        baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
        baseline["collections"]["abudawud"]["sha256"] = new_sha
        _write_json(baseline_path, baseline)

        report = hp.verify_provenance(data_dir=data_dir, baseline_path=baseline_path)
        assert "BUNDLED_TEXT_POLICY" in _codes(report)

    def test_detects_consensus_and_unknown_policy_violations(self, tmp_path: Path):
        data_dir, baseline_path = _build_fixture(tmp_path)
        b_path = data_dir / "bukhari.json"
        b_payload = json.loads(b_path.read_text(encoding="utf-8"))
        b_payload["hadiths"][0]["grade"] = "DAIF"
        b_sha = _write_json(b_path, b_payload)

        d_path = data_dir / "dehlawi.json"
        d_payload = json.loads(d_path.read_text(encoding="utf-8"))
        d_payload["hadiths"][0]["grade"] = "SAHIH"
        d_sha = _write_json(d_path, d_payload)

        baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
        baseline["collections"]["bukhari"]["sha256"] = b_sha
        baseline["collections"]["dehlawi"]["sha256"] = d_sha
        _write_json(baseline_path, baseline)

        report = hp.verify_provenance(data_dir=data_dir, baseline_path=baseline_path)
        policy_failures = [f for f in report.failures if f.code == "CONSENSUS_POLICY_VIOLATION"]
        assert len(policy_failures) == 2

    def test_detects_untracked_and_missing_collections(self, tmp_path: Path):
        data_dir, baseline_path = _build_fixture(tmp_path)
        _write_json(data_dir / "extra.json", {"collection": "extra", "hadiths": []})
        (data_dir / "dehlawi.json").unlink()

        report = hp.verify_provenance(data_dir=data_dir, baseline_path=baseline_path)
        codes = _codes(report)
        assert "UNTRACKED_COLLECTION" in codes
        assert "MISSING_FILE" in codes

    def test_detects_broken_variant_reference_and_book_mismatch(self, tmp_path: Path):
        data_dir, baseline_path = _build_fixture(tmp_path)
        v_path = data_dir / "variants.json"
        v_payload = json.loads(v_path.read_text(encoding="utf-8"))
        v_payload["variants"][0]["references"] = [
            {"collection": "bukhari", "number": 1, "book": 99, "book_number": 1, "note": "Wrong book"},
            {"collection": "abudawud", "number": 999999, "book": 13, "book_number": 27, "note": "Missing"},
            {"collection": "unknown_col", "number": 1, "book": 1, "book_number": 1, "note": "Unknown col"},
        ]
        v_sha = _write_json(v_path, v_payload)

        baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
        baseline["variants"]["sha256"] = v_sha
        _write_json(baseline_path, baseline)

        report = hp.verify_provenance(data_dir=data_dir, baseline_path=baseline_path)
        codes = _codes(report)
        assert "VARIANT_BOOK_MISMATCH" in codes
        assert "UNRESOLVED_VARIANT_NUMBER" in codes
        assert "UNRESOLVED_VARIANT_COLLECTION" in codes
        assert "THRESHOLD_VARIANT_RESOLUTION" in codes
        assert report.variant_resolution_rate == 0.0

    def test_detects_duplicate_variant_ids_and_references(self, tmp_path: Path):
        data_dir, baseline_path = _build_fixture(tmp_path)
        v_path = data_dir / "variants.json"
        v_payload = json.loads(v_path.read_text(encoding="utf-8"))
        v_payload["variants"][0]["references"].append(
            {"collection": "bukhari", "number": 1, "book": 1, "book_number": 1, "note": "Dup ref"}
        )
        v_payload["variants"].append(dict(v_payload["variants"][0]))
        v_sha = _write_json(v_path, v_payload)

        baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
        baseline["variants"]["sha256"] = v_sha
        _write_json(baseline_path, baseline)

        report = hp.verify_provenance(data_dir=data_dir, baseline_path=baseline_path)
        codes = _codes(report)
        assert "DUPLICATE_VARIANT_ID" in codes
        assert "DUPLICATE_VARIANT_REFERENCE" in codes

    def test_detects_missing_governance_fields_and_sensitive_content_without_echoing(self, tmp_path: Path):
        data_dir, baseline_path = _build_fixture(tmp_path)
        secret_email = "private.person@example.com"
        baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
        baseline["owner"] = ""
        baseline["rollback_plan"] = f"Contact {secret_email}"
        baseline["history"] = []
        _write_json(baseline_path, baseline)

        report = hp.verify_provenance(data_dir=data_dir, baseline_path=baseline_path)
        codes = _codes(report)
        assert "BASELINE_GOVERNANCE" in codes
        assert "SENSITIVE_CONTENT" in codes
        rendered = "\n".join(f.format_line() for f in report.failures)
        assert secret_email not in rendered

    def test_cli_exit_codes_and_actionable_output(self, tmp_path: Path, capsys: pytest.CaptureFixture[str]):
        data_dir, baseline_path = _build_fixture(tmp_path)
        rc_ok = hp.main(["--data-dir", str(data_dir), "--baseline", str(baseline_path)])
        captured_ok = capsys.readouterr()
        assert rc_ok == 0
        parsed = json.loads(captured_ok.out.strip())
        assert parsed["ok"] is True
        assert captured_ok.err == ""

        # Tamper with variants.json to trigger actionable failure output.
        (data_dir / "variants.json").write_text('{"version": 1, "variants": []}\n', encoding="utf-8")
        rc_fail = hp.main(["--data-dir", str(data_dir), "--baseline", str(baseline_path)])
        captured_fail = capsys.readouterr()
        assert rc_fail == 1
        assert "FAIL [SHA256_MISMATCH]" in captured_fail.err
        assert "FAIL [MISSING_VARIANT_PROVENANCE]" in captured_fail.err


# ---------------------------------------------------------------------------
# Repository integration & evaluation tests (real committed datasets)
# ---------------------------------------------------------------------------


class TestCommittedHadithProvenance:
    def test_committed_dataset_passes_full_provenance_audit(self):
        report = hp.verify_provenance()
        assert report.ok is True, [f.format_line() for f in report.failures]
        assert len(report.collections) == 10
        assert report.source_provenance_coverage == 1.0
        assert report.variant_resolution_rate == 1.0
        assert report.total_hadiths >= 36512
        assert report.variants is not None
        assert report.variants.variant_count >= 7
        assert report.variants.reference_count >= 21
        assert report.variants.unknown_references == 0

    def test_every_curated_variant_resolves_through_research_agent(self):
        variants = hr.load_variants()
        assert variants
        for variant_id in variants:
            match = hr.build_variant_match(variant_id)
            assert match is not None
            assert match.references
            for ref in match.references:
                assert ref.verified is True, f"{variant_id}: {ref.collection} {ref.number} failed lookup"
                looked_up = hr.lookup(ref.collection, ref.number, ref.book)
                assert looked_up is not None
                assert any(v.variant_id == variant_id for v in looked_up.variants)

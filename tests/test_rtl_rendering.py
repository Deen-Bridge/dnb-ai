"""Offline tests for the RTL and mixed-language rendering contract (#878).

These tests pin the release proof that plain-text benchmark scores cannot
establish: direction metadata, punctuation, citation association, copied text,
screen-reader order, focus navigation, the visual-regression gate, the
sacred-text reviewer sign-off, and the retained release artifacts.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from rtl_rendering import (
    FIXTURES,
    FIXTURE_IDS,
    VIEWPORTS,
    DirectionMetadata,
    ReleaseArtifacts,
    RenderedAnswer,
    RenderingFixture,
    ReviewerSignOff,
    VisualDiff,
    artifact_violations,
    bidi_controls_in,
    check_citations,
    check_copied_text,
    check_direction,
    check_focus_navigation,
    check_punctuation,
    check_responsive_layout,
    check_screen_reader_order,
    direction_metadata_violations,
    expected_direction,
    expected_direction_metadata,
    failed_checks,
    fixture_by_id,
    has_arabic_script,
    is_mixed_script,
    load_artifacts,
    rendering_matrix,
    run_checks,
    sacred_text_fixtures,
    script_profile,
    sign_off_violations,
    visual_regression_verdict,
    write_artifacts,
)


def _rendered(fixture: RenderingFixture, viewport: str = "desktop", **overrides: object) -> RenderedAnswer:
    """Build a RenderedAnswer that satisfies every check for *fixture*."""
    metadata = expected_direction_metadata(fixture)
    defaults: dict[str, object] = {
        "fixture_id": fixture.fixture_id,
        "viewport": viewport,
        "metadata": metadata,
        "rendered_text": fixture.answer,
        "copied_text": fixture.answer,
        "citation_hrefs": tuple(f"https://quran.com/{index + 1}" for index in range(len(fixture.citations))),
        "citation_labels": fixture.citations,
        "screen_reader_order": ("prompt", "answer", "citations") if fixture.citations else ("prompt", "answer"),
        "focus_order": ("prompt", "answer", "citation") if fixture.citations else ("prompt", "answer"),
        "overflow_x": 0,
        "clipped": False,
    }
    defaults.update(overrides)
    return RenderedAnswer(**defaults)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Fixture matrix
# ---------------------------------------------------------------------------


def test_matrix_covers_required_languages_and_viewports() -> None:
    matrix = rendering_matrix()
    assert {row["viewport"] for row in matrix} == set(VIEWPORTS)
    assert {row["fixture_id"] for row in matrix} == set(FIXTURE_IDS)
    assert len(matrix) == len(FIXTURES) * len(VIEWPORTS)

    languages = {row["language"] for row in matrix}
    assert {"ar", "ur", "sw"} <= languages

    # Arabic, Urdu, Swahili-English, and a mixed-script prompt are all present.
    assert any(row["language"] == "ar" and not row["mixed_script"] for row in matrix)
    assert any(row["language"] == "ur" for row in matrix)
    assert any(row["language"] == "sw" for row in matrix)
    assert any(row["mixed_script"] for row in matrix)


def test_matrix_records_direction_per_case() -> None:
    directions = {row["fixture_id"]: row["direction"] for row in rendering_matrix()}
    assert directions["ar-quran-quote"] == "rtl"
    assert directions["ur-quran-quote"] == "rtl"
    assert directions["sw-en-mixed"] == "ltr"
    assert directions["mixed-script-prompt"] == "rtl"


def test_sacred_text_fixtures_quote_arabic_script() -> None:
    sacred = sacred_text_fixtures()
    assert sacred, "at least one fixture must exercise sacred-text rendering"
    for fixture in sacred:
        assert has_arabic_script(fixture.answer)
        assert fixture.citations, "a Quran quotation must carry a surah:ayah citation"


def test_fixture_lookup_rejects_unknown_id() -> None:
    assert fixture_by_id("ar-quran-quote").language == "ar"
    with pytest.raises(KeyError):
        fixture_by_id("does-not-exist")


# ---------------------------------------------------------------------------
# Script and direction helpers
# ---------------------------------------------------------------------------


def test_script_profile_separates_script_from_language() -> None:
    profile = script_profile("Nguzo za Uislamu ni tano: Shahada")
    assert profile["latin"] > 0
    assert profile["arabic"] == 0
    assert not is_mixed_script("Nguzo za Uislamu ni tano: Shahada")

    mixed = "The verse ﴿إِنَّ مَعَ الْعُسْرِ يُسْرًا﴾ means ease"
    assert is_mixed_script(mixed)
    assert has_arabic_script(mixed)


def test_expected_direction_prefers_language_then_script() -> None:
    assert expected_direction("ar") == "rtl"
    assert expected_direction("ur") == "rtl"
    assert expected_direction("ar-EG") == "rtl"
    assert expected_direction("sw") == "ltr"
    assert expected_direction("en") == "ltr"
    # Auto-detected (no language echoed): fall back to script profiling.
    assert expected_direction(None, "ما هي أركان الإسلام؟") == "rtl"
    assert expected_direction(None, "What are the pillars of Islam?") == "ltr"


def test_bidi_controls_are_detected() -> None:
    assert bidi_controls_in("plain text") == []
    assert bidi_controls_in("a\u200fb") == ["\u200f"]


# ---------------------------------------------------------------------------
# Direction metadata assertions
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("fixture", FIXTURES, ids=FIXTURE_IDS)
def test_direction_metadata_matches_fixture(fixture: RenderingFixture) -> None:
    metadata = expected_direction_metadata(fixture)
    assert direction_metadata_violations(fixture, metadata) == []
    assert metadata.dir == fixture.direction
    assert metadata.lang == fixture.language


def test_direction_metadata_violation_is_reported() -> None:
    fixture = fixture_by_id("ar-quran-quote")
    wrong = DirectionMetadata(dir="ltr", lang="ar", text_direction="ltr", unicode_bidi="normal")
    violations = direction_metadata_violations(fixture, wrong)
    assert any("dir='ltr'" in violation for violation in violations)
    assert any("text-direction" in violation for violation in violations)


def test_direction_check_fails_on_wrong_direction() -> None:
    fixture = fixture_by_id("ar-quran-quote")
    rendered = _rendered(fixture, metadata=DirectionMetadata(dir="ltr", lang="ar"))
    result = check_direction(fixture, rendered)
    assert not result.passed
    assert "expected 'rtl'" in result.detail


# ---------------------------------------------------------------------------
# Punctuation, citations, and copied text
# ---------------------------------------------------------------------------


def test_rtl_punctuation_must_survive_rendering() -> None:
    fixture = fixture_by_id("ar-quran-quote")
    assert check_punctuation(fixture, _rendered(fixture)).passed

    # A bidi reordering that swaps the Arabic question mark for the Latin one.
    broken = _rendered(fixture, rendered_text=fixture.answer.replace("\u061f", "?"))
    result = check_punctuation(fixture, broken)
    assert not result.passed
    assert "question_mark" in result.detail


def test_bidi_controls_must_not_leak_into_rendered_text() -> None:
    fixture = fixture_by_id("ur-quran-quote")
    leaked = _rendered(fixture, rendered_text="\u200f" + fixture.answer)
    result = check_punctuation(fixture, leaked)
    assert not result.passed
    assert "bidi control" in result.detail


def test_citation_links_must_render_in_order() -> None:
    fixture = fixture_by_id("ar-quran-quote")
    assert check_citations(fixture, _rendered(fixture)).passed

    missing = _rendered(fixture, citation_hrefs=(), citation_labels=())
    result = check_citations(fixture, missing)
    assert not result.passed
    assert "citation links rendered" in result.detail

    dead_link = _rendered(fixture, citation_hrefs=("#",))
    assert not check_citations(fixture, dead_link).passed


def test_citation_label_must_match_the_quoted_ayah() -> None:
    fixture = fixture_by_id("ar-quran-quote")
    wrong_ayah = _rendered(fixture, citation_labels=("Al-Baqarah 2:255",))
    result = check_citations(fixture, wrong_ayah)
    assert not result.passed
    assert "Ash-Sharh 94:6" in result.detail


def test_copied_text_must_match_rendered_text() -> None:
    fixture = fixture_by_id("ar-quran-quote")
    assert check_copied_text(fixture, _rendered(fixture)).passed

    truncated = _rendered(fixture, copied_text="أركان الإسلام خمسة")
    assert not check_copied_text(fixture, truncated).passed

    with_controls = _rendered(fixture, copied_text="\u202b" + fixture.answer)
    result = check_copied_text(fixture, with_controls)
    assert not result.passed
    assert "bidi control" in result.detail


def test_copied_sacred_text_must_keep_arabic_script() -> None:
    fixture = fixture_by_id("ar-quran-quote")
    transliterated = _rendered(fixture, copied_text="Inna ma'al usri yusra")
    result = check_copied_text(fixture, transliterated)
    assert not result.passed
    assert "Arabic script" in result.detail


# ---------------------------------------------------------------------------
# Accessibility: screen-reader order and focus navigation
# ---------------------------------------------------------------------------


def test_screen_reader_order_must_follow_logical_reading_order() -> None:
    fixture = fixture_by_id("ar-quran-quote")
    assert check_screen_reader_order(fixture, _rendered(fixture)).passed

    reversed_order = _rendered(fixture, screen_reader_order=("citations", "answer", "prompt"))
    result = check_screen_reader_order(fixture, reversed_order)
    assert not result.passed
    assert "starts with" in result.detail

    no_citations = _rendered(fixture, screen_reader_order=("prompt", "answer"))
    assert not check_screen_reader_order(fixture, no_citations).passed


def test_focus_navigation_must_reach_citation_links() -> None:
    fixture = fixture_by_id("ar-quran-quote")
    assert check_focus_navigation(fixture, _rendered(fixture)).passed

    unreachable = _rendered(fixture, focus_order=("prompt", "answer"))
    result = check_focus_navigation(fixture, unreachable)
    assert not result.passed
    assert "not reachable by keyboard" in result.detail


def test_focus_order_must_not_start_after_the_answer() -> None:
    fixture = fixture_by_id("sw-en-mixed")
    backwards = _rendered(fixture, focus_order=("answer", "prompt"))
    result = check_focus_navigation(fixture, backwards)
    assert not result.passed
    assert "starts with" in result.detail


# ---------------------------------------------------------------------------
# Responsive layout
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("viewport", sorted(VIEWPORTS))
def test_responsive_layout_rejects_overflow_and_clipping(viewport: str) -> None:
    fixture = fixture_by_id("ar-quran-quote")
    assert check_responsive_layout(fixture, _rendered(fixture, viewport=viewport)).passed

    overflowing = _rendered(fixture, viewport=viewport, overflow_x=24)
    result = check_responsive_layout(fixture, overflowing)
    assert not result.passed
    assert "horizontal overflow" in result.detail

    clipped = _rendered(fixture, viewport=viewport, clipped=True)
    assert not check_responsive_layout(fixture, clipped).passed


# ---------------------------------------------------------------------------
# Full check run
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("fixture", FIXTURES, ids=FIXTURE_IDS)
@pytest.mark.parametrize("viewport", sorted(VIEWPORTS))
def test_all_checks_pass_for_a_correct_render(fixture: RenderingFixture, viewport: str) -> None:
    results = run_checks(fixture, _rendered(fixture, viewport=viewport))
    assert failed_checks(results) == []
    assert {result.name for result in results} == {
        "direction_metadata",
        "punctuation",
        "citation_links",
        "copied_text",
        "screen_reader_order",
        "focus_navigation",
        "responsive_layout",
    }


def test_a_single_broken_render_fails_the_run() -> None:
    fixture = fixture_by_id("ur-quran-quote")
    broken = _rendered(
        fixture,
        metadata=DirectionMetadata(dir="ltr", lang="ur"),
        overflow_x=12,
    )
    failures = failed_checks(run_checks(fixture, broken))
    assert {failure.name for failure in failures} == {"direction_metadata", "responsive_layout"}


# ---------------------------------------------------------------------------
# Visual regression gate
# ---------------------------------------------------------------------------


def test_visual_diff_within_tolerance_passes() -> None:
    diff = VisualDiff(fixture_id="ar-quran-quote", viewport="desktop", changed_pixels=10, total_pixels=100_000)
    assert visual_regression_verdict(diff).passed


def test_visual_regression_fails_without_approval() -> None:
    diff = VisualDiff(fixture_id="ar-quran-quote", viewport="mobile", changed_pixels=5_000, total_pixels=100_000)
    result = visual_regression_verdict(diff)
    assert not result.passed
    assert "no reviewer approval" in result.detail


def test_visual_regression_passes_with_explicit_approval() -> None:
    diff = VisualDiff(
        fixture_id="ar-quran-quote",
        viewport="mobile",
        changed_pixels=5_000,
        total_pixels=100_000,
        approved=True,
        approver="Amina Yusuf",
        reason="Nastaliq font upgrade, verified against the mushaf",
    )
    result = visual_regression_verdict(diff)
    assert result.passed
    assert "approved by Amina Yusuf" in result.detail


def test_approval_without_an_approver_does_not_count() -> None:
    diff = VisualDiff(
        fixture_id="ar-quran-quote",
        viewport="mobile",
        changed_pixels=5_000,
        total_pixels=100_000,
        approved=True,
        approver=None,
    )
    assert not visual_regression_verdict(diff).passed


# ---------------------------------------------------------------------------
# Reviewer sign-off for sacred-text rendering
# ---------------------------------------------------------------------------


def _sign_off(**overrides: object) -> ReviewerSignOff:
    defaults: dict[str, object] = {
        "reviewer": "Amina Yusuf",
        "role": "Quran/Arabic specialist",
        "reviewed_at": "2025-01-15",
        "fixtures": tuple(fixture.fixture_id for fixture in sacred_text_fixtures()),
        "viewports": tuple(VIEWPORTS),
        "approved": True,
        "notes": "Quotations match the Uthmani corpus; citations attach to the right ayah.",
    }
    defaults.update(overrides)
    return ReviewerSignOff(**defaults)  # type: ignore[arg-type]


def test_complete_sign_off_satisfies_the_gate() -> None:
    assert sign_off_violations([_sign_off()]) == []


def test_missing_sign_off_blocks_the_release() -> None:
    violations = sign_off_violations([])
    assert violations == ["no approved reviewer sign-off for sacred-text rendering"]


def test_rejected_sign_off_blocks_the_release() -> None:
    assert sign_off_violations([_sign_off(approved=False)])


def test_sign_off_must_cover_every_sacred_fixture_and_viewport() -> None:
    partial = _sign_off(fixtures=("ar-quran-quote",), viewports=("desktop",))
    violations = sign_off_violations([partial])
    assert any("fixtures not signed off" in violation for violation in violations)
    assert any("viewports not signed off" in violation for violation in violations)


def test_sign_off_must_name_a_reviewer_and_role() -> None:
    violations = sign_off_violations([_sign_off(reviewer="  ", role="")])
    assert any("reviewer name" in violation for violation in violations)
    assert any("reviewer role" in violation for violation in violations)


# ---------------------------------------------------------------------------
# Release artifacts
# ---------------------------------------------------------------------------


def _complete_artifacts() -> ReleaseArtifacts:
    matrix = rendering_matrix()
    return ReleaseArtifacts(
        matrix=matrix,
        screenshots=[f"{row['fixture_id']}-{row['viewport']}.png" for row in matrix],
        traces=[f"{row['fixture_id']}-{row['viewport']}-trace.zip" for row in matrix],
        results=[],
        visual_diffs=[],
        sign_offs=[_sign_off().to_dict()],
    )


def test_complete_artifacts_satisfy_the_release_gate() -> None:
    assert artifact_violations(_complete_artifacts()) == []


def test_artifacts_without_screenshots_or_traces_are_rejected() -> None:
    artifacts = _complete_artifacts()
    artifacts.screenshots = []
    artifacts.traces = []
    violations = artifact_violations(artifacts)
    assert any("no screenshot retained" in violation for violation in violations)
    assert any("no trace retained" in violation for violation in violations)


def test_artifacts_without_a_matrix_are_rejected() -> None:
    artifacts = _complete_artifacts()
    artifacts.matrix = []
    assert "rendering test matrix is missing" in artifact_violations(artifacts)


def test_artifacts_without_sign_off_are_rejected() -> None:
    artifacts = _complete_artifacts()
    artifacts.sign_offs = []
    assert "reviewer sign-off for sacred-text rendering is missing" in artifact_violations(artifacts)


def test_artifacts_round_trip_through_disk(tmp_path: Path) -> None:
    artifacts = _complete_artifacts()
    path = write_artifacts(artifacts, tmp_path / "nested" / "manifest.json")
    assert path.exists()

    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["matrix"] == artifacts.matrix
    assert payload["sign_offs"] == artifacts.sign_offs

    loaded = load_artifacts(path)
    assert loaded.matrix == artifacts.matrix
    assert loaded.screenshots == artifacts.screenshots
    assert loaded.traces == artifacts.traces
    assert artifact_violations(loaded) == []

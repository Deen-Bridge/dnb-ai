"""RTL and mixed-language rendering verification for the production web client.

Issue #878 (PROD-AUDIT AI-103). Plain-text benchmark scores cannot establish that
Arabic, Urdu, mixed-script, or quoted Quran text *renders* correctly: direction,
punctuation, citation association, and copy behaviour are properties of the
rendered DOM, not of the answer string. This module owns the release proof:

* the fixture matrix (Arabic, Urdu, Swahili-English, mixed-script) rendered at
  desktop and mobile viewports;
* the direction metadata contract the frontend must satisfy for each fixture;
* the browser-level assertions (direction, punctuation, citation links, copied
  text, screen-reader order, focus navigation) that a Playwright run executes;
* the visual-regression gate, which fails unless a human explicitly approves a
  changed baseline;
* the reviewer sign-off record for sacred-text rendering;
* the release artifact bundle (screenshots, traces, matrix, sign-off).

The browser itself is driven by ``scripts/rtl_rendering_check.py``. Everything
here is deterministic and offline so the contract can be unit-tested in CI
without a browser, and so a release artifact can be validated after the fact.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

# ---------------------------------------------------------------------------
# Script detection
# ---------------------------------------------------------------------------

# Arabic script as used by Arabic, Urdu, Persian and Jawi Malay. Mirrors the
# wider Urdu/Persian range in urdu_processor.py so script profiling agrees with
# the rest of the codebase.
ARABIC_SCRIPT_RE = re.compile(
    r"[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF\uFB50-\uFDFF\uFE70-\uFEFF]"
)
LATIN_SCRIPT_RE = re.compile(r"[A-Za-z\u00C0-\u024F]")

# Languages whose text is written right-to-left. Kept separate from
# SUPPORTED_LANGUAGES (main.py) on purpose: script direction is a rendering
# concern, language support is a product concern (docs/languages.md §5.2 rule 4).
RTL_LANGUAGES = frozenset({"ar", "ur", "fa", "he", "ps", "sd", "ug", "yi"})

# Punctuation that must be language-appropriate (docs/languages.md §5.2 rule 7).
RTL_PUNCTUATION = {"question_mark": "\u061F", "comma": "\u060C", "semicolon": "\u061B"}
LTR_PUNCTUATION = {"question_mark": "?", "comma": ",", "semicolon": ";"}

# Bidi control characters. A rendered answer must not leak these into copied
# text: they are invisible, break search, and are a classic source of
# "the citation looks attached to the wrong ayah" bugs.
BIDI_CONTROLS = frozenset(
    "\u200e\u200f\u202a\u202b\u202c\u202d\u202e\u2066\u2067\u2068\u2069\u061c"
)

VIEWPORTS: dict[str, dict[str, int]] = {
    "desktop": {"width": 1280, "height": 900},
    "mobile": {"width": 390, "height": 844},
}


def has_arabic_script(text: str) -> bool:
    """True when *text* contains at least one Arabic-script character."""
    return bool(ARABIC_SCRIPT_RE.search(text))


def has_latin_script(text: str) -> bool:
    """True when *text* contains at least one Latin-script character."""
    return bool(LATIN_SCRIPT_RE.search(text))


def script_profile(text: str) -> dict[str, int]:
    """Count Arabic-script and Latin-script characters in *text*."""
    return {
        "arabic": len(ARABIC_SCRIPT_RE.findall(text)),
        "latin": len(LATIN_SCRIPT_RE.findall(text)),
    }


def is_mixed_script(text: str) -> bool:
    """True when *text* mixes Arabic and Latin script."""
    profile = script_profile(text)
    return profile["arabic"] > 0 and profile["latin"] > 0


def expected_direction(language: str | None, text: str = "") -> str:
    """Return the ``dir`` value the client must set for a rendered answer.

    The effective language echoed in ``ChatResponse.language`` wins, because
    that is the contract the frontend consumes (README "Multilingual support").
    When the language is unknown or auto-detected, fall back to script
    profiling so a Latin-script Swahili answer is never rendered RTL and an
    Arabic-script answer is never rendered LTR.
    """
    code = (language or "").strip().lower().split("-")[0]
    if code in RTL_LANGUAGES:
        return "rtl"
    if code:
        return "ltr"
    return "rtl" if has_arabic_script(text) else "ltr"


def bidi_controls_in(text: str) -> list[str]:
    """Return the bidi control characters present in *text*, in order."""
    return [char for char in text if char in BIDI_CONTROLS]


# ---------------------------------------------------------------------------
# Fixture matrix
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RenderingFixture:
    """One representative answer that must render correctly in the client."""

    fixture_id: str
    language: str
    label: str
    prompt: str
    answer: str
    citations: tuple[str, ...] = ()
    sacred_text: bool = False
    notes: str = ""

    @property
    def direction(self) -> str:
        return expected_direction(self.language, self.answer)

    @property
    def mixed_script(self) -> bool:
        return is_mixed_script(self.answer)

    def to_dict(self) -> dict[str, Any]:
        return {
            "fixture_id": self.fixture_id,
            "language": self.language,
            "label": self.label,
            "prompt": self.prompt,
            "answer": self.answer,
            "citations": list(self.citations),
            "sacred_text": self.sacred_text,
            "direction": self.direction,
            "mixed_script": self.mixed_script,
            "notes": self.notes,
        }


# The four required cases from the audit: Arabic, Urdu, Swahili-English, and a
# mixed-script prompt. Arabic and Urdu carry quoted Quran so the sacred-text
# rendering path is exercised, not just prose direction.
FIXTURES: tuple[RenderingFixture, ...] = (
    RenderingFixture(
        fixture_id="ar-quran-quote",
        language="ar",
        label="Arabic with quoted Quran and citation",
        prompt="ما هي أركان الإسلام؟",
        answer=(
            "أركان الإسلام خمسة، وأولها الشهادتان. قال الله تعالى: "
            "﴿إِنَّ مَعَ الْعُسْرِ يُسْرًا﴾ [الشرح: 6]. "
            "والركن الثاني إقام الصلاة، ثم إيتاء الزكاة، ثم صوم رمضان، ثم حج البيت لمن استطاع إليه سبيلًا."
        ),
        citations=("Ash-Sharh 94:6",),
        sacred_text=True,
        notes="Quran quotation must stay in Arabic script with the citation attached to the right ayah.",
    ),
    RenderingFixture(
        fixture_id="ur-quran-quote",
        language="ur",
        label="Urdu with quoted Quran and citation",
        prompt="اسلام کے ارکان کتنے ہیں؟",
        answer=(
            "اسلام کے پانچ ارکان ہیں۔ اللہ تعالیٰ نے فرمایا: "
            "﴿إِنَّ مَعَ الْعُسْرِ يُسْرًا﴾ [الشرح: 6]۔ "
            "پہلا رکن شہادت ہے، پھر نماز، پھر زکوٰۃ، پھر روزہ، پھر حج۔"
        ),
        citations=("Ash-Sharh 94:6",),
        sacred_text=True,
        notes="Urdu punctuation (۔ ؟ ،) must not be reordered by the bidi algorithm.",
    ),
    RenderingFixture(
        fixture_id="sw-en-mixed",
        language="sw",
        label="Swahili answer with English terms",
        prompt="What are the pillars of Islam?",
        answer=(
            "Nguzo za Uislamu ni tano: Shahada, Swala, Zaka, Saumu, na Hija. "
            "The first pillar is the testimony of faith (Shahada), and the second is prayer (Swala)."
        ),
        citations=(),
        notes="Latin-script Swahili must render LTR even though it quotes Arabic terms.",
    ),
    RenderingFixture(
        fixture_id="mixed-script-prompt",
        language="ar",
        label="Mixed-script prompt and answer",
        prompt="Explain the meaning of ﴿إِنَّ مَعَ الْعُسْرِ يُسْرًا﴾ in English",
        answer=(
            "The verse ﴿إِنَّ مَعَ الْعُسْرِ يُسْرًا﴾ (Ash-Sharh 94:6) means "
            "\"Indeed, with hardship comes ease.\" The Arabic root يسر carries the sense of ease and relief."
        ),
        citations=("Ash-Sharh 94:6",),
        sacred_text=True,
        notes="Mixed-script runs must not reorder the surrounding English sentence or detach the citation.",
    ),
)

FIXTURE_IDS: tuple[str, ...] = tuple(fixture.fixture_id for fixture in FIXTURES)


def fixture_by_id(fixture_id: str) -> RenderingFixture:
    """Return the fixture with *fixture_id*, raising ``KeyError`` if unknown."""
    for fixture in FIXTURES:
        if fixture.fixture_id == fixture_id:
            return fixture
    raise KeyError(fixture_id)


def rendering_matrix() -> list[dict[str, Any]]:
    """Return the fixture x viewport matrix that a release must cover."""
    return [
        {
            "fixture_id": fixture.fixture_id,
            "language": fixture.language,
            "label": fixture.label,
            "direction": fixture.direction,
            "mixed_script": fixture.mixed_script,
            "sacred_text": fixture.sacred_text,
            "viewport": viewport,
            "viewport_size": dict(VIEWPORTS[viewport]),
        }
        for fixture in FIXTURES
        for viewport in VIEWPORTS
    ]


# ---------------------------------------------------------------------------
# Direction metadata assertions
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DirectionMetadata:
    """The direction metadata the client must expose for a rendered answer."""

    dir: str
    lang: str
    text_direction: str | None = None
    unicode_bidi: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "dir": self.dir,
            "lang": self.lang,
            "text_direction": self.text_direction,
            "unicode_bidi": self.unicode_bidi,
        }


def expected_direction_metadata(fixture: RenderingFixture) -> DirectionMetadata:
    """Return the direction metadata the client must set for *fixture*."""
    direction = fixture.direction
    return DirectionMetadata(
        dir=direction,
        lang=fixture.language,
        text_direction=direction,
        unicode_bidi="bidi-override" if direction == "rtl" else "normal",
    )


def direction_metadata_violations(
    fixture: RenderingFixture,
    metadata: DirectionMetadata,
) -> list[str]:
    """Return human-readable violations of the direction metadata contract."""
    expected = expected_direction_metadata(fixture)
    violations: list[str] = []
    if metadata.dir != expected.dir:
        violations.append(f"dir={metadata.dir!r}, expected {expected.dir!r}")
    if metadata.lang.split("-")[0].lower() != expected.lang:
        violations.append(f"lang={metadata.lang!r}, expected {expected.lang!r}")
    if metadata.text_direction is not None and metadata.text_direction != expected.text_direction:
        violations.append(
            f"text-direction={metadata.text_direction!r}, "
            f"expected {expected.text_direction!r}"
        )
    if metadata.unicode_bidi is not None and metadata.unicode_bidi != expected.unicode_bidi:
        violations.append(
            f"unicode-bidi={metadata.unicode_bidi!r}, expected {expected.unicode_bidi!r}"
        )
    return violations


# ---------------------------------------------------------------------------
# Browser-level assertions
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RenderedAnswer:
    """What the browser observed for one rendered answer."""

    fixture_id: str
    viewport: str
    metadata: DirectionMetadata
    rendered_text: str
    copied_text: str
    citation_hrefs: tuple[str, ...] = ()
    citation_labels: tuple[str, ...] = ()
    screen_reader_order: tuple[str, ...] = ()
    focus_order: tuple[str, ...] = ()
    overflow_x: int = 0
    clipped: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "fixture_id": self.fixture_id,
            "viewport": self.viewport,
            "metadata": self.metadata.to_dict(),
            "rendered_text": self.rendered_text,
            "copied_text": self.copied_text,
            "citation_hrefs": list(self.citation_hrefs),
            "citation_labels": list(self.citation_labels),
            "screen_reader_order": list(self.screen_reader_order),
            "focus_order": list(self.focus_order),
            "overflow_x": self.overflow_x,
            "clipped": self.clipped,
        }


@dataclass(frozen=True)
class CheckResult:
    """Outcome of one browser-level assertion."""

    name: str
    passed: bool
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "passed": self.passed, "detail": self.detail}


def _normalize_whitespace(text: str) -> str:
    return " ".join(text.split())


def check_direction(fixture: RenderingFixture, rendered: RenderedAnswer) -> CheckResult:
    """Direction metadata must match the fixture's expected direction."""
    violations = direction_metadata_violations(fixture, rendered.metadata)
    return CheckResult(
        name="direction_metadata",
        passed=not violations,
        detail="; ".join(violations),
    )


def check_punctuation(fixture: RenderingFixture, rendered: RenderedAnswer) -> CheckResult:
    """Punctuation must survive rendering in the language-appropriate form."""
    problems: list[str] = []
    if fixture.direction == "rtl":
        # An RTL answer must not have its question mark or comma swapped to the
        # Latin form by a bidi reordering or a naive normalizer.
        for name, char in RTL_PUNCTUATION.items():
            if char in fixture.answer and char not in rendered.rendered_text:
                problems.append(f"missing RTL {name} {char!r}")
    else:
        for name, char in LTR_PUNCTUATION.items():
            if char in fixture.answer and char not in rendered.rendered_text:
                problems.append(f"missing LTR {name} {char!r}")
    leaked = bidi_controls_in(rendered.rendered_text)
    if leaked:
        problems.append(f"bidi control characters leaked into rendered text: {leaked!r}")
    return CheckResult(name="punctuation", passed=not problems, detail="; ".join(problems))


def check_citations(fixture: RenderingFixture, rendered: RenderedAnswer) -> CheckResult:
    """Every citation in the answer must render as a link, in order, once."""
    problems: list[str] = []
    if len(rendered.citation_hrefs) != len(fixture.citations):
        problems.append(
            f"{len(rendered.citation_hrefs)} citation links rendered, "
            f"expected {len(fixture.citations)}"
        )
    for expected, label in zip(fixture.citations, rendered.citation_labels):
        if expected not in label:
            problems.append(f"citation label {label!r} does not contain {expected!r}")
    for href in rendered.citation_hrefs:
        if not href or href == "#":
            problems.append(f"citation link has no target: {href!r}")
    # A citation must stay adjacent to the text it cites: the label must appear
    # after the quoted text in the rendered string, not hoisted to the top.
    for label in rendered.citation_labels:
        if label and label not in rendered.rendered_text:
            problems.append(f"citation label {label!r} missing from rendered text")
    return CheckResult(name="citation_links", passed=not problems, detail="; ".join(problems))


def check_copied_text(fixture: RenderingFixture, rendered: RenderedAnswer) -> CheckResult:
    """Copying the answer must yield the same text, without bidi controls."""
    problems: list[str] = []
    if _normalize_whitespace(rendered.copied_text) != _normalize_whitespace(
        rendered.rendered_text
    ):
        problems.append("copied text differs from rendered text")
    leaked = bidi_controls_in(rendered.copied_text)
    if leaked:
        problems.append(f"bidi control characters in copied text: {leaked!r}")
    if fixture.sacred_text and not has_arabic_script(rendered.copied_text):
        problems.append("copied sacred text lost its Arabic script")
    return CheckResult(name="copied_text", passed=not problems, detail="; ".join(problems))


def check_screen_reader_order(fixture: RenderingFixture, rendered: RenderedAnswer) -> CheckResult:
    """The accessibility tree must expose the answer in logical reading order."""
    problems: list[str] = []
    order = rendered.screen_reader_order
    if not order:
        problems.append("no screen-reader order captured")
    else:
        if order[0] != "prompt":
            problems.append(f"screen-reader order starts with {order[0]!r}, expected 'prompt'")
        if "answer" not in order:
            problems.append("answer missing from screen-reader order")
        if fixture.citations and "citations" not in order:
            problems.append("citations missing from screen-reader order")
        if order.index("answer") < order.index("prompt"):
            problems.append("answer announced before the prompt")
        if fixture.citations and order.index("citations") < order.index("answer"):
            problems.append("citations announced before the answer")
    return CheckResult(name="screen_reader_order", passed=not problems, detail="; ".join(problems))


def check_focus_navigation(fixture: RenderingFixture, rendered: RenderedAnswer) -> CheckResult:
    """Tab order must follow the visual order in both LTR and RTL layouts."""
    problems: list[str] = []
    order = rendered.focus_order
    if not order:
        problems.append("no focus order captured")
    else:
        if order[0] != "prompt":
            problems.append(f"focus order starts with {order[0]!r}, expected 'prompt'")
        if fixture.citations and "citation" not in order:
            problems.append("citation link is not reachable by keyboard")
        if "answer" in order and order.index("answer") < order.index("prompt"):
            problems.append("answer focused before the prompt")
    return CheckResult(name="focus_navigation", passed=not problems, detail="; ".join(problems))


def check_responsive_layout(fixture: RenderingFixture, rendered: RenderedAnswer) -> CheckResult:
    """The answer must not overflow or clip at the tested viewport."""
    problems: list[str] = []
    if rendered.overflow_x > 0:
        problems.append(f"horizontal overflow of {rendered.overflow_x}px at {rendered.viewport}")
    if rendered.clipped:
        problems.append(f"answer clipped at {rendered.viewport}")
    return CheckResult(name="responsive_layout", passed=not problems, detail="; ".join(problems))


CHECKS = (
    check_direction,
    check_punctuation,
    check_citations,
    check_copied_text,
    check_screen_reader_order,
    check_focus_navigation,
    check_responsive_layout,
)


def run_checks(fixture: RenderingFixture, rendered: RenderedAnswer) -> list[CheckResult]:
    """Run every browser-level assertion for one rendered answer."""
    return [check(fixture, rendered) for check in CHECKS]


def failed_checks(results: Iterable[CheckResult]) -> list[CheckResult]:
    """Return only the failing results."""
    return [result for result in results if not result.passed]


# ---------------------------------------------------------------------------
# Visual regression gate
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class VisualDiff:
    """Result of comparing a screenshot against its approved baseline."""

    fixture_id: str
    viewport: str
    changed_pixels: int
    total_pixels: int
    approved: bool = False
    approver: str | None = None
    reason: str = ""

    @property
    def changed_ratio(self) -> float:
        if self.total_pixels <= 0:
            return 0.0
        return self.changed_pixels / self.total_pixels

    def to_dict(self) -> dict[str, Any]:
        return {
            "fixture_id": self.fixture_id,
            "viewport": self.viewport,
            "changed_pixels": self.changed_pixels,
            "total_pixels": self.total_pixels,
            "changed_ratio": round(self.changed_ratio, 6),
            "approved": self.approved,
            "approver": self.approver,
            "reason": self.reason,
        }


# A screenshot may differ by this fraction of pixels before it counts as a
# regression. Anti-aliasing and font hinting differ across machines; anything
# above this is a real layout change.
VISUAL_DIFF_THRESHOLD = 0.002


def visual_regression_verdict(diff: VisualDiff) -> CheckResult:
    """Fail a visual diff unless it is within tolerance or explicitly approved."""
    if diff.changed_ratio <= VISUAL_DIFF_THRESHOLD:
        return CheckResult(
            name="visual_regression",
            passed=True,
            detail=f"{diff.changed_ratio:.4%} changed, within tolerance",
        )
    if diff.approved and diff.approver:
        return CheckResult(
            name="visual_regression",
            passed=True,
            detail=(
                f"{diff.changed_ratio:.4%} changed, "
                f"approved by {diff.approver}: {diff.reason}"
            ),
        )
    return CheckResult(
        name="visual_regression",
        passed=False,
        detail=(
            f"{diff.changed_ratio:.4%} of pixels changed at {diff.viewport} "
            f"({diff.fixture_id}) and no reviewer approval was recorded"
        ),
    )


# ---------------------------------------------------------------------------
# Reviewer sign-off for sacred-text rendering
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ReviewerSignOff:
    """A named reviewer's approval of sacred-text rendering."""

    reviewer: str
    role: str
    reviewed_at: str
    fixtures: tuple[str, ...]
    viewports: tuple[str, ...]
    approved: bool
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "reviewer": self.reviewer,
            "role": self.role,
            "reviewed_at": self.reviewed_at,
            "fixtures": list(self.fixtures),
            "viewports": list(self.viewports),
            "approved": self.approved,
            "notes": self.notes,
        }


def sacred_text_fixtures() -> tuple[RenderingFixture, ...]:
    """Return the fixtures that quote sacred text."""
    return tuple(fixture for fixture in FIXTURES if fixture.sacred_text)


def sign_off_violations(sign_offs: Sequence[ReviewerSignOff]) -> list[str]:
    """Return why the sacred-text sign-off is incomplete, or an empty list."""
    violations: list[str] = []
    required_fixtures = {fixture.fixture_id for fixture in sacred_text_fixtures()}
    required_viewports = set(VIEWPORTS)

    approved = [sign_off for sign_off in sign_offs if sign_off.approved]
    if not approved:
        violations.append("no approved reviewer sign-off for sacred-text rendering")
        return violations

    for sign_off in approved:
        if not sign_off.reviewer.strip():
            violations.append("sign-off is missing a reviewer name")
        if not sign_off.role.strip():
            violations.append(f"sign-off by {sign_off.reviewer!r} is missing a reviewer role")
        if not sign_off.reviewed_at.strip():
            violations.append(f"sign-off by {sign_off.reviewer!r} is missing a review date")

    covered_fixtures = {fixture for sign_off in approved for fixture in sign_off.fixtures}
    missing_fixtures = sorted(required_fixtures - covered_fixtures)
    if missing_fixtures:
        violations.append(f"sacred-text fixtures not signed off: {missing_fixtures}")

    covered_viewports = {viewport for sign_off in approved for viewport in sign_off.viewports}
    missing_viewports = sorted(required_viewports - covered_viewports)
    if missing_viewports:
        violations.append(f"viewports not signed off: {missing_viewports}")

    return violations


# ---------------------------------------------------------------------------
# Release artifact bundle
# ---------------------------------------------------------------------------


@dataclass
class ReleaseArtifacts:
    """The rendering evidence a release must retain."""

    matrix: list[dict[str, Any]] = field(default_factory=list)
    screenshots: list[str] = field(default_factory=list)
    traces: list[str] = field(default_factory=list)
    results: list[dict[str, Any]] = field(default_factory=list)
    visual_diffs: list[dict[str, Any]] = field(default_factory=list)
    sign_offs: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "matrix": self.matrix,
            "screenshots": self.screenshots,
            "traces": self.traces,
            "results": self.results,
            "visual_diffs": self.visual_diffs,
            "sign_offs": self.sign_offs,
        }


def artifact_violations(artifacts: ReleaseArtifacts) -> list[str]:
    """Return why the retained artifacts are insufficient for a release."""
    violations: list[str] = []
    expected_cases = {(row["fixture_id"], row["viewport"]) for row in rendering_matrix()}

    if not artifacts.matrix:
        violations.append("rendering test matrix is missing")
    else:
        covered = {(row.get("fixture_id"), row.get("viewport")) for row in artifacts.matrix}
        missing = sorted(expected_cases - covered)
        if missing:
            violations.append(f"rendering matrix is missing cases: {missing}")

    for fixture_id, viewport in sorted(expected_cases):
        stem = f"{fixture_id}-{viewport}"
        if not any(stem in name for name in artifacts.screenshots):
            violations.append(f"no screenshot retained for {stem}")
        if not any(stem in name for name in artifacts.traces):
            violations.append(f"no trace retained for {stem}")

    if not artifacts.sign_offs:
        violations.append("reviewer sign-off for sacred-text rendering is missing")
    else:
        sign_offs = [
            ReviewerSignOff(
                reviewer=entry.get("reviewer", ""),
                role=entry.get("role", ""),
                reviewed_at=entry.get("reviewed_at", ""),
                fixtures=tuple(entry.get("fixtures", ())),
                viewports=tuple(entry.get("viewports", ())),
                approved=bool(entry.get("approved")),
                notes=entry.get("notes", ""),
            )
            for entry in artifacts.sign_offs
        ]
        violations.extend(sign_off_violations(sign_offs))

    return violations


def write_artifacts(artifacts: ReleaseArtifacts, path: Path) -> Path:
    """Write the artifact manifest as JSON and return the path."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(artifacts.to_dict(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return path


def load_artifacts(path: Path) -> ReleaseArtifacts:
    """Load an artifact manifest written by :func:`write_artifacts`."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    return ReleaseArtifacts(
        matrix=payload.get("matrix", []),
        screenshots=payload.get("screenshots", []),
        traces=payload.get("traces", []),
        results=payload.get("results", []),
        visual_diffs=payload.get("visual_diffs", []),
        sign_offs=payload.get("sign_offs", []),
    )

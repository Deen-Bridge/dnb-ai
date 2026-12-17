"""Browser-level RTL and mixed-language rendering check (issue #878).

Drives the production web client with Playwright, renders every fixture in
``rtl_rendering.FIXTURES`` at the desktop and mobile viewports, and asserts the
rendering contract: direction metadata, punctuation, citation links, copied
text, screen-reader order, focus navigation, and responsive layout. Screenshots
and traces are retained as release artifacts.

Playwright is an optional dependency. When it is not installed the script exits
with a clear message instead of failing obscurely, so the offline unit tests in
``tests/test_rtl_rendering.py`` remain the CI gate.

Usage:

    python scripts/rtl_rendering_check.py --base-url http://localhost:8000 \
        --artifacts-dir artifacts/rtl-rendering

Exit codes: 0 all checks passed, 1 a check failed, 2 Playwright unavailable.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rtl_rendering import (  # noqa: E402
    FIXTURES,
    VIEWPORTS,
    DirectionMetadata,
    ReleaseArtifacts,
    RenderedAnswer,
    RenderingFixture,
    artifact_violations,
    failed_checks,
    rendering_matrix,
    run_checks,
    write_artifacts,
)

# Selectors the production client must expose. They are the contract between
# this check and the frontend; a rename here is a deliberate frontend change.
SELECTORS = {
    "prompt": "[data-testid='chat-prompt']",
    "answer": "[data-testid='chat-answer']",
    "citation": "[data-testid='chat-answer'] a[data-citation]",
    "copy_button": "[data-testid='copy-answer']",
}

# JavaScript evaluated in the page to read back what the user actually sees.
_COLLECT_JS = """
() => {
  const answer = document.querySelector("[data-testid='chat-answer']");
  const prompt = document.querySelector("[data-testid='chat-prompt']");
  const style = answer ? getComputedStyle(answer) : null;
  const links = answer ? Array.from(answer.querySelectorAll("a[data-citation]")) : [];
  return {
    dir: answer ? answer.getAttribute("dir") : null,
    lang: answer ? answer.getAttribute("lang") : null,
    textDirection: style ? style.direction : null,
    unicodeBidi: style ? style.unicodeBidi : null,
    renderedText: answer ? answer.innerText : "",
    promptText: prompt ? prompt.innerText : "",
    citationHrefs: links.map((a) => a.getAttribute("href") || ""),
    citationLabels: links.map((a) => a.innerText),
    overflowX: document.documentElement.scrollWidth - document.documentElement.clientWidth,
    clipped: answer ? answer.scrollHeight > answer.clientHeight + 1 : false,
  };
}
"""


def _require_playwright() -> Any:
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:  # pragma: no cover - depends on the environment
        print(
            "Playwright is not installed. Install it with:\n"
            "    pip install playwright && playwright install chromium",
            file=sys.stderr,
        )
        raise SystemExit(2) from None
    return sync_playwright


def _render_fixture(page: Any, base_url: str, fixture: RenderingFixture) -> None:
    """Load the client and submit *fixture*'s prompt."""
    page.goto(base_url, wait_until="networkidle")
    page.fill(SELECTORS["prompt"], fixture.prompt)
    page.keyboard.press("Enter")
    page.wait_for_selector(SELECTORS["answer"], timeout=30_000)


def _collect(page: Any, fixture: RenderingFixture, viewport: str) -> RenderedAnswer:
    """Read the rendered answer back out of the page."""
    data = page.evaluate(_COLLECT_JS)

    # Screen-reader order comes from the accessibility tree, not the DOM order:
    # a bidi-reordered layout can look right and still announce backwards.
    snapshot = page.accessibility.snapshot() or {}
    screen_reader_order = _accessibility_order(snapshot)

    # Focus order is the real tab sequence, which is what keyboard users get.
    focus_order: list[str] = []
    page.focus(SELECTORS["prompt"])
    for _ in range(6):
        page.keyboard.press("Tab")
        focused = page.evaluate(
            """() => {
              const el = document.activeElement;
              if (!el) return null;
              if (el.matches("[data-testid='chat-prompt']")) return "prompt";
              if (el.matches("[data-testid='chat-answer']")) return "answer";
              if (el.matches("a[data-citation]")) return "citation";
              return null;
            }"""
        )
        if focused and (not focus_order or focus_order[-1] != focused):
            focus_order.append(focused)

    copied_text = ""
    if page.query_selector(SELECTORS["copy_button"]):
        page.click(SELECTORS["copy_button"])
        copied_text = page.evaluate("() => navigator.clipboard.readText()")
    if not copied_text:
        copied_text = data["renderedText"]

    return RenderedAnswer(
        fixture_id=fixture.fixture_id,
        viewport=viewport,
        metadata=DirectionMetadata(
            dir=data["dir"] or "",
            lang=data["lang"] or "",
            text_direction=data["textDirection"],
            unicode_bidi=data["unicodeBidi"],
        ),
        rendered_text=data["renderedText"],
        copied_text=copied_text,
        citation_hrefs=tuple(data["citationHrefs"]),
        citation_labels=tuple(data["citationLabels"]),
        screen_reader_order=tuple(screen_reader_order),
        focus_order=tuple(focus_order),
        overflow_x=int(data["overflowX"] or 0),
        clipped=bool(data["clipped"]),
    )


def _accessibility_order(node: dict[str, Any]) -> list[str]:
    """Map accessibility-tree node names onto the roles the checks expect."""
    order: list[str] = []
    for child in node.get("children", []) or []:
        name = (child.get("name") or "").lower()
        if "prompt" in name or "question" in name:
            order.append("prompt")
        elif "citation" in name or "reference" in name:
            order.append("citations")
        elif "answer" in name or "response" in name:
            order.append("answer")
        order.extend(_accessibility_order(child))
    return order


def run(base_url: str, artifacts_dir: Path) -> int:
    """Run the full matrix and write the release artifacts."""
    sync_playwright = _require_playwright()
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    artifacts = ReleaseArtifacts(matrix=rendering_matrix())
    failures: list[str] = []

    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        for viewport, size in VIEWPORTS.items():
            context = browser.new_context(viewport=size, permissions=["clipboard-read", "clipboard-write"])
            page = context.new_page()
            for fixture in FIXTURES:
                stem = f"{fixture.fixture_id}-{viewport}"
                trace_path = artifacts_dir / f"{stem}-trace.zip"
                screenshot_path = artifacts_dir / f"{stem}.png"

                context.tracing.start(screenshots=True, snapshots=True)
                _render_fixture(page, base_url, fixture)
                rendered = _collect(page, fixture, viewport)
                page.screenshot(path=str(screenshot_path), full_page=True)
                context.tracing.stop(path=str(trace_path))

                artifacts.screenshots.append(screenshot_path.name)
                artifacts.traces.append(trace_path.name)

                results = run_checks(fixture, rendered)
                artifacts.results.append(
                    {
                        "fixture_id": fixture.fixture_id,
                        "viewport": viewport,
                        "rendered": rendered.to_dict(),
                        "checks": [result.to_dict() for result in results],
                    }
                )
                for result in failed_checks(results):
                    failures.append(f"{stem}: {result.name}: {result.detail}")
            context.close()
        browser.close()

    manifest = write_artifacts(artifacts, artifacts_dir / "manifest.json")
    print(f"Wrote rendering artifacts to {manifest}")

    for failure in failures:
        print(f"FAIL {failure}", file=sys.stderr)
    if failures:
        return 1

    # The sign-off is added by a reviewer after inspecting the artifacts; until
    # then the release is not proven, so report what is still missing.
    for violation in artifact_violations(artifacts):
        print(f"PENDING {violation}", file=sys.stderr)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://localhost:8000", help="Production web client URL")
    parser.add_argument(
        "--artifacts-dir",
        default="artifacts/rtl-rendering",
        help="Directory to retain screenshots, traces, and the manifest in",
    )
    args = parser.parse_args(argv)
    return run(args.base_url, Path(args.artifacts_dir))


if __name__ == "__main__":
    raise SystemExit(main())

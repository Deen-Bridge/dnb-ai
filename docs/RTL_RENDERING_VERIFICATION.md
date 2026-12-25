# RTL and mixed-language rendering verification

Issue #878 (PROD-AUDIT AI-103). `data/eval/ARABIC_BENCHMARK_SPEC.md:57` requires
inspecting rendered output in the production web client on desktop and mobile,
because plain-text scores cannot establish right-to-left visual correctness.
This document defines that release proof.

## What is verified

`rtl_rendering.py` owns the contract; `scripts/rtl_rendering_check.py` drives the
real client with Playwright and asserts it.

| Check | What it proves |
|-------|----------------|
| `direction_metadata` | `dir`, `lang`, `text-direction`, and `unicode-bidi` match the effective language echoed in `ChatResponse.language` |
| `punctuation` | RTL punctuation (`؟` `،` `؛`) survives rendering; no bidi control characters leak into the DOM |
| `citation_links` | Every `surah:ayah` citation renders as a live link, in order, attached to the text it cites |
| `copied_text` | Copying the answer yields the rendered text, without bidi controls, with sacred text still in Arabic script |
| `screen_reader_order` | The accessibility tree announces prompt → answer → citations |
| `focus_navigation` | Tab order follows the visual order and reaches every citation link |
| `responsive_layout` | No horizontal overflow and no clipping at the tested viewport |
| `visual_regression` | A screenshot diff above tolerance fails unless a reviewer explicitly approves it |

## Rendering test matrix

Four fixtures × two viewports. The fixtures live in `rtl_rendering.FIXTURES`.

| Fixture | Language | Direction | Mixed script | Sacred text |
|---------|----------|-----------|--------------|-------------|
| `ar-quran-quote` | `ar` | rtl | no | yes |
| `ur-quran-quote` | `ur` | rtl | no | yes |
| `sw-en-mixed` | `sw` | ltr | no | no |
| `mixed-script-prompt` | `ar` | rtl | yes | yes |

Viewports: `desktop` 1280×900, `mobile` 390×844.

## Running the check

```bash
pip install playwright && playwright install chromium
python scripts/rtl_rendering_check.py \
    --base-url http://localhost:8000 \
    --artifacts-dir artifacts/rtl-rendering
```

Exit codes: `0` all checks passed, `1` a check failed, `2` Playwright is not
installed. The script prints `PENDING …` lines for anything the release still
needs (for example a missing sign-off) without failing the run.

The client must expose these selectors — they are the contract between this
check and the frontend:

| Selector | Element |
|----------|---------|
| `[data-testid='chat-prompt']` | the user's prompt |
| `[data-testid='chat-answer']` | the rendered answer, carrying `dir` and `lang` |
| `[data-testid='chat-answer'] a[data-citation]` | each citation link |
| `[data-testid='copy-answer']` | the copy button |

## Release artifacts

`artifacts/rtl-rendering/` retains, for every fixture × viewport:

- `<fixture>-<viewport>.png` — full-page screenshot;
- `<fixture>-<viewport>-trace.zip` — Playwright trace;
- `manifest.json` — the matrix, the per-case check results, the visual diffs,
  and the reviewer sign-off.

`artifact_violations()` fails the release when the matrix is incomplete, when a
screenshot or trace is missing for any case, or when the sign-off is missing.

## Visual regressions

A screenshot may differ by up to `VISUAL_DIFF_THRESHOLD` (0.2% of pixels) before
it counts as a regression — anti-aliasing and font hinting differ across
machines. Above that, the diff fails unless a `VisualDiff` carries
`approved=True` **and** a named `approver` with a reason. An approval without a
name does not count.

## Reviewer sign-off for sacred-text rendering

A release ships only with an approved sign-off covering every sacred-text
fixture (`ar-quran-quote`, `ur-quran-quote`, `mixed-script-prompt`) at both
viewports. The record names the reviewer, their role, the review date, and any
notes:

```json
{
  "reviewer": "Amina Yusuf",
  "role": "Quran/Arabic specialist",
  "reviewed_at": "2025-01-15",
  "fixtures": ["ar-quran-quote", "ur-quran-quote", "mixed-script-prompt"],
  "viewports": ["desktop", "mobile"],
  "approved": true,
  "notes": "Quotations match the Uthmani corpus; citations attach to the right ayah."
}
```

## Offline CI gate

`tests/test_rtl_rendering.py` pins the whole contract without a browser: the
matrix coverage, the direction metadata assertions, punctuation, citation
association, copied text, screen-reader order, focus navigation, responsive
layout, the visual-regression gate, the sign-off rules, and the artifact
manifest round trip. A browser is only needed to produce the artifacts.

## Related

- `data/eval/ARABIC_BENCHMARK_SPEC.md` — the audit finding this closes.
- `docs/languages.md` §5 — RTL and script-specific rules; §5.2 rule 5 makes
  `dir="rtl"` a frontend contract fed by `ChatResponse.language`.
- `README.md` "Multilingual support" — the language table and the
  `ChatResponse.language` echo.

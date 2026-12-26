# A Primer on AI: working rules

Read this first in every session that works on the site.

## What this is

An interactive explainer site that teaches a new graduate student how modern AI systems work, from a single neuron to the alignment problem. It is used one-to-one for self-teaching: no grades, no accounts. Owner: Aydin Mohseni. Public repo. Published at https://aydinmohseni.com/teaching/primer-on-ai/: the deploy workflow of `amohseni/Aydin-Mohseni-Website` copies this repo's `docs/` there on every build of that site (nightly, or run it by hand). This repo's own GitHub Pages copy (amohseni.github.io/AI-Safety-Fundamentals/) is a preview.

## Publishing

Owner's standing instruction (2026-11-20): publish without asking him to do anything on GitHub. After every push to `main` that changes `docs/`, start the website's deploy with `gh workflow run deploy.yml --ref main -R amohseni/Aydin-Mohseni-Website`, wait for the run to succeed, then fetch a changed file from https://aydinmohseni.com/teaching/primer-on-ai/ and confirm the change is in it. Report the result of that check, not only the push. The run named "pages-build-deployment" in that repository is GitHub's own Jekyll build; it fails on every push and does not affect the live site.

## Counting

Owner decision 2026-11-22: anonymous counts with GoatCounter (free for non-commercial use, no cookies), to see how many people use the primer and how. `docs/js/lib/count.js` holds the site code (`SITE`) and the rules: counting happens only on aydinmohseni.com, and not for a browser that sends Do Not Track or Global Privacy Control. The GoatCounter script is vendored at `docs/vendor/goatcounter/count.js` (from arp242/goatcounter, fetched 2026-11-22); only the count goes to GoatCounter. Counted: each page view, and the events `question <id> right|wrong`, `review <id> right|wrong`, `transfer <id> right|wrong`, `task <id> revealed`, `done <page>`, `view all|ai|safety`. Never counted: anything the reader writes. The introduction and page 0.1 tell the reader this; keep that text true if the events change. `tools/test-shell.mjs` tests the events with the requests intercepted. Live since 2026-11-28: the site code is `primer-on-ai` and the owner's dashboard is https://primer-on-ai.goatcounter.com/ (it shows a new visit after a delay of up to a minute). GoatCounter ignores headless browsers, so a visit from a test script returns 200 and is not counted. The owner excludes his own visits by opening any primer page once with `#toggle-goatcounter` at the end of the address.

## Where things are

| Path | What it holds |
| --- | --- |
| `specs/` | The page specifications, one file per page, and `specs/overview.md` (principles, how the site teaches, visual design, fixed terms, core path, build order). The specs are the source of truth for content. |
| `docs/` | The site itself. Static files, no build step. |
| `docs/pages/<id>.html` | One page, e.g. `docs/pages/2-5.html` for page 2.5. |
| `docs/js/page/<id>.js` | That page's tool code. |
| `docs/js/lib/` | Shared components: `mlp.js` (network, datasets), `plane.js` (plane view), `chart.js` (chart kit), `ui.js` (controls). |
| `docs/js/site.js` | Page shell: top line, previous/next, tasks, comprehension questions, self-explanation boxes, progress. |
| `docs/js/pages.js` | Generated list of pages. Run `node tools/build-registry.mjs` after adding a page. |
| `docs/css/tufte.css`, `docs/css/site.css` | Tufte CSS (vendored, font paths edited) and the site layer with color tokens. |
| `tools/` | `check.mjs` (browser check and screenshots), `build-registry.mjs`, `test-*.mjs` (numerical tests behind claims in the text). |

## Tests

Each `tools/test-page-<id>.mjs` recomputes the numbers that page's text quotes, with the page's own code and settings. Every number or behavior the text states must be an assertion, written with the `check(label, ok, got)` pattern of `tools/test-page-6-6.mjs`: the label states the claim as the page states it, and the script ends with `process.exit(fails ? 1 : 0)`. A script that only prints numbers is not a test. Compare a quoted number at the precision the text quotes it, and give a claim such as "about" or "most runs" a stated range. If the text and the code disagree, leave the assertion failing and fix the text or the code; do not loosen the assertion.

Run one script with `node tools/test-page-<id>.mjs`, all of them with `node tools/run-tests.mjs` (about eleven minutes on 2 cores), or all but the slow ones with `node tools/run-tests.mjs --fast` (about four and a half minutes; the slow scripts, those that take over a minute, are listed in `SLOW` in `run-tests.mjs`). The tests need Node 22 and nothing else. GitHub Actions (`.github/workflows/test.yml`) runs the fast set on every push and pull request, and the full set every Monday and when started by hand.

## How a page is built

1. Read the page's spec in `specs/` and the overview sections it depends on.
2. Copy the structure of the reference pages, `docs/pages/2-5.html` and `docs/pages/2-4.html`: title, text with sidenotes for references, the static figure, the tool, the task list, comprehension questions, the self-explanation box, the takeaway.
3. Every task asks for a prediction before the reader can reveal what to notice (`.task` markup is documented in `docs/js/site.js`).
4. Any claim a task or notice makes about what the tool will show must be tested numerically first, as an assertion in the page's test script (see Tests above). If a claim holds only in most runs, say so and give the numbers.
5. Run `node tools/build-registry.mjs`, then `node tools/check.mjs <id>`; look at the desktop and phone screenshots.
6. Have an agent that did not build the page review it against the checklist below before showing it to Aydin.
7. Aydin reviews by section, using the Review column of the planning doc.

## Review checklist

- Accuracy: every claim, number, and formula verified; references real and correctly cited.
- Pedagogy: one idea per page; concrete case before the general statement; prediction before every reveal; the comprehension question tests the page's aim.
- Writing: plain words; no em dashes; no clever hooks or rhetorical contrasts; clear referents; the terms in the Fixed terms table of `specs/overview.md`, used the same way everywhere.
- Design: no chart frames, grids, legends, shadows, or gradients; labels on the lines; one accent color for what the reader manipulates, one second color only when two quantities are compared; works at 375 px; keyboard operable; respects reduced motion; no horizontal overflow.
- Code: no console errors; the tool survives switching any control at any time.

## Conventions

- Design (owner decision 2026-11-20): the design of aydinmohseni.com, with warm paper and a red initial. Computer Modern throughout (`docs/fonts/cmu/`, SIL OFL): CMU Serif for text and headings, CMU Sans Serif for labels, controls, and chart text. Faces are set only through `--font-text`, `--font-label`, and `--font-data`; no page or script names a typeface. Canvas text is drawn after `fontsReady()` from `ui.js` resolves. Ink `#141413` on paper `#fbf8f0`, one red (`--accent`, `#b0122b`) for what the reader manipulates and for the current page, a mineral blue (`--second`, `#1f4e8c`, the same blue as the website's) only when two quantities are compared and for a correct answer. Every page opens with a paragraph of at least three lines of plain text, which takes the red initial. A line break inside a token is shown as ¶ and GPT-2's start token as ‹start›, because Computer Modern has those characters. Notes on a chart describe shading as stronger or weaker, never darker or lighter, so that they hold in the night colors. Night colors follow the website. No rules between blocks. Labels (block names, panel titles, the top line) are small sans capitals.
- Four type sizes: the page title (h1), section headings (h2), `--text` (20.7px) for the text, questions, and formulas, and `--small` (15.5px) for chart text and sidenotes. Controls are 17px; labels are 12.3px capitals. Charts are drawn at their true pixel width so their labels stay at `--small`.
- Three zones at 1240 px and wider: a label rail on the left (`--rail`, 10.2rem) holding the page number, each tool panel's title, and block names; the text column; the margin column. From 1080 to 1239 px there is no rail and block names sit in the margin column.
- Layout grid (decided 2026-11-20; tokens and rules at "Layout grid" in `site.css`). At 1080 px and wider every page has two columns: the text column (`--col`, 40.8rem) and the margin column (`--side`, 18rem), separated by `--gap` (3rem) and centered. The text column holds what is read in order: prose, charts, tables, questions. The margin column holds what is said about it: sidenotes, a tool's controls, and the name of a block (Check, In your own words, Takeaway). A block is as wide as the text column or as both columns (`--wide`); nothing ends at any other edge. In a tool, `.row` puts `.stage` in the text column and `.controls` in the margin column; a stage that needs more room spans both columns and its controls go above it in a row. Two things side by side each take half of `--wide`.
- Two layouts only: two columns at 1080 px and wider, one column below (text at the same measure, centered; sidenotes open on tap). Every breakpoint in the site is `min-width: 1080px` or `max-width: 1079px`. `.tool div.row.wide` puts a stage across both columns with its controls in a row above.
- Vertical space is a whole number of half lines (`--u`, 1rem; a text line is `--line`, 2rem). Be generous: about 8u above a section heading, 4u around a tool and between its panels, 3u between tasks, 4u above each closing block.
- Answers to tasks and checks use the same bordered boxes as controls (owner decision 2026-11-20). A check's options are stacked at the full width of the text column.
- Colors only through the CSS tokens in `site.css` (`--accent`, `--second`, `--ink`, `--quiet`, `--rule`), so light and dark themes both work.
- Libraries are vendored in `docs/vendor/` at fixed versions (D3 7.9.0, KaTeX 0.16.11). No CDNs.
- Reader state lives in `localStorage` under one key through `store` in `site.js`; every access tolerates failure.
- Page files are named by page number with a dash: page 3.4 is `3-4`.

## Status

Built and independently reviewed: all 53 pages (pages 8.6 to 8.9 on 2026-12-26; of the first 50, the last 12, 1.6, 3.2, 3.3, 3.5 to 3.7, 4.1, 4.4, 6.2, 6.3, 6.6, 7.2, on 2026-11-06). Each spec ends with the builder's changes and the reviewer's changes. `node tools/build-registry.mjs` lists what is built.

Pretrained-model pages use precomputed outputs only (never faked), with scripts, model revisions, and seeds in `tools/<page-id>/`. Models: GPT-2 small (3.2, 3.3, 3.5 to 3.7, 6.6), word2vec GoogleNews subset (3.2), Qwen2.5-0.5B (6.2, 6.3, 7.2, shared data in `docs/data/truth/`), Qwen3-0.6B and its base (1.6, 4.4), OLMo 2 1B checkpoints (4.1). Page 6.7 runs live activation patching on the modular-addition model. Page 8.9 uses three fine-tuned copies of that model (`tools/8-9/`, data in `docs/data/8-9/models.json`). Page 6.6 masks profanity and slurs in stored GPT-2 text (`tools/6-6/mask.py`). Owner decisions (2026-11-10): keep that masking; keep "Jerusalem is in Israel" in the truth dataset; leave em dashes and emoji in stored model output as the models wrote them.

Audit of 2026-11-19 (owner decisions the same day): 3.3 joined the core path, now 21 pages. On the contents page the core-path mark is an empty square on a corner, and the circle after a title is empty, half filled, or filled when none, some, or all of the page's comprehension questions have been answered correctly (`pageProgress` in `site.js`, 2026-11-20). A page is done only when every comprehension question on it has been answered correctly; the first answer in a visit counts, and a missed question is asked again on the next visit. The contents page can show the core path alone, and pages link to the previous and next core page. Review blocks (`review()` in `site.js`, questions in the generated `docs/data/checks.json`) bring back earlier questions at the start of each section. `tools/test-shell.mjs` tests all of this in a browser. Corrected text: 2.5 (strict propriety is about expected loss, calibration must be measured), 4.4 (fixed number of steps in sequence, not fixed arithmetic), 8.5 (goal misgeneralization is distinct from mesa-optimization), 8.6 (control safety is an estimate against the red team's attacks).

Transfer questions (2026-11-19): one per section for Sections 1 to 8, in `docs/data/transfer.json`, shown by `transfer()` in `site.js` at the end of the section's last page and of its last core page. Each relies only on the section's core pages and does not count toward done. `specs/pilot.md` is the plan for a pilot with real readers; it has not been run.

Licence (owner decision 2026-11-19): text and figures CC BY 4.0 (`LICENSE-TEXT.md`), code MIT (`LICENSE`).

Skins (2026-11-20): six designs were tried (Tufte, the website, Swiss, Interface, Folio, Two voices); the owner chose the website's, with Folio's paper and initial. The others are in git history at commit 0eef9fc.

References: each sidenote reference links to its source (DOI, arXiv, or the official page), each checked against the record; `tools/check-links.mjs` reports dead links, and `tools/AUDIT-LINKS-FINDINGS.md` lists the references left unlinked and the citations that point at a different edition. `tools/check.mjs` measures sideways scrolling with the sidenotes closed and opened.

Modular addition runs use p = 59, not Nanda et al.'s 113, so training fits on a CPU (`tools/modadd/README.md`).

Sidenote numbers are set by `site.js` (`data-n`), because the Tufte CSS counter showed every note as 1.

Section 8, second half, and the two paths (owner decisions 2026-12-26). Pages 8.6 to 8.9 answer one question: we do not know which strategy a deployed model is following, so what can be guaranteed for every strategy it could be following? Each page states one guarantee and what it rests on: 8.6 Control, 8.7 Hidden capability, 8.8 Debate, 8.9 Auditing (`specs/overview.md` has the table and the list of ideas left out). The single core path became two paths: Understanding AI, 16 pages of Sections 1 to 6, and Understanding AI safety, those and 7.1, 8.1, 8.2, 8.4, 8.5, 8.6, 8.7, 8.8, 24 pages. In the page list `ai` marks the first and `core` the second (`AI` and `CORE` in `tools/build-registry.mjs`). The contents page offers all pages or either path; the choice is stored as the view (`all`, `ai`, `safety`; an old stored `core` is read as `safety`), and each page links to the next page of the chosen path, or of the longer path when none is chosen.

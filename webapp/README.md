# Inkling 2 Mini MoE Routing Explorer

A static web app that shows the routing study of `thinkingmachines/Inkling-2-Mini`. Every number, trace, label and link on screen is read at runtime from the JSON files in `../data/webapp_bundle/`.

## Run

```bash
npm install
npm run dev        # http://localhost:5183
```

```bash
npm run build      # type-check, then write dist/
npm run preview    # serve dist/ on http://localhost:4183
```

`dev` and `build` first copy `../data/webapp_bundle/*.json` into `public/data/` (`scripts/sync-data.mjs`). The copies are not committed.

## Views

| Route | Content |
| --- | --- |
| `#/overview` | Summary strip, 48-visit profile, block position profile, overlap between passes, hub swap at L17 |
| `#/tokens` | Token ribbon and skip-loop inspector for corpus prompts, polysemy pairs and refusal pairs |
| `#/atlas` | 128 experts at each of the 16 anchor visits, with the mixture of experts pane |
| `#/refusal` | Probes, significant experts, causal masking and response diffs |
| `panel=parity` on any route | Router closure, H100 against L4 parity, controls, least favorable read |

View state lives in the URL hash, so any state can be linked, for example `#/atlas?visit=35&expert=53`.

The parity panel reads `nvfp4_vs_eager_bf16_parity` from `parity_and_controls.json`. While the field is `null` the panel shows a queued badge. Once the field holds a report, the block renders with no code change.

## Checks

```bash
npm run typecheck   # tsc, 0 errors expected
npm test            # unit tests for the data and formatting helpers
npm run lint:copy   # banned words, em and en dashes, exclamation marks in interface text
npm run verify      # headless Chrome at 1440x900 and 1280x800, needs a build first
```

`npm run verify` opens every view and the parity panel in the installed Chrome, clicks through the controls, and fails on console errors, failed requests, horizontal overflow, overlapping chart labels, or a displayed value that differs from the bundle. It writes screenshots and `report.json` to `.verify/`. Add `-- --crops` for per-card crops and `-- --only=atlas` to check one view.

## Layout

```text
src/app      shell, header, hash router
src/data     bundle types and loader
src/lib      visit arithmetic, formatting, colours
src/ui       cards, controls, tags, tables
src/charts   visit rail, 48-visit chart, small marks
src/views    one folder per view, plus the parity panel
scripts      data sync, copy lint, browser verification
```

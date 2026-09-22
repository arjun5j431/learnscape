# Error Report — Deep Playground (Custom Dataset Edition)

Full scan of the project (Aug 2026). All findings verified against source.
Severity guide: **Critical** (broken/misleading behavior in the CSV feature),
**High** (training/edge-case failures), **Medium** (performance/robustness),
**Low** (cleanup, pre-existing debt).

**Status: all items fixed.**
`npm run build` verified after every fix.

---

## Round 2 (Aug 2026): all-features CSV training + colorful 2D viz

| # | Fix | What was done |
|---|-----|---------------|
| 22 | Network trains on first 2 columns only | Network now trains on **ALL** CSV columns: `Example2D.features` (normalized [0,1]) attached per point in `preprocessCSV`; `constructInput(x, y, point?)` returns `point.features` in CSV mode (boundary grid = partial dependence: plotted axes vary, rest at `csvFeatureMeans`); `constructInputIds()` returns `f0..fN`; every training/loss/landscape/auto-tune/correlate call site passes the point |
| 23 | No way to pick plotted features | `#csv-axis-x`/`#csv-axis-y` dropdowns (populated from `csvFeatureNames`); `refreshCsvPlotData()` re-derives point x/y from the selected axes; `HeatMap.setAxisLabels()` shows the feature names on the canvas axes; swap-guard keeps the two axes distinct |
| 24 | No problem-type suggestion | `suggestProblemType()` (target distinct-value count, ≤30 → classification) + `#csv-suggestion` box with one-click Apply that switches `state.problem`, regenerates and re-maps labels |
| 25 | Drab gray/orange palette | RdYlBu diverging palette everywhere: `viz.ts` boundary shades, `colorScale` (weights/bias/thumbnails), `#gradient` def, data-legend swatches |
| 26 | CSV crash: `reduceMatrix` on undefined | `updateDecisionBoundary`/`updateSingleNodeBoundary` now fill boundaries for ALL input-layer canvas ids (all `INPUTS` keys in built-in mode — incl. disabled toggles — or all `fN` in CSV mode), fixing "Cannot read properties of undefined (reading 'length')" at load |
| 27 | Label mappers dropped `features` | `mapLabelsToBinary`/`mapLabelsToUnit` preserve `point.features` |
| — | New E2E coverage | `playwrite_test/csv-features.spec.js` (multi-feature training, axis switching, landscape on CSV, suggestion apply) wired into `testMatch` |

---

## Fix Log (most → least critical, sequential)

| # | Fix | What was done |
|---|-----|---------------|
| 1 | Duplicate CSV handlers | Deleted handler B (`addEventListener` block); kept the d3 handler, now the single path: `preprocessCSV` → label mapping → `csvData` → `generateData()` + `reset()` |
| 14 | Dead `uploadedData` | Removed variable and all references (went away with handler B) |
| 2 | No CSV unload | Added **Clear CSV** button (`#clear-csv-button` in `index.html`, wired in `makeGUI`); clicking any built-in dataset thumbnail now auto-clears `csvData` |
| 3 | Corner-plotted CSV | `preprocessCSV` maps normalized [0,1] coords to the canvas range [-6,6] via `toCanvasRange()` (`preprocessing.ts`) — data fully visible, same scale as built-in datasets |
| 4 | Label mismatch | New `mapLabelsToBinary()` (`preprocessing.ts`): largest label → +1, rest → -1; applied in the load handler only when `problem === CLASSIFICATION`; status message notes the remap |
| 5 | Row-width validation | `parseCSV()` now throws `"Invalid CSV row at line N: expected X columns, got Y"` for short rows |
| 6 | NaN loss | `getLoss()` returns 0 for empty sets; `generateData()` clamps `splitIndex` to ≥ 1 |
| 7 | Non-finite values | `convertColumn()` uses `isFinite()` instead of `isNaN()` → `Infinity` cells treated as missing (mean-filled) |
| 8 | URL hash parsing | `safeDecode()` wraps `decodeURIComponent`; `serialize()` now `encodeURIComponent`s names+values; booleans parse strictly (`=== "true"`) |
| 9 | Malformed `networkShape` | Validated after deserialization (integers 1–8, length 1–6, non-empty); falls back to `[4, 2]` |
| 10 | Hover perf | New `updateSingleNodeBoundary()` computes only the hovered node's grid; `mouseleave` no longer recomputes (output boundary kept fresh by `updateUI`) |
| 11 | CSV size limit | `MAX_CSV_FILE_SIZE_BYTES` (5 MB) checked before reading; clear error message |
| 12 | String sliders | `percTrainData` / `noise` / `batchSize` coerced with `+this.value` |
| 13 | Debug log | Removed `console.log("🔥 preprocessCSV CALLED")` |
| 15 | Missing favicon | Removed `<link rel="icon" href="favicon.png">` (asset absent) |
| 16 | Placeholder GA ID | `analytics.js` replaced with a no-op `ga()` stub (keeps `ga()` calls in `playground.ts` working) |
| 17 | Dead `cosX`/`cosY` | Removed from `State.PROPS` (no `INPUTS` entry, no UI) |
| 18 | Tutorial 404 | Removed `initTutorial()` and its call (no `tutorials/` dir exists) |
| 19 | Duplicate parser | Deleted legacy `parseCSV` from `dataset.ts` |
| 20 | Backup drift | Moved `index.backup.html`, `playground.backup.ts`, `preprocessing.backup.ts` to `backup/`; added `backup` to `tsconfig.json` `exclude` (tsify typechecks the whole project) |
| 20b | Backup folder removed | `backup/` deleted — the snapshots remain recoverable from git history (they were tracked in HEAD); removed `backup` from `tsconfig.json` `exclude` |
| 21 | Empty `three-test.ts` | **No action** — intentional WIP marker for the 3D roadmap item; `three` dep unused until implemented |
| 21b | `three-test.ts` removed | Deleted — empty, untracked, unreferenced; the real 3D work lives in `playground.ts` (`renderLossSurface3D`) |

---

## Summary Table

| # | Severity | File:Line | Issue | Status |
|---|----------|-----------|-------|--------|
| 1 | Critical | `src/playground.ts:211`, `:451` | Duplicate CSV load handlers on `#load-csv-button` | ✅ |
| 2 | Critical | `src/playground.ts:1191` | No way to unload CSV; built-in datasets stop working | ✅ |
| 3 | Critical | `src/preprocessing.ts:205` vs `src/playground.ts:157` | CSV points normalized to [0,1] plotted in [-6,6] canvas | ✅ |
| 4 | Critical | `src/preprocessing.ts:209` | Label convention mismatch (±1 vs 0/1) | ✅ |
| 5 | High | `src/preprocessing.ts:142` | No row-width validation; malformed rows silently mean-filled | ✅ |
| 6 | High | `src/playground.ts:950` | Empty trainData → NaN loss, broken line chart | ✅ |
| 7 | High | `src/preprocessing.ts:62` | Non-finite values pass `isNaN` check → NaN features | ✅ |
| 8 | High | `src/state.ts:211` | URL `"0"` parses as `true`; hash not encoded/decoded | ✅ |
| 9 | High | `src/state.ts:216` | Malformed `networkShape` in URL → NaN neurons → crash | ✅ |
| 10 | Medium | `src/playground.ts:906` | Full 100×100 boundary recomputed every step + every hover | ✅ (hover path only) |
| 11 | Medium | `src/playground.ts:211` | No CSV size limit; sync parsing freezes tab | ✅ |
| 12 | Medium | `src/playground.ts:342,372` | Slider values stored as strings | ✅ |
| 13 | Low | `src/preprocessing.ts:124` | Leftover debug `console.log` | ✅ |
| 14 | Low | `src/playground.ts:173,481` | Dead `uploadedData` variable | ✅ |
| 15 | Low | `index.html:18` | `favicon.png` referenced but missing → 404 | ✅ |
| 16 | Low | `analytics.js:5` | Placeholder analytics ID | ✅ |
| 17 | Low | `src/state.ts:125,128` | Dead state props `cosX`/`cosY` | ✅ |
| 18 | Low | `src/playground.ts:1085` | `tutorials/` dir absent → `?tutorial=` 404 | ✅ |
| 19 | Low | `src/dataset.ts:242` | Duplicate legacy `parseCSV` (numeric-only, unused) | ✅ |
| 20 | Low | `*.backup.ts`, `index.backup.html` | Snapshot drift risk | ✅ (moved to `backup/`) |
| 21 | Low | `src/three-test.ts` | Empty, untracked placeholder; `three` dep unused in bundle | ⏸ no action |

---

## Critical

### 1. Duplicate CSV load handlers
**`src/playground.ts:211`** (d3 handler) **and `src/playground.ts:451`** (addEventListener) both bind to `#load-csv-button`. Both fire on every click:
- `preprocessCSV()` runs **twice** per click; `reset()` twice; heatmap re-split twice.
- Handler A sets `csvData` + splits train/test correctly. Handler B sets `uploadedData` only and calls `generateData()`, which ignores `uploadedData` — **if handler A is ever removed, the CSV is silently ignored and the built-in generator's data is trained on instead** (data appears to load, status shows "Loaded N rows").
- Final status text is overwritten by handler B ("Loaded N rows" loses the file name from handler A).

**Fix:** Keep exactly one handler. Prefer the d3 one (line 211) or the addEventListener one (line 451); make the surviving handler assign `csvData`, then call `generateData()` + `reset()`. Delete the other block.

### 2. No way to unload CSV
**`src/playground.ts:1191`** — `generateData()` always prefers `csvData` when non-empty. Once a CSV is loaded:
- Clicking dataset thumbnails, changing noise, or "Regenerate" silently do **nothing** (the built-in dataset is never shown again).
- Only a full page reload restores built-in datasets.

**Fix:** Add a "clear CSV" button that resets `csvData = []`, or make dataset-thumbnail clicks clear `csvData`.

### 3. Normalized CSV data plotted in a corner
**`src/preprocessing.ts:205-206`** normalizes all features to [0, 1], but the heatmap canvas domain is fixed **`[-6, 6]`** (`src/playground.ts:157`). Result: every CSV point renders in the bottom-left corner of the data canvas; the [-6,6] data generator points fill the whole canvas. CSV-based training is visually misleading and hard to read.

**Fix:** When CSV data is loaded, rescale the heatmap `xDomain`/`yDomain` to the data extent (e.g., min/max ± padding) and pass matching domains into `HeatMap`, or rescale CSV x/y to the [-6,6] space.

### 4. Label convention mismatch
**`src/preprocessing.ts:209`** passes raw CSV labels straight to the network, but the rest of the app assumes **±1** labels:
- `colorScale` domain is `[-1, 0, 1]` (`playground.ts:165`) — a 0/1 CSV renders label 0 as gray instead of orange.
- Output activation is TANH for classification (`playground.ts:1067`) — outputs in [-1,1]; a 0/1 target trains via square error but the **discretize threshold is 0** (`playground.ts:170` → `value >= 0 ? 1 : -1`), so a 0/1 network predicts "1" almost everywhere.
- `test.csv` uses ±1 and works; any other convention silently misbehaves.

**Fix:** Normalize/map the label column to ±1 for classification (e.g., map to -1/1 by sign of deviation from mean, or document the requirement and validate on load).

---

## High

### 5. No row-width validation in the active CSV parser
**`src/preprocessing.ts:142`** — `dataRows[rowIndex][columnIndex] || ""` silently treats short rows as missing cells, which then get mean-filled ("Unknown" for categorical). A row with the wrong column count **corrupts data without any error**. The legacy parser (`src/dataset.ts:266-270`) throws on this — the active one should too.

**Fix:** After `parseCSV`, validate every row has `headers.length` cells and throw a clear error (include line number).

### 6. Empty trainData → NaN loss
**`src/playground.ts:950-958`** — `getLoss()` divides by `dataPoints.length`. A small CSV with a low "train data" percentage (e.g., 8 rows @ 10% → `splitIndex = 0`, `playground.ts:1199`) yields an empty `trainData` → `lossTrain = NaN`, UI shows "NaN", the loss chart domain becomes `[NaN, NaN]` and stops rendering, and `oneStep()` trains on nothing.

**Fix:** Guard against empty arrays in `getLoss()` (return 0), and clamp `splitIndex` to at least 1 when data exists.

### 7. Non-finite values pass validation
**`src/preprocessing.ts:62-73`** — `Number("Infinity")` / `Number("-Infinity")` are not `NaN`, so `Infinity` cells are treated as numeric. `normalize()` then computes `Infinity - Infinity = NaN` → NaN features → NaN loss for the whole network.

**Fix:** Reject or replace non-finite values (treat like missing).

### 8. URL hash parsing bugs
**`src/state.ts:211`** — `map[name] === "false" ? false : true`: any value other than the literal `"false"` becomes `true` — e.g. `x=0` in the URL enables x. Also `deserializeState()`/`serialize()` (`state.ts:172, 259`) never `decodeURIComponent`/`encodeURIComponent` — values with `&`, `=`, or spaces corrupt the state round-trip.

**Fix:** Parse booleans strictly (`=== "true"`), and encode/decode hash values.

### 9. Malformed networkShape in URL → crash
**`src/state.ts:216`** — `parseArray(map[name]).map(Number)` accepts garbage; a URL like `networkShape=abc` yields `[NaN]`. `buildNetwork` then creates layers with `NaN` nodes (`nn.ts:218` — `for (let i = 0; i < NaN; ...)` produces an empty layer), and `forwardProp` crashes on `network[last][0]` being `undefined`.

**Fix:** Validate `networkShape` after deserialization (positive integers, sane length ≤ 6, last layer = 1, or fall back to defaults).

---

## Medium

### 10. Decision boundary recomputed wholesale every frame and hover
**`src/playground.ts:906-948`** — `updateDecisionBoundary(network, false)` runs `DENSITY²` (10,000) `forwardProp` calls **on every training step** (`updateUI()` → `playground.ts:967`) and **again on every node hover** (`playground.ts:619, 626`). With large networks this is the dominant cost of the training loop.

**Fix:** Recompute only the hovered node's matrix (the grid is per-node already), and/or debounce hover recomputation.

### 11. No CSV size limit
**`src/playground.ts:224`** — `reader.readAsText(file)` parses any file synchronously (`preprocessing.ts` nested loops are O(rows × columns)). A multi-MB CSV freezes the tab for seconds.

**Fix:** Warn/limit file size (> ~1–2 MB) or parse incrementally.

### 12. Slider values stored as strings
**`src/playground.ts:342, 352, 372`** — `state.percTrainData = this.value` etc. assign the raw `input.value` string into number-typed state. It works only by JS coercion (`"50"/100`), and the URL then serializes a string (`percTrainData=50`). `percTrainData` is declared `Type.NUMBER` in `state.ts:119`.

**Fix:** Coerce with `+this.value` (as `learningRate` already does at `playground.ts:389`).

---

## Low

### 13. Leftover debug log
**`src/preprocessing.ts:124`** — `console.log("🔥 preprocessCSV CALLED")` fires on every CSV load. Remove.

### 14. Dead `uploadedData` variable
**`src/playground.ts:173, 481`** — assigned in the redundant handler B, used only for its length in the status message. Never feeds training. Remove with #1.

### 15. Missing favicon
**`index.html:18`** — `<link rel="icon" href="favicon.png">` but no `favicon.png` exists in the repo → 404 on every load. Add the asset or drop the tag.

### 16. Placeholder analytics ID
**`analytics.js:5`** — `var ANALYTICS_ID = 'Add your own analytics ID here'`; `ga('create', ...)` runs with an invalid ID. Harmless but noisy; either configure a real ID or remove the GA snippet.

### 17. Dead state props `cosX` / `cosY`
**`src/state.ts:125, 128`** — serialized/deserialized but absent from `INPUTS` (`playground.ts:66-74`), so they have no UI and no effect. Remove or wire up actual cos features.

### 18. Tutorial 404
**`src/playground.ts:1085`** — with `?tutorial=foo` in the URL, `d3.html('tutorials/foo.html')` fetches a directory that doesn't exist → thrown error. Dead feature (no `tutorials/` dir). Remove or add tutorials.

### 19. Duplicate legacy CSV parser
**`src/dataset.ts:242-290`** — `parseCSV` (numeric-only, throws on column mismatch) is dead code now that `src/preprocessing.ts` exists. Two parsers invite drift; remove or merge.

### 20. Backup snapshot drift
**`src/*.backup.ts`, `index.backup.html`** — pre-customization snapshots that no longer match the active files. Anyone grepping finds duplicate symbols (e.g., two `preprocessCSV` definitions). Move them out of `src/` (e.g., a `backup/` folder or git history) so they don't confuse tooling and future edits.

### 21. Empty 3D placeholder
**`src/three-test.ts`** — empty and untracked; `three` ^0.128.0 is in `package.json` but never imported, so it is not in the bundle. Fine as a WIP marker; ensure it is either deleted or implemented before finishing the 3D roadmap item.

---

## Fastest Wins (in order)

1. Delete the duplicate CSV handler block (`playground.ts:451-502`) — removes double processing and the silent-ignore trap.
2. Remove `console.log` (`preprocessing.ts:124`).
3. Guard `getLoss` against empty arrays (#6).
4. Strict boolean parsing in `deserializeState` (#8).
5. Coerce slider values with `+` (#12).
6. Add row-width validation to `preprocessCSV` (#5).
7. Add the "clear CSV" affordance (#2).
8. Rescale the heatmap domain for CSV data (#3) — biggest visible UX win.
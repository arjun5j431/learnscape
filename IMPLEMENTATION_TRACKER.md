# Implementation Tracker — LearnScape / Neural Network Loss Landscape Explorer

> Revert point: `baseline-pre-dark-theme` (commit `4698a13`)
> To revert dark-theme changes: `git reset --hard baseline-pre-dark-theme` or `git revert <dark-theme-commit>`
> Baseline commit message: *Checkpoint: pre-LearnScape dark rebrand – baseline with PCA landscape, Hessian spectrum, all-features CSV, server backend*

## Baseline – what was already implemented (commit 4698a13)

Everything below is **preserved** — dark theme and new features are additive only.

| Area | Status at baseline | Where |
|------|-------------------|-------|
| Dataset upload & preprocessing (parse → categorical encode → missing→mean → normalize [0,1] → [-6,6] canvas) | ✅ | `src/preprocessing.ts` |
| Outlier detection (median/MAD z>3) + validation warnings (class balance, constant cols, missing labels) | ✅ | `src/preprocessing.ts:detectOutliers`, `validateData` |
| Train on **ALL** CSV columns (full feature vector), partial-dependence 2D view | ✅ | `src/playground.ts:constructInput`, `csvFeatureMeans` |
| Axis pickers (X/Y feature choice) + problem-type suggestion (distinct-value count) | ✅ | `src/playground.ts:populateCsvAxisControls`, `showCsvSuggestion` |
| Interactive NN viz (architecture editing, layer-wise, real-time weights, loss charts) | ✅ | `src/playground.ts`, `src/viz.ts` |
| Optimizer selection SGD/Momentum/Adam (per-link velocity/m/v, bias-corrected Adam) | ✅ | `src/nn.ts` |
| Hyperparameter auto-tune (lr×batch grid, 150 epochs/trial) | ✅ | `src/playground.ts:autoTune` |
| 2D loss landscape (40×40 grid, PCA of trajectory when available else random orthogonal) | ✅ | `src/losslandscape.ts:sampleLossSurface` |
| 3D loss surface (three r128 MeshBasicMaterial + software fallback, drag/wheel, trajectory on-surface) | ✅ | `src/playground.ts:renderLossSurface3D`, `renderSoftware3D` |
| Flatness (≤1.05×min + 2% range floor), curvature (2nd finite diff u/v), center loss | ✅ | `src/losslandscape.ts:computeMetrics` |
| Gradient flow (mean gradient norm per epoch) | ✅ | `src/playground.ts:oneStep`, `nn.getGradientNorm` |
| Trajectory projection (up to 300 params) | ✅ | `src/playground.ts:trajectoryParams` |
| Generalization gap (train/test loss) | ✅ | `src/playground.ts:getLoss` |
| Full Hessian spectrum (Jacobi, λmax/λmin/λmean, skip if params>400) | ✅ | `src/losslandscape.ts:computeHessianSpectrum` |
| Geometry↔generalization correlation (Pearson r, 6 runs) | ✅ | `src/playground.ts:correlateGeometryGeneralization` |
| Dedicated backend (Node `server/server.js` port 3001, `/api/preview` + `/api/train`, `server/preprocess.js`, `server/train.js`, `server/nn.js`) | ✅ | `server/` + `src/backend.ts` |
| E2E suite (playwrite_test: training, optimizer, CSV, landscape 2D/3D, auto-tune, backend, csv-features) | ✅ | `playwrite_test/` |

## Dark Theme – LearnScape rebrand (post-baseline, this commit)

**Goal:** Replace TensorFlow Playground's light look (#f7f7f7 / #183D4E) with a distinct **LearnScape Dark** identity while keeping every ID/class so tests keep passing.

- Palette: `bg #06080f`, `surface #12141e/#151821`, `card #1a1d2e`, `border #232736`, `text #e4e8f1 / #9aa3b8`, `accent cyan #00e5ff`, `accent violet #7c4dff`, `accent amber #ffb300`, `loss blue #00b4ff / orange #ff6b35`, `success #00e676`
- Header: gradient `06080f → 0f1420`, bottom glow `00e5ff` , LearnScape wordmark
- Top controls: dark surface, cyan focus ring, custom select arrow
- Buttons: `basic-button` cyan outline on hover, `mdl-button--colored` cyan/violet
- Heatmap/3D canvases: dark border, soft outer glow, legend recolored for dark
- Landscape/metrics cards: dark cards with left-accent border per metric
- Article/footer: dark, muted text, violet links
- MDL overrides: slider cyan, checkbox cyan, ripple cyan
- New file: `styles.css` completely re-themed, `index.html` branded header + meta

Revert: `git checkout baseline-pre-dark-theme -- styles.css index.html` or full `git reset --hard baseline-pre-dark-theme`.

## New Features Added Post-Baseline (additive, no breaks)

| Feature | Status | Files | Notes |
|---------|--------|-------|-------|
| **Export Model** – download JSON with weights, biases, feature names, hyperparams | ✅ Done | `index.html` #export-model-button, `src/playground.ts:exportModel` | Uses `nn.getParams` + `state` snapshot, triggers `a[download]` |
| **Feature Importance (Explainable AI)** – weight-magnitude per input | ✅ Done | `src/playground.ts:computeFeatureImportance` + `updateFeatureImportanceUI`, `index.html` #feature-importance / #fi-bars | Sum |weight| from input → hidden, normalized to %; Explain button toggles bars |
| **Model Summary / Reproducibility** – arch, param count, train/test sizes, epoch, loss | ✅ Done | `src/playground.ts:updateModelSummary`, `index.html` #model-summary, `styles.css` #model-summary | For XAI reproducibility; updated via `updateUI()` every step |
| **LearnScape Dark Theme** – complete visual rebrand | ✅ Done | `styles.css` (full rewrite), `index.html` header/title/meta | Distinct from TF Playground light theme; all IDs/classes preserved for E2E |
| *(optional)* Theme toggle light/dark | deferred | — | Dark is default; light remains via `git checkout baseline-pre-dark-theme -- styles.css index.html` |

## How to revert

```bash
# Full revert to pre-dark baseline (keeps history)
git reset --hard baseline-pre-dark-theme

# Or keep history and undo just the rebrand commit
git revert <dark-theme-commit-sha>

# Or restore only visuals, keep new features
git checkout baseline-pre-dark-theme -- styles.css index.html
npm run build
```

## Verification

After any rebrand or feature add:

```bash
npm run build            # must pass (browserify+tsify+uglify)
npm run serve-backend    # serves dist/ + /api on 3001
# then in playwrite_test/: npm test  (rebuild dist first)
```

Baseline `npm run build` verified at `4698a13`. Re-verify after this commit.

## Roadmap – still out of scope (not added)

- CNN / RNN / Transformer / GNN architectures (MLP only)
- True multi-class softmax (current one-vs-rest binary)
- Full Python/PyTorch backend (current hand-rolled JS)

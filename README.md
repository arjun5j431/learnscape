# 🧠 LearnScape — Neural Network Loss Landscape Explorer

> **An original deep learning experimentation workbench for loss geometry, training dynamics & Explainable AI — all in the browser.**
> Upload any CSV, train a transparent hand-rolled MLP, and dissect *why* it generalizes: flat basin %, curvature, Hessian spectrum, gradient flow & geometry → generalization correlation. Dark, analytics-first interface.

[![Build](https://img.shields.io/badge/build-passing-00e676?style=flat-square)](#-quick-start)
[![TypeScript](https://img.shields.io/badge/TypeScript-2.9-3178c6?style=flat-square)](#-technology-stack)
[![d3](https://img.shields.io/badge/d3-v3-f9a825?style=flat-square)](#-technology-stack)
[![Three.js](https://img.shields.io/badge/Three.js-r128-7c4dff?style=flat-square)](#-technology-stack)
[![License](https://img.shields.io/badge/license-Apache%202.0-00e5ff?style=flat-square)](#-license)

---

## 📑 Table of Contents

- [Why LearnScape](#-why-learnscape)
- [Key Features](#-key-features)
- [Live Interface](#-live-interface)
- [Technology Stack](#-technology-stack)
- [Architecture](#-architecture)
- [Project Structure](#-project-structure)
- [Quick Start](#-quick-start)
- [Development Workflow](#-development-workflow)
- [CSV Format & Preprocessing](#-csv-format--preprocessing)
- [Training & Hyperparameters](#-training--hyperparameters)
- [Loss Landscape Deep Dive](#-loss-landscape-deep-dive)
- [Explainable AI & Reproducibility](#-explainable-ai--reproducibility)
- [Backend API (Dedicated Node Server)](#-backend-api-dedicated-node-server)
- [UI Guide](#-ui-guide)
- [Testing](#-testing)
- [Performance & Limits](#-performance--limits)
- [Roadmap](#-roadmap)
- [Troubleshooting](#-troubleshooting)
- [License & Credits](#-license--credits)

---

## 🌌 Why LearnScape

Most neural network tools report only *accuracy* and *loss*. LearnScape asks **why** some models generalize while others memorize:

- **Geometry matters** — flat minima, curvature and Hessian sharpness predict generalization far better than final loss alone.
- **Transparency matters** — every neuron, weight, forward/backward pass is hand-rolled JS (`src/nn.ts:21`), nothing hidden behind a framework.
- **Your data matters** — not toy datasets. Upload any CSV (mixed numeric/categorical, missing values) and train on **all** columns with a partial-dependence 2D view.

Built for **research**, **teaching** and **major-project demos** — dark workbench, reproducible runs, exportable models, and publication-ready metrics.

---

## ✨ Key Features

| Area | What you get |
|------|--------------|
| **Data** | 6 built-in generators (circle, XOR, gauss, spiral, plane, multi-gauss) + **any CSV** via `#csv-file`. Full pipeline: parse → categorical encode (first-seen) → missing → column-mean → normalize `[0,1]` → canvas `[-6,6]`. Outlier detection (median/MAD `|z|>3`) + validation warnings (class imbalance, constant columns, missing labels) in the status line. |
| **Network** | Add/remove hidden layers, resize neurons (+/−), activations ReLU/Tanh/Sigmoid/Linear, regularization None/L1/L2, batch size, learning rate, **optimizers SGD / Momentum / Adam** (bias-corrected, per-link `velocity/m/v`). |
| **Training** | Play / pause / step, seeded RNG for reproducibility, train/test split slider, noise slider, live `train/test loss` curves (`src/viz.ts:AppendingLineChart`), decision-boundary heatmap (`HeatMap`), per-neuron activation, weight/bias hover inspection. |
| **Loss Landscape** | **2D grid** 40×40 along two orthogonal weight directions (PCA of training trajectory when available, else random) centered on trained weights. **3D surface** via Three.js r128 `MeshBasicMaterial` vertex colors + software fallback (drag-rotate, wheel-zoom, hover loss readout). Metrics: center loss, grid-min, **flat basin %**, **curvature u/v** (2nd finite diff), **gradient norm**, generalization gap, trajectory overlay. |
| **Hessian & Correlation** | Full Hessian via central finite differences of the gradient (`ε=1e-4·(1+mean|θ|)`, symmetrized) → **Jacobi eigendecomposition** (ascending). Reports `λmax` (sharpness), `λmin`, `λmean`; skipped if `params>400`. **“Analyze geometry ↔ generalization”** retrains 6 configs (lr × batch) and reports Pearson `r` between `λmax` and gap. |
| **Auto-Tuning** | Silent grid search `lr {0.003,0.01,0.03} × batch {5,10,20}` · 150 epochs/trial, best applied via `reset()`. |
| **All-Features Training** | CSV: **one input per column** (`f0..fN`). The 2D heatmap is a partial-dependence view: plotted `X/Y` features vary, others fixed at column mean (`csvFeatureMeans`). Axis pickers `#csv-axis-x / #csv-axis-y` + problem-type suggestion (`suggestProblemType()`: ≤30 distinct → classification). |
| **Explainable AI** | **Feature Importance** (`Explain` button): summed `|weight|` from each input → first hidden layer, normalized to %. **Export Model**: downloads JSON with architecture, hyper-params, seed, feature names, all weights/biases, loss. **Model Summary** live line: `arch → params → train/test → epoch → loss`. |
| **Backend** | Zero-dependency Node server `server/server.js:1` on `3001` (serves `dist/` + `/api`). Handles **all-columns** CSV, categorical encoding, regression, full metrics (accuracy/precision/recall/F1 or MSE/RMSE/MAE/R²), loss curves, predictions. Panel `src/backend.ts:1` talks to it via `fetch`/`XHR`. |
| **Dark Workbench** | Deep-space `bg #070a14`, charcoal surfaces, neon cyan `#00e5ff` + violet `#7c4dff` accents, glass controls, glowing heatmap/3D canvases. Distinct analytics vibe, all original IDs/classes preserved. |

---

## 🖥️ Live Interface

```
Header:  LearnScape — Neural Network Loss Landscape Explorer · Tinker · Visualize · Explain
Top bar: Epoch | Learning rate | Activation | Regularization | Rate | Optimizer | Problem type
Main:    [Data: thumbnails + CSV + Explain/Export]  [Features: X,X²,Y²,... + network SVG]  [Hidden: +/− layers]  [Output: metrics + heatmap + legend]
Panels:  Loss Landscape Analysis (guide + 2D/3D + stats)  ·  Server Training (backend, all columns)
Article: What is LearnScape · Reading visualizations · Explainable AI · Technology · Credits
```

- **Hover** any weight (thick invisible hit-area) or bias to edit its value.
- **Drag** 3D surface to rotate, **wheel** to zoom, **hover** to read loss; software fallback renders identically when WebGL is disabled.
- **URL hash** serializes `state` (learning rate, activation, `networkShape`, etc.) — share the link, classroom `hide-controls` (`AGENTS.md:39`).

---

## 🧰 Technology Stack

| Layer | Tech | Version | Role |
|-------|------|---------|------|
| Language | TypeScript | 2.9 (via `tsify`) | All `src/*.ts` — old syntax (no `?.`, `unknown`, `Number.isInteger`) |
| Bundler | browserify + tsify + uglify-js 3 | 4 / 3.19 | `src/playground.ts` → `dist/bundle.js` (uglify 3 required for Three.js ES6 classes) |
| Viz 2D | d3 | 3.5 | DOM, SVG, heatmap, line chart (`src/viz.ts`) |
| Viz 3D | three | 0.128.0 | `MeshBasicMaterial` vertex colors (`src/three.d.ts` ambient) |
| UI | Material Design Lite | 1.3 | Sliders, buttons, checkboxes |
| RNG | seedrandom | 2.4 | Seeded dataset generation |
| Tooling | concat, copyfiles, rimraf, serve, watchify, concurrently | — | `dist/` assembly + dev server |

No Python / PyTorch / React in the bundle — everything is hand-rolled JS for teaching. The “Python, PyTorch, React, Scikit-learn” vision stack lives in the dedicated backend docs, the legacy toolchain above is the actual code.

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────────────────┐
│                           BROWSER (dist/)                               │
│  index.html ── bundle.css (MDL + styles.css)                            │
│    │          └ lib.js (material.min.js + seedrandom.min.js)            │
│    └─► bundle.js ───────────────────────────────────────────────────────┤
│         │                                                               │
│         ▼                                                               │
│  ┌────────────────────── UI LAYER ────────────────────────┐             │
│  │ src/playground.ts (entry)                             │             │
│  │  makeGUI()  ·  drawNetwork()  ·  updateDecisionBoundary()            │
│  │  oneStep()  ·  generateData() ·  constructInput()    │             │
│  │  computeLandscape() · renderLossSurface3D() · autoTune()             │
│  │  exportModel() · computeFeatureImportance()            │             │
│  └──────────┬──────────────────────────┬──────────────────┘             │
│             │                          │                                │
│             ▼                          ▼                                │
│  ┌──────────────────┐     ┌─────────────────────────┐                   │
│  │   STATE LAYER    │     │       DATA LAYER        │                   │
│  │ src/state.ts     │     │ src/dataset.ts (6 gen)  │                   │
│  │ registries: act/ │     │ src/preprocessing.ts    │                   │
│  │  reg/opt/dataset │     │  parse → encode → fill  │                   │
│  │ Problem enum     │     │  → normalize → outlier  │                   │
│  └──────────┬───────┘     └─────────────┬───────────┘                   │
│             │                           │                               │
│             ▼                           ▼                               │
│  ┌──────────────────────────────────────────────────────────────┐       │
│  │                    NN ENGINE  (pure JS)                     │       │
│  │ src/nn.ts  Node[][]  Link {weight, m, v, velocity}          │       │
│  │  buildNetwork() → forwardProp() → backProp() → updateWeights()      │
│  │  getParams()/setParams() · getGradientNorm() · Optimizers   │       │
│  └──────────┬──────────────────────────┬───────────────────────┘       │
│             │                          │                               │
│             ▼                          ▼                               │
│  ┌──────────────────┐     ┌──────────────────────────────┐             │
│  │  VIZ COMPONENTS  │     │  LOSS LANDSCAPE ENGINE       │             │
│  │ src/viz.ts       │     │ src/losslandscape.ts         │             │
│  │  HeatMap · reduceMatrix            sampleLossSurface() 40×40         │
│  │  AppendingLineChart                trajectory PCA + Hessian/Jacobi   │
│  │                                3D: three r128                  │
│  └──────────────────┘     └──────────────────────────────┘             │
│                                                                         │
│  ┌──────────────────────────────────────────────────────────┐            │
│  │  BACKEND (Node, port 3001)  server/server.js            │            │
│  │  POST /api/preview → column stats/outliers/warnings     │            │
│  │  POST /api/train   → preprocess all columns → train     │            │
│  │  GET  /api/health  → liveness                           │            │
│  └──────────────────────────────────────────────────────────┘            │
└─────────────────────────────────────────────────────────────────────────┘
```

### The training loop — `oneStep()` (`src/playground.ts:1311`)

```
oneStep():
  iter++
  for each trainData point:
    input = constructInput(x,y,point) // all-features when CSV mode
    nn.forwardProp(network, input)
    nn.backProp(network, label, SQUARE)
    gradNorm += getGradientNorm(network)
    every batchSize: optimizerStep++; updateWeights(network, lr, regRate, optimizer, t)
  gradientNorm = mean(gradNorm)
  trajectoryParams.push(getParams(network)) // capped 300
  lossTrain = getLoss(network, trainData)
  lossTest  = getLoss(network, testData)
  updateUI() → heatmap, line chart, weights, summary
```

---

## 📂 Project Structure

```
learnscape/
├── index.html              # UI skeleton — header, top controls, main columns, landscape, backend, article, footer
├── styles.css              # LearnScape dark theme (→ dist/bundle.css)
├── src/
│   ├── playground.ts       # ★ ENTRY — GUI, data, training, landscape, backend wiring, export/explain
│   ├── nn.ts               # ★ MLP engine — Node/Link, forward/backprop, SGD/Momentum/Adam, get/setParams
│   ├── dataset.ts          # Built-in generators (circle, XOR, gauss, spiral, plane, reg-gauss) + shuffle
│   ├── preprocessing.ts    # ★ CSV pipeline — parse → encode → fill → normalize → outlier → validate
│   ├── losslandscape.ts    # ★ Surface sampler, metrics, Hessian (Jacobi), trajectory PCA
│   ├── state.ts            # Global UI state, registries, URL hash encode/decode + networkShape validation
│   ├── viz.ts              # HeatMap + AppendingLineChart (d3 v3)
│   ├── backend.ts          # Frontend for server/server.js (preview/train, loss curve, predictions)
│   ├── three.d.ts          # Ambient declare module "three"
│   └── seedrandom.d.ts     # Ambient types
├── server/
│   ├── server.js           # Zero-dep HTTP server — serves dist/ + /api (preview/train/health)
│   ├── preprocess.js       # Server-side CSV preprocess (mirrors preprocessing.ts, all-columns)
│   ├── train.js            # Server-side trainer — same nn.js, metrics, loss curves
│   └── nn.js               # Compiled nn.ts (via `npm run build:server-nn`, CommonJS)
├── playwrite_test/         # Isolated Playwright E2E (pinned 1.44, chromium) — training, CSV, landscape, backend
├── Test_Data/              # housing.csv (20,640 rows) etc. for backend demo
├── test.csv                # 8-row sample for quick upload test
├── dist/                   # Build output (gitignored) — bundle.js, bundle.css, lib.js, index.html
├── Docs/                   # Vision + audit docs
├── IMPLEMENTATION_TRACKER.md # Baseline vs dark+features, revert instructions
└── AGENTS.md               # Agent working notes (commands, architecture, gotchas)
```

Key functions in `src/playground.ts`:

| Function | What it does |
|----------|--------------|
| `makeGUI()` | Wires every control, CSV upload, axis pickers, landscape/backend buttons, Export/Explain |
| `oneStep()` | One epoch — forward/backprop/update (optimizer-aware) + trajectory + gradient norm |
| `generateData()` | Picks built-in generator or `csvData` (shuffles, splits by `percTrainData`) |
| `constructInput(x,y,point?)` | Builds input vector — toggles in built-in mode, full `features` in CSV mode |
| `constructInputIds()` | Returns `["x","y",...]` or `["f0","f1",...]` for CSV |
| `computeLandscape()` | Samples 40×40 surface + Hessian spectrum + renders 2D/3D + stats |
| `correlateGeometryGeneralization()` | 6 throw-away nets → Pearson `r` (`λmax` vs gap) |
| `autoTune()` | `lr × batch` grid search (150 epochs/trial) |
| `exportModel()` | JSON download — arch, hyper-params, seed, feature names, weights/biases, loss |
| `computeFeatureImportance()` | `Σ|weight|` per input → normalized % |
| `updateModelSummary()` | Live `arch → params → train/test → epoch → loss` |
| `reset()` | Rebuilds network from `state`, resets optimizer & landscape |

---

## 🚀 Quick Start

### Requirements

- **Node.js ≥ 18 + npm** (any modern LTS)
- Modern browser (canvas + SVG + WebGL for 3D; software fallback works without WebGL)

### One-time setup

```bash
npm i
```

### Production build (must pass)

```bash
npm run build
# prep        → concat MDL + seedrandom → dist/lib.js
# build-js    → browserify src/playground.ts -p [tsify] | uglifyjs -c → dist/bundle.js
# build:server-nn → tsc src/nn.ts --outDir server --module commonjs --target es5
# build-css   → concat MDL + styles.css → dist/bundle.css
# build-html  → copyfiles index.html → dist/
```

### Serve

```bash
# Static only (run build first)
npm run serve
# → http://localhost:3000 (via `npx serve dist/`)

# Dev: server + auto-rebuild on change
npm run serve-watch

# Dedicated backend (serves dist + /api on 3001)
npm run serve-backend
# → http://localhost:3001  (frontend auto-targets it from any other port)
```

> `npm run serve` serves a stale `dist/` — always `npm run build` after editing `src/`, `styles.css` or `index.html` (or use `serve-watch`).

The app is currently running at **http://localhost:8765/** after the last build (if you left `serve` running). Stop with `pkill -f "serve dist"`.

---

## 🔄 CSV Format & Preprocessing

### Format

```
feature1,feature2,feature3,label   ← header required
10,red,1.2,1
15,blue,0.9,0
```

| Rule | Detail |
|------|--------|
| Header | Required — names become `featureNames` / `labelName` |
| Minimum | 3 columns: 2 features + 1 label |
| X/Y plot | **Any two columns** can be plotted — pick with `X/Y axis` dropdowns (auto-scaled to fill canvas) |
| Label | **Last column** is the target. Classification → auto-mapped to `-1 / +1` (largest value → +1). Regression → normalized to `[0,1]` for training. |
| Numeric | Passed through, then min-max normalized to `[0,1]` |
| Categorical | Integer-encoded `0,1,2…` in first-seen order (`red→0`) |
| Missing | Numeric → column mean, categorical → `"Unknown"` (with warning) |
| Row width | Every row must have same column count as header, else `Invalid CSV row at line N` |
| Size limit | 5 MB (`MAX_CSV_FILE_SIZE_BYTES` in `playground.ts`) |
| Problem suggestion | After load, box proposes **Classification** vs **Regression** (distinct target count, threshold 30) — one-click Apply switches `state.problem` and re-maps labels |
| Clear | `Clear CSV` button or clicking any built-in dataset thumbnail clears `csvData` |
| Sample | `test.csv` in repo root (8 rows) |

> **All columns train** — one input node per CSV column (`f0..fN`). The 2D heatmap is a partial-dependence view: plotted `X/Y` vary, the rest are fixed at `csvFeatureMeans` (`src/playground.ts:1202`). `Example2D.features` is preserved through `mapLabelsToBinary/Unit`.

### Pipeline (`src/preprocessing.ts:388`)

```
CSV text
  → parseCSV()            validates row widths
  → convertColumn()       numeric? keep : categorical encode, Infinity→NaN, missing→mean/"Unknown"
  → normalize()           per-column min-max → [0,1]
  → features[][]          row-oriented, all feature columns
  → toCanvasRange()       [0,1] → [-6,6] for X/Y plot
  → detectOutliers()      robust median/MAD |z|>3 per numeric column
  → validateData()        missing labels, class imbalance (ratio ≥2), constant columns
  → PreprocessedData {data, features, featureNames, labels, labelName, outliers, warnings}
          │
          ▼
  status line: "Loaded N samples ... Labels mapped ... N outliers flagged. Warnings: ..."
  + data legend, axis pickers, heatmap
```

Frontend (`index.html:#csv-file` → `preprocessCSV` → label mapping → `csvData` → `generateData()` → `trainData/testData` split by `percTrainData`).

Backend (`server/preprocess.js`) mirrors the same steps but lets you pick the target column arbitrarily and keeps all columns as inputs.

---

## 🎛️ Training & Hyperparameters

| Control | ID | Range | Notes |
|---------|----|-------|-------|
| Epoch | `#iter-number` | read-only | Zero-padded, comma-grouped |
| Learning rate | `#learningRate` | `0.00001 … 10` | Serialized in URL hash |
| Activation | `#activations` | ReLU/Tanh/Sigmoid/Linear | Output: Tanh (classification) / Linear (regression) |
| Regularization | `#regularizations` / `#regularRate` | None/L1/L2, `0 … 10` | `RegularizationFunction.L1/L2` in `nn.ts` |
| Optimizer | `#optimizer` | SGD / Momentum (`decay 0.9`) / Adam (`β1 0.9, β2 0.999, ε 1e-8`, bias-corrected) | `nn.Optimizers`, per-link `velocity/m/v` |
| Problem | `#problem` | classification / regression | Switch re-maps labels, toggles `discretize`, recolors heatmap via `setColorDomain()` |
| Train % | `#percTrainData` | `10 … 90` | `generateData()` enforces `splitIndex ≥1` to avoid NaN loss |
| Noise | `#noise` | `0 … 50` | Only for built-in generators |
| Batch size | `#batchSize` | `1 … 30` (frontend), any on backend | Coerced with `+this.value` |
| Hidden layers | `#add-layers` / `#remove-layers` / `±` per layer | 1–6 layers, 1–8 neurons each | `state.networkShape` validated (ints 1–8) |
| Datasets | `canvas[data-dataset]` / `data-regDataset` | circle, XOR, gauss, spiral, plane, reg-gauss | Seeded via `Math.seedrandom(state.seed)` |

**Play/Pause/Step/Reset** (`Player` class, `d3.timer`) — `reset()` rebuilds `network = buildNetwork([numInputs].concat(shape).concat([1]), activation, outputActivation, regularization, inputIds)` and clears trajectory/landscape.

---

## ⛰️ Loss Landscape Deep Dive

> **Core research contribution** — why does the optimizer find one minimum vs another, and does flatness predict generalization?

### How it works

1. **Center** = your trained weights `θ = getParams(network)`.
2. **Directions** `u, v` — first two principal components of the training trajectory (covariance Jacobi, `src/losslandscape.ts:96`) when the path moved (`variance >1e-12`); otherwise two random orthogonal directions.
3. **Grid** `40×40` (default `DEFAULT_GRID_SIZE`) spanning `radius = max(0.5, 1.25·span)` (PCA mode, `span` = max trajectory projection) or `max(0.5, 4·mean|θ|)` (random).
4. **Sampling** `grid[i][j] = computeLoss(θ + α·u + β·v)` over `evalData = data.slice(0,300)` (MSE). `trajectoryLoss` recorded per epoch for on-surface 3D overlay.
5. **Rendering** — 2D canvas `ImageData` scaled + trajectory polyline + min ring; 3D `BufferGeometry` `MeshBasicMaterial` vertex colors (or software canvas painter’s algorithm when WebGL unavailable). Drag-rotate, wheel-zoom, hover loss readout.

### Metrics (`src/losslandscape.ts:319`)

| Metric | Meaning |
|--------|---------|
| `centerLoss` | MSE at `θ` |
| `minLoss` | Lowest grid loss |
| `flatness` | Fraction of grid ≤ `flatThreshold` (`max(1.05·minLoss, minLoss+0.02·range)`) |
| `flatThreshold` | The band used above |
| `curvatureU / curvatureV` | `2nd finite difference` of loss along `u/v` at `θ` (`δ = radius/20`) |
| `gradientNorm` | Mean `√(Σ grad²)` per epoch (via `getGradientNorm()`) |
| `generalization gap` | `lossTest − lossTrain` |
| `trajectory` | `[[α,β],...]` projected path |

Verdict badge & insight (`updateLandscapeInsight()`): `Overfitting / Solved - robust / Solved / Still improving` based on `centerLoss`, `flatness`, `gap`, distance of trajectory end to grid min.

### Hessian Spectrum (`computeHessianSpectrum()`)

- Builds full `H[i][j] = (g_i(θ+εe_j) − g_i(θ−εe_j)) / 2ε`, `ε = 1e-4·(1+mean|θ|)`, symmetrized.
- `H ≤ 400` params else `null`.
- **Jacobi eigendecomposition** (`src/losslandscape.ts:510`, 50 sweeps, `1e-12` off-diagonal threshold) → sorted `eigenvalues`, `λmax` (sharpness), `λmin`, `λmean = trace/dim`.
- Displayed as three stat cards + insight (flat vs sharp minimum).

### Geometry ↔ Generalization

`correlateGeometryGeneralization()` (`playground.ts:2538`): 6 throw-away nets (`lr {0.003,0.01,0.03} × batch {5,20}`, 150 epochs) → per run `λmax` + `gap` → Pearson `r` (`src/playground.ts:2635`). Message explains `r < −0.3` (sharper generalizes worse — Keskar et al.), `r > 0.3`, or near zero.

### Controls

- **Compute loss landscape** (`#compute-landscape-button`) — async `setTimeout 30ms` to paint status.
- **Auto-tune** (`#auto-tune-button`) — same grid, applies best `lr/batch` to `state` + `reset()`.
- **Analyze geometry ↔ generalization** (`#correlate-button`) — reports `r` over `n` runs.

---

## 🔍 Explainable AI & Reproducibility

| Feature | Where | How |
|---------|-------|-----|
| **Feature Importance** | `#feature-importance-button` → `#feature-importance` (`styles.css:737`) | `computeFeatureImportance()` (`playground.ts:2713`) — `Σ |weight|` from each input node’s `outputs` → first hidden layer, normalized to `%`, sorted descending. Bars with violet→cyan gradient. Toggle to show/hide. |
| **Export Model** | `#export-model-button` | `exportModel()` (`playground.ts:2672`) — captures `getParams(network)`, `state` (activation, optimizer, rates, `networkShape`, `inputIds`), `csvFeatureNames/labelName`, `train/test` sizes, `lossTrain/lossTest`, `seed`, `iter`. Creates `Blob` JSON → `a[download]="learnscape-model-{iter}.json"` |
| **Model Summary** | `#model-summary` (`styles.css:1934`) | `updateModelSummary()` (`playground.ts:2781`) — called from `updateUI()` every step: `arch (e.g. 4→6→3→1) →  params → train/test → epoch → loss` |
| **Reproducibility** | `state.seed` (`state.ts:170`) | Seeded `Math.seedrandom(seed)` for dataset generation; URL hash serializes full `state` (share the link). `hide-controls` lets you freeze visible controls for classroom demos. |

Use **Export** before `Reset` — a new network invalidates params and landscape (`playground.ts:1356`).

---

## 🔌 Backend API (Dedicated Node Server)

> For real datasets (all columns, categorical, regression) that don’t fit the 2D canvas.

**Run:** `npm run serve-backend` → `http://127.0.0.1:3001` (or `PORT=4000 npm run serve-backend`). Serves `dist/` statically + API. Frontend on another port auto-targets `http://localhost:3001` (`src/backend.ts:22`).

| Endpoint | Method | Body / Query | Response |
|----------|--------|--------------|----------|
| `/api/health` | GET | — | `{ok:true, service:"learnscape-backend"}` |
| `/api/preview` | POST JSON | `{csv: string, targetColumn?: string}` | `{ok, rows, headers, columns: {name,type,distinct,missing,min,max,mean}[], outliers, warnings, preview, featureNames, suggestedProblem, suggestedProblemKind, suggestedClassCount, suggestedReason}` — `guessProblem()` (`server.js:214`, threshold `30` distinct) |
| `/api/train` | POST JSON | `{csv, targetColumn, problem: "classification"\|"regression", hiddenLayers: number[]\|string, activation, optimizer, learningRate, batchSize, epochs, trainRatio, regularizationRate?, featureColumns?}` | `{ok, rows, labelName, labelClassNames, featureNames, columns, outliers, warnings: [..., report.warnings], training: {shape, activation, optimizer, learningRate, batchSize, epochsTrained, trainSize, testSize, trainingTimeMs, finalTrainLoss, finalTestLoss, lossTrain: number[], lossTest: number[], metrics: {accuracy,precision,recall,F1 | mse,rmse,mae,r2, confusion}, predictions: {index,actual,predicted}[]}}` |

Limits: `MAX_BODY_BYTES 30 MB` (`server.js:31`), `MAX_HESSIAN_PARAMS 400`.

Frontend panel (`#server-training-panel`): file input `#server-csv-file` → `Load CSV` (`#server-load-csv`) → preview (column table, warnings, suggestion) → config (`#server-target-column`, `#server-problem`, `#server-layers`, `#server-activation`, `#server-optimizer`, `#server-lr`, `#server-batch`, `#server-epochs`, `#server-train-ratio`) → `Train on server` (`#server-train-button`) → metrics chips, loss curve (`d3 v3` line), predictions table.

---

## 🎨 UI Guide

### Colors (dark workbench)

- **Page:** `bg #070a14` + radial gradients (violet/cyan/green) — `styles.css:7`
- **Header:** gradient `06080f → 0e1420 → 101a2e`, bottom cyan glow, wordmark `Learn` (white) + `Scape` (cyan, glow)
- **Controls:** charcoal `surface #111422`, cyan focus rings, violet FAB
- **Heatmap:** `RdYlBu` (`#d7191c → #f7f7f7 → #2c7bb6` via `viz.ts` + `#gradient`) + dark canvas `#0a0d1a`, `colorScale` domain `[-1,0,1]` (classification) or label range (regression, `generateData():heatMap.setColorDomain`)
- **Loss legend:** `loss-gradient` `#0877bd → #e8eaeb → #f59322`, `legend-min/max` populated from grid
- **Stats:** charcoal cards, cyan/violet left-acents, hover glow

### Reading the heatmap

- **Dots** — data points (train = filled, test = outline). Color = label; size = fixed.
- **Background** — network prediction; intensity = confidence; `discretize` thresholds classification at `0` (disabled in regression, `updateDiscretizeControl():2808`).
- **Lines** — `linkWidthScale` `0–5 → 1–10`, color `colorScale(weight)`.
- **Single-neuron view** — hover a neuron’s small canvas → `updateSingleNodeBoundary()` recomputes only that node’s grid (perf win).
- **Legend** (`#data-legend`): `Inside/Outside circle`, `Same/Opposite signs`, `Top-right/Bottom-left blob`, `First/Second arm` (built-in) or `class max` vs `any other` (CSV), or `Low → High` (regression).

---

## 🧪 Testing

### Browser-free smoke

```bash
npx tsc src/preprocessing.ts src/losslandscape.ts src/nn.ts src/dataset.ts --outDir /tmp/x --module commonjs
NODE_PATH=/tmp/x node -e "const p=require('/tmp/x/preprocessing'); console.log(p.parseCSV('a,b\\n1,2'))"
```

### E2E (Playwright, isolated)

```bash
npm run build                # rebuild dist first (required)
cd playwrite_test
npm i                        # @playwright/test 1.44, chromium
npm test                     # serves dist on 8123, backend on 3001
```

| Spec | Covers |
|------|--------|
| `e2e.spec.js` | Load, step/play, optimizer switch, dataset switch, CSV load/clear, regression colors, outlier flag, landscape 2D/3D/stats/verdict, auto-tune, Hessian cards, geometry→generalization `r`, constant-column warnings, reset invalidation, software fallback (WebGL disabled) |
| `csv-features.spec.js` | Multi-feature CSV (4 inputs), axis switching, landscape on all-features net |
| `backend.spec.js` | Backend classification + housing regression (all 9 features), metrics `accuracy` / `r2`, loss curve, predictions |

All IDs/classes are preserved through the dark rebrand (`title` now `LearnScape`, test updated to `/LearnScape/`).

---

## ⚠️ Performance & Limits

- **Hessian skipped** if `params > 400` (`MAX_HESSIAN_PARAMS`) — keep networks small for spectrum/correlation (e.g. `[4,2]`).
- **Loss eval capped** at `300` points (`MAX_EVAL_SAMPLES`) for speed.
- **Trajectory capped** at `300` points (`MAX_TRAJECTORY_POINTS`).
- **Hover perf:** only the hovered node’s boundary is recomputed (`updateSingleNodeBoundary()`), not whole network every step (see `error.md:10`).
- **CSV size** 5 MB limit (`MAX_CSV_FILE_SIZE_BYTES`).
- **Three.js** r128 prefers WebGL2; software canvas fallback ensures 3D always renders (tested with `--disable-webgl`).

---

## 🗺️ Roadmap

| Item | Status |
|------|--------|
| Feed **all** CSV columns to network (not just X/Y) | ✅ Done (`constructInput` + `features`) |
| Axis pickers + problem-type suggestion | ✅ Done |
| Full Hessian eigen-decomposition / sharpness | ✅ Done (Jacobi) |
| Quantitative flatness ↔ generalization `r` | ✅ Done |
| Dedicated backend (all columns, categorical, regression, metrics) | ✅ Done |
| Dark LearnScape workbench (vs light) | ✅ Done |
| Export model (JSON) + Feature Importance + Model Summary | ✅ Done |
| Multi-class softmax (currently one-vs-rest binary, largest → +1) | ☐ Future |
| CNN / RNN / Transformer / GNN | ❌ Out of scope (MLP only) |
| True Python/PyTorch/React stack (currently hand-rolled JS) | ❌ Legacy toolchain kept |

---

## 🔧 Troubleshooting

| Symptom | Fix |
|---------|-----|
| `dist/` stale after edit | `npm run build` (or `serve-watch`) — `serve` alone is not enough |
| Three.js `Parse error: class EventDispatcher` | Use `uglify-js@3` (v2 can’t parse ES6 classes) |
| `No loss landscape computed` after `Reset` | Expected — a new network invalidates the sampled surface (`reset():1356`) |
| CSV loads but heatmap empty | Check `#csv-status` warnings; ensure header + at least 3 columns, no row-width mismatch |
| Backend `Could not reach` | `npm run serve-backend` must be running on 3001; check `PORT` env |
| Tests fail on title | Title is now `LearnScape — Neural Network Loss Landscape Explorer` (not Playground) — E2E updated to `/LearnScape/` |
| Bundle `src/*.backup.ts` errors | They’re excluded via `tsconfig.json:exclude`; don’t add `.ts` outside `src/` without excluding |

Full bug/fix log: `error.md` (23 fixes, all verified with `npm run build`).

---

## 📄 License & Credits

Apache License 2.0.

LearnScape was designed and built by the **LearnScape team** as an original deep learning experimentation workbench for loss landscape geometry and Explainable AI. The visualization engine uses **d3** and **Three.js**; the neural network is a hand-rolled MLP built for transparency. The interaction model was inspired by modern ML visualization research (with thanks to convnet.js and NN manifold literature).

Revert to pre-dark baseline anytime:

```bash
git reset --hard baseline-pre-dark-theme   # tag at 4698a13 (pre-rebrand)
# or just visuals:
git checkout baseline-pre-dark-theme -- styles.css index.html && npm run build
```

Tracker: `IMPLEMENTATION_TRACKER.md` · Working notes: `AGENTS.md` · Audit: `Docs/`

---

*Built with `npm run build` → `dist/` → `npx serve dist` → http://localhost:8765 (or 3001 with backend).*

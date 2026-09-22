# 🧠 Deep Playground — Custom Dataset Edition

> An interactive neural network laboratory in your browser — fork of Google's
> [TensorFlow Playground](https://github.com/tensorflow/playground), extended
> for a major project with **custom CSV dataset upload**, a **full
> preprocessing pipeline** (incl. outlier detection), **loss-landscape
> analysis** (2D + 3D surfaces, flatness, curvature, trajectories, gradient
> flow), **optimizer selection** (SGD/Momentum/Adam) and **hyperparameter
> auto-tuning**.

Written in TypeScript with d3.js. The neural network is **hand-rolled in pure
JavaScript** — every neuron, weight, forward pass and backprop step is visible
in the code, nothing hidden behind a framework.

---

## ✨ Feature Showcase

### Out of the box
- **6 built-in datasets** — circle, XOR, gauss, spiral (classification) and
  plane, multi-gaussian (regression) — regenerated with a *seeded* RNG for
  reproducible experiments
- **Full network control** — add/remove hidden layers, resize layer neurons
  with +/− buttons, pick activation (ReLU, Tanh, Sigmoid, Linear), learning
  rate, regularization (L1, L2, none), batch size and **optimizer
  (SGD / Momentum / Adam)**
- **Live training loop** — play/pause/step controls, train/test loss curves,
  decision boundary heatmap, per-neuron activation view
- **Weight inspection** — hover any connection or bias to see its value;
  network weights are inspected via the weight/biasing UI

### Custom datasets (the new stuff)
- **CSV upload** — bring your own data via `#csv-file` file input
- **Smart preprocessing** — numeric columns pass through, categorical columns
  get integer-encoded, missing values are repaired, every feature is
  normalized to `[0, 1]`
- **Outlier detection** — robust median/MAD z-scores (|z| > 3), flagged per
  column/row and reported in the CSV status line

### Loss landscape analysis (the core research contribution)
- **2D loss grid** — loss sampled over two random orthogonal weight-space
  directions centered on the trained weights; min marker + training
  trajectory overlay
- **3D surface** — same grid rendered as a vertex-colored three.js mesh
  (drag to rotate, wheel to zoom)
- **Metrics** — flat basin % (within 5% of the grid min), directional
  curvature along u/v, mean gradient norm, train/test loss and the
  generalization gap
- **Auto-tune** — grid search over learning rate × batch size (150 silent
  epochs per trial), best configuration applied to the live network

---

## 🏗️ Architecture

```
┌────────────────────────────────────────────────────────────────────┐
│                        BROWSER (dist/)                              │
│                                                                    │
│  index.html ──── bundle.css (MDL + styles.css)                     │
│    │           └ lib.js (material.min.js + seedrandom.min.js)      │
│    │                                                               │
│    └──► bundle.js —─────────────────────────────────────────────────┤
│         │                                                           │
│         ▼                                                           │
│  ┌────────────────────────────  UI LAYER  ───────────────────────┐  │
│  │ src/playground.ts (main.ts → browserify entry)                │  │
│  │   makeGUI()         – wires every control + CSV upload        │  │
│  │   drawNetwork()     – SVG network graph (nodes/links)         │  │
│  │   updateDecisionBoundary() – heatmap rendering                │  │
│  │   oneStep()         – one training epoch (the heartbeat)      │  │
│  │   generateData()    – dataset selection / CSV override        │  │
│  └──────────────┬──────────────────────────┬─────────────────────┘  │
│                 │                          │                        │
│                 ▼                          ▼                        │
│  ┌──────────────────────┐   ┌──────────────────────────────────┐   │
│  │     STATE LAYER      │   │       DATA LAYER                 │   │
│  │ src/state.ts         │   │ src/dataset.ts                   │   │
│  │  – global UI state   │   │  – 6 built-in generators         │   │
│  │  – registries:       │   │  – shuffle(), seeded RNG         │   │
│  │    datasets /        │   │ src/preprocessing.ts             │   │
│  │    regDatasets /     │   │  – parseCSV()                    │   │
│  │    activations /     │   │  – convertColumn() (numeric/     │   │
│  │    regularizations   │   │    categorical, missing-fill)    │   │
│  │  – Problem enum      │   │  – normalize() → [0,1]           │   │
│  └──────────┬───────────┘   └──────────────────┬───────────────┘   │
│             │                                  │                    │
│             ▼                                  ▼                    │
│  ┌───────────────────────────────────────────────────────────────┐  │
│  │                     NN ENGINE  (pure JS)                     │  │
│  │  src/nn.ts                                                    │  │
│  │   Node[][]  – network = layers of neurons                     │  │
│  │   Node {bias, output, error, outputs: Link[]}                 │  │
│  │   Link {weight, error}                                        │  │
│  │   buildNetwork() → forwardProp() → backProp()                 │  │
│  │                 → updateWeights()                             │  │
│  └──────────┬──────────────────────────┬─────────────────────────┘  │
│             │                          │                            │
│             ▼                          ▼                            │
│  ┌─────────────────────────┐   ┌─────────────────────────────────┐  │
│  │  VIZ COMPONENTS         │   │  LOSS LANDSCAPE ENGINE          │  │
│  │  src/viz.ts             │   │  src/losslandscape.ts           │  │
│  │    HeatMap, reduceMatrix│   │   sampleLossSurface() — 40×40    │  │
│  │    AppendingLineChart   │   │   weight directions, metrics,    │  │
│  │                         │   │   trajectory projection          │  │
│  │                         │   │  3D: three ^0.128.0 (src/three.d.ts)│  │
│  └─────────────────────────┘   └─────────────────────────────────┘  │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```

### The training loop — what happens on every "Step"

```
oneStep()                              src/playground.ts:1019
   │
   ├─► for each point in trainData
   │     │
   │     ├─► input = constructInput(x, y)        // x, x², sin(x)… per UI
   │     ├─► nn.forwardProp(network, input)      // activations flow fwd
   │     ├─► nn.backProp(network, label, SQUARE) // error flows backward
   │     └─► every batchSize points:
   │           nn.updateWeights(network, lr, regRate, optimizer, step)
   │
   ├─► gradientNorm = mean nn.getGradientNorm(network)  // gradient flow
   ├─► trajectoryParams.push(nn.getParams(network))     // landscape overlay
   ├─► lossTrain = getLoss(network, trainData)
   ├─► lossTest  = getLoss(network, testData)
   └─► updateUI() → redraw heatmap, loss curves, weights
```

---

## 🔄 CSV Workflow

```
┌──────────┐   ┌─────────────────────┐   ┌──────────────────────────┐
│ user     │   │ preprocessCSV()     │   │ playground.ts            │
│ selects  │──►│ src/preprocessing.ts│──►│                          │
│ .csv     │   │                     │   │  csvData = result.data   │
└──────────┘   │ 1. parseCSV()       │   │  shuffle(csvData)        │
               │ 2. convertColumn()  │   │  split by                │
               │    - numeric? keep  │   │    state.percTrainData   │
               │    - categorical?   │   ├─► trainData / testData   │
               │      integer-encode │   │                          │
               │    - empty? fill    │   │  generateData() uses     │
               │      with column    │   │  csvData INSTEAD of the  │
               │      mean / "Unknown"│  │  built-in generator      │
               │ 3. normalize()      │   │                          │
               │    every feature →  │   │  heatMap.updatePoints()  │
               │    [0, 1]           │   └──────────┬───────────────┘
               │ 4. detectOutliers() │              │
               │    median/MAD z,    │              ▼
               │    |z| > 3 flagged  │     ┌──────────────────┐
               └─────────┬───────────┘     │  PreprocessedData│
                         │                 │  {data, features,│
                         ▼                 │   featureNames,  │
               ┌──────────────────┐        │   labels,        │
               │ CSV status line: │        │   labelName,     │
               │ "… N outliers    │        │   outliers}      │
               │  flagged…"       │        └──────────────────┘
               └──────────────────┘                │
                                                  ▼
                                            oneStep() loop
```

---

## 📋 CSV Format

```
feature1,feature2,label        ← header row (required)
10,20,1                        ← at least one data row
15,25,0
```

| Rule | Detail |
| --- | --- |
| Header | Required; column names become `featureNames` / `labelName` |
| Minimum | 3 columns: 2 features + 1 label |
| X/Y plot | **Any two columns** can be plotted on the data canvas — pick them with the X/Y axis dropdowns under the upload control (auto-scaled to fill it) |
| Label | **Last column** is the target. For classification, labels are automatically mapped to **-1/+1** (largest value → +1, rest → -1) to match the playground's tanh output and color scale |
| Numeric columns | Passed through, then normalized to [0, 1] |
| Categorical columns | Encoded 0, 1, 2… in first-seen order (e.g. `red→0`) |
| Missing values | Numeric → column mean; categorical → `"Unknown"` |
| Row width | Every row must have the same column count as the header, or loading fails with a clear error |
| Size limit | Files up to 5 MB |
| Problem type | After loading, a suggestion box proposes **Classification** or **Regression** based on the target's distinct-value count (one click applies it) |
| Clear | Use the **Clear CSV** button (or click any built-in dataset thumbnail) to go back to the built-in datasets |
| Sample | `test.csv` in the repo root (x, y, label — 8 rows) |

The network trains on **all** feature columns (one input node per column). The
2D heatmap is a *partial-dependence view*: the two plotted features vary
across the canvas while every other feature is held at its column mean, so
the boundary always reflects the full multi-column model.

---

## ⚙️ Requirements

- **Node.js + npm** (any modern LTS; toolchain verified working)
- Modern browser (canvas + SVG + WebGL for the 3D work)

### Dependency stack

| Dependency | Version | Role |
| --- | --- | --- |
| `typescript` | ^2.9 | TypeScript compiler (driven by tsify, not tsc) |
| `d3` | ^3.5 | DOM manipulation, SVG, transitions |
| `three` | ^0.128.0 | 3D loss surface (legacy API, ambient `src/three.d.ts`) |
| `material-design-lite` | ^1.3 | UI controls, sliders, buttons |
| `seedrandom` | ^2.4 | Seeded RNG → reproducible datasets |
| `browserify` + `tsify` | ^4 | Bundle `src/playground.ts` → `dist/bundle.js` |
| `uglify-js` | ^3 | Minification (v3 required for three.js's ES6 classes) |
| `watchify` | ^4 | Rebuild-on-change for dev |
| `concurrently` | 3.1 | Run server + watchers together |
| `concat` / `copyfiles` | ^1 | CSS/HTML assembly into `dist/` |
| `serve` | ^11 | Static file server |

---

## 🚀 Development

### One-time setup

```bash
npm i
```

### Production build

```bash
npm run build
```

```
npm run build
 ├─ prep        → concat material.min.js + seedrandom.min.js → dist/lib.js
 ├─ build-js    → browserify src/playground.ts -p [tsify] | uglifyjs → dist/bundle.js
 ├─ build-css   → concat material.min.css + styles.css → dist/bundle.css
 └─ build-html  → copyfiles index.html dist
```

### Serve it

```bash
npm run serve          # serves dist/ — run `npm run build` first
npm run serve-watch    # server + auto-rebuild on every file change (dev)
```

> `npm run serve` alone serves a stale build; always `npm run build` (or use
> `serve-watch`) after editing `src/`, `styles.css`, or `index.html`.

---

## 📂 Project Structure

```
playground/
├── index.html            # UI skeleton + CSV upload controls (#csv-file,
│                         #   #load-csv-button, #clear-csv-button, #csv-status)
├── styles.css            # custom styles (concat'd into bundle.css)
├── src/
│   ├── playground.ts     # ★ ENTRY POINT — UI, data loading, training loop,
│   │                     #   loss-landscape compute/render, auto-tune
│   ├── nn.ts             # hand-rolled NN: Node[][] layers, forward/backprop,
│   │                     #   optimizers (SGD/Momentum/Adam), param get/set
│   ├── dataset.ts        # 6 built-in generators + shuffle()
│   ├── preprocessing.ts  # ★ active CSV pipeline (parse→encode→fill→normalize)
│   │                     #   + outlier detection (median/MAD z-scores)
│   ├── state.ts          # global UI state + dataset/activation registries
│   │                     #   (incl. optimizer registry)
│   ├── losslandscape.ts  # ★ loss-surface sampling, metrics, Hessian spectrum
│   ├── viz.ts            # d3 viz: decision-boundary heatmap (HeatMap,
│   │                     #   reduceMatrix) + loss curves (AppendingLineChart)
│   ├── seedrandom.d.ts   # ambient types for Math.seedrandom
│   └── three.d.ts        # ambient `declare module "three"` (r128 ships no types)
├── test.csv              # sample CSV for the upload feature
├── dist/                 # generated build output (gitignored)
└── AGENTS.md             # agent working notes — read before editing code
```

### Key functions in `src/playground.ts`

| Function | What it does |
| --- | --- |
| `makeGUI()` | Wires every control; CSV file input + `load-csv-button` handler |
| `oneStep()` | One training epoch: forward → backprop → weights update (optimizer-aware) |
| `generateData()` | Picks generator — or uses `csvData` when a CSV is loaded |
| `constructInput(x, y)` | Builds network input vector from enabled feature toggles |
| `computeLandscape()` | Samples + renders the 2D/3D loss surface (via `losslandscape.ts`) |
| `correlateGeometryGeneralization()` | Trains 6 runs; Pearson r of λmax vs. generalization gap |
| `autoTune()` | Silent lr × batch grid search; applies best config |
| `reset()` | Rebuilds the network from current state (resets optimizer state) |

---

## 🗺️ Roadmap

- [ ] Feed **all** CSV feature columns into the network (currently only X/Y)
- [ ] Full Hessian eigen-decomposition / sharpness spectrum
- [ ] Quantitative flatness → generalization correlation studies
- [ ] Multi-class / multi-label CSV targets
- [ ] Export trained weights

---

## 📜 Origin

This project is a fork of **Google's TensorFlow Playground**
(original authors: Daniel Smilkov and Shan Carter), under the Apache License
2.0. It is **not an official Google product**.
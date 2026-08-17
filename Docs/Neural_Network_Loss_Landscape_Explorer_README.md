# Neural Network Loss Landscape Explorer

## Project Overview

Neural Network Loss Landscape Explorer is an advanced research-oriented
platform inspired by TensorFlow Playground. Unlike TensorFlow
Playground, which uses fixed toy datasets, this platform allows users to
upload their own datasets and automatically preprocess them for neural
network training. The system combines automated data cleaning, neural
network experimentation, interactive visualizations, and detailed loss
landscape analysis to help users understand how optimization and model
architecture affect generalization.

## Implementation Status

| Area | Status |
|------|--------|
| Dataset upload & preprocessing (missing values, categorical encoding, normalization, **outlier detection**, train/test split) | ✅ **Implemented** |
| Dataset validation (missing/non-numeric labels, class balance, constant columns — reported as CSV warnings) | ✅ **Implemented** |
| Interactive NN visualization (architecture editing, layer-wise view, real-time weights, loss charts) | ✅ **Implemented** |
| Optimizer selection (SGD / Momentum / Adam) | ✅ **Implemented** |
| Hyperparameter auto-tuning (lr × batch grid search) | ✅ **Implemented** |
| 2D loss landscape (weight-space grid over 2 random orthogonal directions) | ✅ **Implemented** |
| 3D loss surface (three.js, drag-rotate / wheel-zoom) | ✅ **Implemented** |
| Flatness measurement (flat basin % within 5% of grid min) | ✅ **Implemented** |
| Curvature estimation (2nd finite differences along the sampled directions) | ✅ **Implemented** |
| Gradient flow analysis (mean gradient norm per epoch) | ✅ **Implemented** |
| Optimizer trajectory visualization (per-epoch parameters projected onto the surface) | ✅ **Implemented** |
| Generalization analysis (train/test loss + generalization gap) | ✅ **Implemented** |
| Full Hessian eigen-decomposition / sharpness spectrum (Jacobi, λmax/λmin/λmean) | ✅ **Implemented** |
| Quantitative geometry→generalization correlation (Pearson r, λmax vs. gap across runs) | ✅ **Implemented** |
| CNN / RNN / Transformer / GNN scope | ❌ **Out of scope** (feed-forward MLP) |

------------------------------------------------------------------------

## Objectives

### 1. Dynamic Dataset Upload & Preprocessing

Users can upload their own CSV datasets. The platform automatically
performs:

-   Missing value handling
-   Categorical feature encoding
-   Feature normalization and scaling
-   Outlier detection (robust median/MAD z-score, |z| > 3, reported per
    column/row in the CSV status line)
-   Dataset validation
-   Training-ready data generation

### 2. Interactive Neural Network Visualization

Inspired by TensorFlow Playground:

-   Custom neural network architecture design
-   Layer-wise visualization
-   Training progress monitoring
-   Real-time parameter updates
-   Interactive experimentation (features, learning rate, activation,
    regularization, noise, batch size, optimizer)

### 3. Advanced Loss Landscape Analysis

The core research contribution focuses on understanding how the geometry
of the loss surface affects training and generalization.

Features include:

-   2D and 3D loss landscape visualization
-   Curvature estimation
-   Flatness measurement
-   Gradient flow analysis
-   Optimizer trajectory visualization
-   Generalization analysis

**How it works:** after training, "Compute loss landscape" samples the
network's loss (MSE over ≤300 data points) on a 40×40 grid spanning two
random, mutually orthogonal directions in weight space, centered on the
trained weights (radius = max(0.5, 4×mean|weight|)). The 2D canvas shows
the grid (blue = low loss, orange = high) with the training trajectory
(per-epoch parameter snapshots, capped at 300) overlaid and the grid
minimum ringed; the 3D view renders the same surface as a
vertex-colored three.js mesh with drag-to-rotate and wheel-to-zoom.
Metrics shown: center loss, grid-min loss, flat basin %, directional
curvature along both directions, mean gradient norm, train/test loss,
and the generalization gap.

------------------------------------------------------------------------

## Technology Stack

### Implemented (actual codebase)

-   TypeScript 2.9 (tsify), browserify + uglify-js 3, MDL 1.3
-   D3.js v3 (heatmaps, line charts, network graph)
-   Three.js ^0.128.0 (3D loss surface; legacy API, typed via an
    ambient `src/three.d.ts`)
-   Hand-rolled CSV parser and hand-rolled neural network
    (`src/nn.ts`) — no ML framework

### Planned / vision stack (not used — the legacy toolchain above was
kept and the docs corrected to match, instead of porting)

-   React
-   Vite
-   Tailwind CSS v4
-   Zustand
-   React Three Fiber / Drei
-   Chart.js
-   PapaParse

------------------------------------------------------------------------

## System Architecture

``` mermaid
flowchart TD
    A[User Interface] --> B[CSV Upload Module]

    B --> C[Automated Data Cleaning Pipeline]

    C --> C1[Missing Value Handling]
    C --> C2[Categorical Encoding]
    C --> C3[Normalization & Scaling]
    C --> C4[Outlier Detection]

    C --> D[Preprocessed Dataset]

    D --> E[Neural Network Configuration]

    E --> E1[Architecture Selection]
    E --> E2[Optimizer Selection]
    E --> E3[Hyperparameter Tuning]

    E --> F[Training Engine]

    F --> G[Loss Landscape Analyzer]

    G --> G1[3D Loss Surface Generation]
    G --> G2[Curvature Estimation]
    G --> G3[Flatness Measurement]
    G --> G4[Optimizer Trajectory Mapping]

    F --> H[Performance Metrics]

    G --> I[Visualization Engine]
    H --> I

    I --> J[Interactive Dashboard]
```

All nodes in the diagram are implemented. The Loss Landscape Analyzer
additionally covers gradient flow (mean gradient norm per epoch) and the
generalization gap.

------------------------------------------------------------------------

## Current Project Setup

### Installed Libraries (actual)

``` bash
npm install d3
npm install three
npm install material-design-lite seedrandom
npm install --save-dev typescript tsify browserify uglify-js concat copyfiles rimraf serve concurrently watchify @types/d3
```

### Reference installs from the original vision doc (NOT in this repo)

``` bash
npm install zustand
npm install @react-three/fiber @react-three/drei
npm install chart.js react-chartjs-2
npm install papaparse
npm install --save-dev @types/papaparse
```

------------------------------------------------------------------------

## Planned Features

Implemented (see status table above):

-   Dataset upload and validation
-   Automatic preprocessing pipeline (incl. outlier detection)
-   Neural network configuration panel (incl. optimizer selection)
-   Hyperparameter auto-tuning
-   Training visualization dashboard
-   Real-time loss and accuracy charts
-   Interactive optimizer comparison
-   2D/3D loss landscape rendering
-   Curvature and flatness analysis
-   Gradient flow + trajectory analysis
-   Generalization gap reporting

Still planned:

-   Hessian eigen-decomposition / sharpness spectrum
-   Quantitative flatness→generalization correlation studies
-   Research-focused experimentation environment extensions

------------------------------------------------------------------------

## Research Motivation

Most neural network tools focus primarily on accuracy metrics. This
project investigates the geometry of the loss landscape itself to
understand why certain architectures and optimizers generalize better
than others. By connecting flatness, curvature, and optimization
trajectories to model performance, the platform provides intuitive
insights into deep learning behavior and enables both educational and
research-oriented experimentation.
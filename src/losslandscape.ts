import * as nn from "./nn";
import {Example2D} from "./dataset";

/**
 * Loss landscape analyzer.
 *
 * Samples the network's loss as a function of its parameters along two
 * orthogonal directions in weight space: the first two principal
 * components of the recorded training trajectory when available (Li et
 * al. style), otherwise two random directions. Produces a 2D loss grid
 * plus derived metrics (flatness, directional curvature) and projects
 * recorded training trajectories onto the same directions for overlay.
 */

export interface LandscapeMetrics {
  /** Mean square error at the parameter center (the trained weights). */
  centerLoss: number;
  /** Lowest loss found on the sampled grid. */
  minLoss: number;
  /** Fraction of the grid lying within 5% of the minimum loss. */
  flatness: number;
  /** Loss band used by the flatness count (max of 5% above the minimum
   * and 2% of the sampled loss range). */
  flatThreshold: number;
  /** Directional curvature (2nd derivative of loss) along direction u. */
  curvatureU: number;
  /** Directional curvature (2nd derivative of loss) along direction v. */
  curvatureV: number;
}

export interface HessianSpectrum {
  /** All eigenvalues of the (symmetrized) Hessian, ascending. */
  eigenvalues: number[];
  /** Largest eigenvalue (sharpness, Keskar et al.). */
  lambdaMax: number;
  /** Smallest eigenvalue. */
  lambdaMin: number;
  /** Mean eigenvalue (= trace / dimension). */
  lambdaMean: number;
}

/** Maximum parameter count for which the Hessian is computed. */
const MAX_HESSIAN_PARAMS = 400;

export interface LandscapeResult {
  grid: number[][];
  size: number;
  radius: number;
  u: number[];
  v: number[];
  minI: number;
  minJ: number;
  metrics: LandscapeMetrics;
  /** Training trajectory projected onto (u, v): [[a, b], ...]. */
  trajectory: number[][];
  /** Loss at each projected trajectory point (for on-surface 3D plots). */
  trajectoryLoss: number[];
  /** Epochs at which each trajectory point was recorded. */
  trajectoryEpochs: number[];
}

const DEFAULT_GRID_SIZE = 40;
const FLATNESS_TOLERANCE = 1.05;
/** Maximum number of data points used per loss evaluation. */
const MAX_EVAL_SAMPLES = 300;

function randomDirection(dim: number): number[] {
  let direction: number[] = [];
  for (let i = 0; i < dim; i++) {
    direction.push(Math.random() * 2 - 1);
  }
  let norm = Math.sqrt(
    direction.reduce((sum, value) => sum + value * value, 0)
  ) || 1;
  return direction.map(value => value / norm);
}

/** Returns a random direction orthogonal to the given one. */
function orthogonalDirection(dim: number, u: number[]): number[] {
  let v = randomDirection(dim);
  let dot = v.reduce((sum, value, i) => sum + value * u[i], 0);
  v = v.map((value, i) => value - dot * u[i]);
  let norm = Math.sqrt(
    v.reduce((sum, value) => sum + value * value, 0)
  ) || 1;
  return v.map(value => value / norm);
}

/**
 * Principal directions of the training trajectory: the two eigenvectors of
 * the trajectory's covariance matrix with the largest variance. `u` is the
 * main descent direction, `v` the second one (or a random orthogonal
 * direction when the path is nearly one-dimensional). Returns null when
 * the trajectory is too short or the network never moved.
 */
function trajectoryDirections(trajectoryParams: number[][]):
    {u: number[], v: number[]} | null {
  let count = trajectoryParams.length;
  if (count < 2) {
    return null;
  }
  let dim = trajectoryParams[0].length;
  let mean: number[] = [];
  for (let k = 0; k < dim; k++) {
    let sum = 0;
    for (let p = 0; p < count; p++) {
      sum += trajectoryParams[p][k];
    }
    mean.push(sum / count);
  }
  // Covariance matrix of the centered trajectory points.
  let cov: number[][] = [];
  for (let i = 0; i < dim; i++) {
    cov[i] = [];
    for (let j = 0; j < dim; j++) {
      let sum = 0;
      for (let p = 0; p < count; p++) {
        sum += (trajectoryParams[p][i] - mean[i]) *
            (trajectoryParams[p][j] - mean[j]);
      }
      cov[i][j] = sum / count;
    }
  }
  let decomposition = jacobiEigenDecomposition(cov);
  let eigenvalues = decomposition.eigenvalues;
  let eigenvectors = decomposition.eigenvectors;
  // Index of the largest eigenvalue (highest trajectory variance).
  let largest = 0;
  for (let i = 1; i < eigenvalues.length; i++) {
    if (eigenvalues[i] > eigenvalues[largest]) {
      largest = i;
    }
  }
  if (eigenvalues[largest] < 1e-12) {
    // The network never moved during training.
    return null;
  }
  let u: number[] = [];
  for (let k = 0; k < dim; k++) {
    u.push(eigenvectors[k][largest]);
  }
  // Second-largest variance direction, if the path spans two dimensions.
  let second = -1;
  for (let i = 0; i < eigenvalues.length; i++) {
    if (i !== largest && (second < 0 || eigenvalues[i] >
        eigenvalues[second])) {
      second = i;
    }
  }
  let v: number[];
  if (second >= 0 && eigenvalues[second] > 1e-3 *
      eigenvalues[largest]) {
    v = [];
    for (let k = 0; k < dim; k++) {
      v.push(eigenvectors[k][second]);
    }
  } else {
    v = orthogonalDirection(dim, u);
  }
  return {
    u,
    v
  };
}

function dot(a: number[], b: number[]): number {
  let sum = 0;
  for (let i = 0; i < a.length; i++) {
    sum += a[i] * b[i];
  }
  return sum;
}

/**
 * Mean square error of the network over (a subset of) the data.
 * `inputFn` builds the network input vector from a data point (defaults
 * to [x, y] — the playground passes its constructInput for consistency
 * with enabled feature toggles).
 */
export function computeLoss(network: nn.Node[][], data: Example2D[],
    inputFn?: (point: Example2D) => number[]): number {
  if (data.length === 0) {
    return 0;
  }
  let buildInput = inputFn || ((point: Example2D) => [point.x, point.y]);
  let loss = 0;
  for (let i = 0; i < data.length; i++) {
    let point = data[i];
    let output = nn.forwardProp(network, buildInput(point));
    loss += nn.Errors.SQUARE.error(output, point.label);
  }
  return loss / data.length;
}

/**
 * Samples the loss surface along two orthogonal weight directions.
 *
 * When a training trajectory was recorded, the directions are the first
 * two principal components of the trajectory (so the path lies inside the
 * plotted plane and its end lands near the sampled minimum). Otherwise
 * two random orthogonal directions are used.
 *
 * @param network The trained network (its current weights are the center).
 * @param data The dataset used to evaluate the loss.
 * @param trajectoryParams Recorded parameter vectors (see nn.getParams).
 * @param trajectoryEpochs Epoch index per trajectory point.
 * @param gridSize Grid resolution (gridSize x gridSize).
 */
export function sampleLossSurface(
    network: nn.Node[][], data: Example2D[], trajectoryParams: number[][],
    trajectoryEpochs: number[], gridSize?: number,
    radius?: number, inputFn?: (point: Example2D) => number[]): LandscapeResult {
  let size = gridSize || DEFAULT_GRID_SIZE;
  let center = nn.getParams(network);
  let dim = center.length;

  let meanAbsWeight = center.reduce((sum, w) => sum + Math.abs(w), 0) /
      center.length;
  // Prefer the trajectory's principal directions: the training path then
  // stays inside the sampled plane, so the trajectory end (the final
  // weights) coincides with the lowest region of the surface.
  let trajectoryDir = trajectoryDirections(trajectoryParams);
  let u: number[];
  let v: number[];
  let r: number;
  if (trajectoryDir != null && trajectoryDir.u.length === dim) {
    u = trajectoryDir.u;
    v = trajectoryDir.v;
  } else {
    u = randomDirection(dim);
    v = orthogonalDirection(dim, u);
  }

  // Subsample the data for faster evaluation.
  let evalData = data;
  if (data.length > MAX_EVAL_SAMPLES) {
    evalData = data.slice(0, MAX_EVAL_SAMPLES);
  }

  // Project the recorded trajectory onto the chosen directions, measure
  // the loss at every point (used by the 3D on-surface overlay) and the
  // path span (used to size the grid when PCA directions are active).
  let trajectory: number[][] = [];
  let trajectoryLoss: number[] = [];
  let span = 0;
  for (let p = 0; p < trajectoryParams.length; p++) {
    let offset = trajectoryParams[p].map(
      (w, k) => w - center[k]
    );
    let alpha = dot(offset, u);
    let beta = dot(offset, v);
    trajectory.push([alpha, beta]);
    span = Math.max(span, Math.abs(alpha), Math.abs(beta));
    nn.setParams(network, trajectoryParams[p]);
    trajectoryLoss.push(computeLoss(network, evalData, inputFn));
  }
  // Restore the trained weights.
  nn.setParams(network, center);

  if (trajectoryDir != null) {
    // The grid window must contain the whole training path.
    r = radius || Math.max(0.5, 1.25 * span);
  } else {
    r = radius || Math.max(0.5, 4 * meanAbsWeight);
  }

  let grid: number[][] = [];
  let minLoss = Number.MAX_VALUE;
  let minI = 0;
  let minJ = 0;

  let step = 2 * r / (size - 1);
  for (let i = 0; i < size; i++) {
    grid[i] = [];
    let alpha = -r + i * step;
    for (let j = 0; j < size; j++) {
      let beta = -r + j * step;
      let params = center.map((w, k) => w + alpha * u[k] + beta * v[k]);
      nn.setParams(network, params);
      grid[i][j] = computeLoss(network, evalData, inputFn);
      if (grid[i][j] < minLoss) {
        minLoss = grid[i][j];
        minI = i;
        minJ = j;
      }
    }
  }
  // Restore the trained weights.
  nn.setParams(network, center);

  let metrics = computeMetrics(network, evalData, grid, u, v, minI, minJ, r,
      inputFn);
  // When the trajectory end (the grid center = final weights) already
  // lies inside the flatness band of the minimum, mark the minimum at
  // the trajectory end so the overlay shows the training path reaching
  // the lowest region of the surface.
  if (trajectoryLoss.length > 0 && metrics.centerLoss <=
      metrics.flatThreshold) {
    minI = Math.floor((size - 1) / 2);
    minJ = Math.floor((size - 1) / 2);
  }

  return {
    grid,
    size,
    radius: r,
    u,
    v,
    minI,
    minJ,
    metrics,
    trajectory,
    trajectoryLoss,
    trajectoryEpochs
  };
}

/** Computes flatness and directional-curvature metrics from a loss grid. */
function computeMetrics(
    network: nn.Node[][], data: Example2D[], grid: number[][], u: number[],
    v: number[], minI: number, minJ: number, radius: number,
    inputFn?: (point: Example2D) => number[]): LandscapeMetrics {
  let center = nn.getParams(network);
  let centerLoss = computeLoss(network, data, inputFn);

  let minLoss = grid[minI][minJ];
  let flatCells = 0;
  let totalCells = 0;
  let maxLoss = grid[0][0];
  for (let i = 0; i < grid.length; i++) {
    for (let j = 0; j < grid[i].length; j++) {
      totalCells++;
      maxLoss = Math.max(maxLoss, grid[i][j]);
    }
  }
  // A cell counts as "flat" if it is within 5% of the minimum loss. When
  // the minimum is tiny (near-zero loss), a pure relative band is
  // impossibly strict, so floor it by 2% of the sampled loss range.
  let flatThreshold = Math.max(
    minLoss * FLATNESS_TOLERANCE,
    minLoss + 0.02 * (maxLoss - minLoss)
  );
  for (let i = 0; i < grid.length; i++) {
    for (let j = 0; j < grid[i].length; j++) {
      if (grid[i][j] <= flatThreshold) {
        flatCells++;
      }
    }
  }

  // Directional curvature at the minimum: 2nd finite difference of the
  // loss along each direction.
  let delta = radius / 20;
  let curvatureU = secondDerivativeAlong(
    network, data, center, u, delta, inputFn
  );
  let curvatureV = secondDerivativeAlong(
    network, data, center, v, delta, inputFn
  );

  return {
    centerLoss,
    minLoss,
    flatness: flatCells / totalCells,
    flatThreshold,
    curvatureU,
    curvatureV
  };
}

/** 1-D second derivative of the loss along a direction at the minimum. */
function secondDerivativeAlong(
    network: nn.Node[][], data: Example2D[], center: number[],
    direction: number[], delta: number,
    inputFn?: (point: Example2D) => number[]): number {
  let lossCenter = computeLossAt(network, data, center, direction, 0, inputFn);
  let lossPlus = computeLossAt(network, data, center, direction, delta, inputFn);
  let lossMinus = computeLossAt(network, data, center, direction, -delta,
      inputFn);
  return (lossPlus - 2 * lossCenter + lossMinus) / (delta * delta);
}

function computeLossAt(
    network: nn.Node[][], data: Example2D[], center: number[],
    direction: number[], offset: number,
    inputFn?: (point: Example2D) => number[]): number {
  let params = center.map((w, k) => w + offset * direction[k]);
  nn.setParams(network, params);
  let loss = computeLoss(network, data, inputFn);
  nn.setParams(network, center);
  return loss;
}

/**
 * Mean gradient of the MSE loss with respect to every trainable parameter
 * over (a subset of) the data. Uses one forward/backward pass per data
 * point and collects link.errorDer / node.inputDer (the same quantities
 * getGradientNorm uses), then averages. `inputFn` builds the network input
 * like computeLoss.
 */
function computeGradient(
    network: nn.Node[][], data: Example2D[],
    inputFn?: (point: Example2D) => number[]): number[] {
  let evalData = data;
  if (data.length > MAX_EVAL_SAMPLES) {
    evalData = data.slice(0, MAX_EVAL_SAMPLES);
  }
  let grad: number[] = [];
  nn.forEachNode(network, true, node => {
    for (let j = 0; j < node.inputLinks.length; j++) {
      grad.push(0);
    }
    grad.push(0);
  });
  let buildInput = inputFn || ((point: Example2D) => [point.x, point.y]);
  let count = 0;
  for (let i = 0; i < evalData.length; i++) {
    let point = evalData[i];
    nn.forwardProp(network, buildInput(point));
    nn.backProp(network, point.label, nn.Errors.SQUARE);
    let index = 0;
    nn.forEachNode(network, true, node => {
      for (let j = 0; j < node.inputLinks.length; j++) {
        let link = node.inputLinks[j];
        if (!link.isDead) {
          grad[index] += link.errorDer;
        }
        index++;
      }
      grad[index] += node.inputDer;
      index++;
    });
    count++;
  }
  if (count > 0) {
    for (let i = 0; i < grad.length; i++) {
      grad[i] /= count;
    }
  }
  return grad;
}

/**
 * Full Hessian eigen-decomposition of the MSE loss with respect to all
 * trainable parameters, via central finite differences of the gradient
 * (H[i][j] = (g_i(theta + eps e_j) - g_i(theta - eps e_j)) / (2 eps)),
 * symmetrized, then a Jacobi eigendecomposition. The largest eigenvalue
 * (lambdaMax) is the classic sharpness measure.
 */
export function computeHessianSpectrum(
    network: nn.Node[][], data: Example2D[],
    inputFn?: (point: Example2D) => number[]): HessianSpectrum {
  let center = nn.getParams(network);
  let dim = center.length;
  if (dim === 0 || dim > MAX_HESSIAN_PARAMS) {
    return null;
  }
  let meanAbsWeight = center.reduce((sum, w) => sum + Math.abs(w), 0) /
      center.length;
  let eps = 1e-4 * (1 + meanAbsWeight);
  // H[i][j] = (g_i(theta + eps e_j) - g_i(theta - eps e_j)) / (2 eps)
  let hessian: number[][] = [];
  for (let i = 0; i < dim; i++) {
    hessian[i] = [];
    for (let j = 0; j < dim; j++) {
      hessian[i][j] = 0;
    }
  }
  for (let j = 0; j < dim; j++) {
    let plus = center.slice();
    let minus = center.slice();
    plus[j] += eps;
    minus[j] -= eps;
    nn.setParams(network, plus);
    let gradPlus = computeGradient(network, data, inputFn);
    nn.setParams(network, minus);
    let gradMinus = computeGradient(network, data, inputFn);
    for (let i = 0; i < dim; i++) {
      hessian[i][j] = (gradPlus[i] - gradMinus[i]) / (2 * eps);
    }
  }
  nn.setParams(network, center);
  // Symmetrize (finite differences introduce asymmetric round-off).
  for (let i = 0; i < dim; i++) {
    for (let j = i + 1; j < dim; j++) {
      let average = (hessian[i][j] + hessian[j][i]) / 2;
      hessian[i][j] = average;
      hessian[j][i] = average;
    }
  }
  let eigenvalues = jacobiEigenvalues(hessian);
  let sum = 0;
  for (let i = 0; i < eigenvalues.length; i++) {
    sum += eigenvalues[i];
  }
  return {
    eigenvalues,
    lambdaMax: eigenvalues[eigenvalues.length - 1],
    lambdaMin: eigenvalues[0],
    lambdaMean: sum / eigenvalues.length
  };
}

/**
 * Jacobi eigendecomposition of a real symmetric matrix. Returns the
 * eigenvalues together with the eigenvectors (column i of
 * `eigenvectors` corresponds to `eigenvalues[i]`). The matrix is not
 * destroyed.
 */
function jacobiEigenDecomposition(matrix: number[][]):
    {eigenvalues: number[], eigenvectors: number[][]} {
  let n = matrix.length;
  let eigenvalues: number[] = [];
  let eigenvectors: number[][] = [];
  if (n === 0) {
    return {eigenvalues, eigenvectors};
  }
  let a: number[][] = [];
  let v: number[][] = [];
  for (let i = 0; i < n; i++) {
    a[i] = matrix[i].slice();
    v[i] = [];
    for (let j = 0; j < n; j++) {
      v[i][j] = (i === j) ? 1 : 0;
    }
  }
  const MAX_SWEEPS = 50;
  for (let sweep = 0; sweep < MAX_SWEEPS; sweep++) {
    // Sum of the absolute values of the off-diagonal entries.
    let offDiagonal = 0;
    for (let p = 0; p < n; p++) {
      for (let q = p + 1; q < n; q++) {
        offDiagonal += Math.abs(a[p][q]);
      }
    }
    if (offDiagonal < 1e-12) {
      break;
    }
    for (let p = 0; p < n - 1; p++) {
      for (let q = p + 1; q < n; q++) {
        if (Math.abs(a[p][q]) < 1e-14) {
          continue;
        }
        let theta = (a[q][q] - a[p][p]) / (2 * a[p][q]);
        let t = (theta >= 0) ? 1 / (theta + Math.sqrt(1 + theta * theta)) :
            1 / (theta - Math.sqrt(1 + theta * theta));
        let c = 1 / Math.sqrt(1 + t * t);
        let s = t * c;
        for (let k = 0; k < n; k++) {
          let akp = a[k][p];
          let akq = a[k][q];
          a[k][p] = c * akp - s * akq;
          a[p][k] = a[k][p];
          a[k][q] = s * akp + c * akq;
          a[q][k] = a[k][q];
          let vkp = v[k][p];
          let vkq = v[k][q];
          v[k][p] = c * vkp - s * vkq;
          v[k][q] = s * vkp + c * vkq;
        }
      }
    }
  }
  for (let i = 0; i < n; i++) {
    eigenvalues.push(a[i][i]);
  }
  return {eigenvalues, eigenvectors: v};
}

/**
 * Jacobi eigenvalue algorithm for a real symmetric matrix. Returns the
 * eigenvalues in ascending order (the matrix is not destroyed).
 */
function jacobiEigenvalues(matrix: number[][]): number[] {
  let eigenvalues = jacobiEigenDecomposition(matrix).eigenvalues;
  eigenvalues.sort((x, y) => x - y);
  return eigenvalues;
}

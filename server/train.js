"use strict";

/**
 * Training engine for the dedicated backend.
 *
 * Trains the hand-rolled network (server/nn.js - a compiled copy of
 * src/nn.ts) on an arbitrary-feature dataset with full optimizer
 * support (SGD / Momentum / Adam), and adds per-epoch train/test loss
 * curves, regression and classification metrics on the original label
 * scale, and the first 50 test predictions.
 *
 * Workload is capped at 25M sample-steps (rows x epochs) and training
 * stops early on non-finite loss.
 */

const nn = require("./nn.js");

/** Maximum number of sample-steps (trainRows x epochs) per run. */
const MAX_SAMPLE_STEPS = 25000000;

/** Number of test predictions returned in the report. */
const MAX_PREDICTIONS = 50;

/** Map hidden-layer activation names to nn activations. */
const ACTIVATION_MAP = {
  "tanh": nn.Activations.TANH,
  "relu": nn.Activations.RELU,
  "sigmoid": nn.Activations.SIGMOID,
  "linear": nn.Activations.LINEAR
};

/** Fisher-Yates shuffle in place. */
function shuffle(array) {
  for (let i = array.length - 1; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1));
    const tmp = array[i];
    array[i] = array[j];
    array[j] = tmp;
  }
  return array;
}

/** Mean squared error between outputs and targets. */
function meanSquaredError(outputs, targets) {
  let sum = 0;
  for (let i = 0; i < outputs.length; i++) {
    const diff = outputs[i] - targets[i];
    sum += diff * diff;
  }
  return sum / Math.max(1, outputs.length);
}

/** Regression metrics on the ORIGINAL label scale. */
function regressionMetrics(actuals, predictions) {
  const n = actuals.length;
  let mse = 0;
  let mae = 0;
  let sumActual = 0;
  for (let i = 0; i < n; i++) {
    const diff = predictions[i] - actuals[i];
    mse += diff * diff;
    mae += Math.abs(diff);
    sumActual += actuals[i];
  }
  mse /= n;
  mae /= n;
  const rmse = Math.sqrt(mse);
  const meanActual = sumActual / n;
  let ssTotal = 0;
  let ssResidual = 0;
  for (let i = 0; i < n; i++) {
    ssTotal += (actuals[i] - meanActual) * (actuals[i] - meanActual);
    ssResidual += (actuals[i] - predictions[i]) * (actuals[i] - predictions[i]);
  }
  const r2 = ssTotal > 0 ? 1 - ssResidual / ssTotal : 0;
  return {mse, rmse, mae, r2};
}

/** Classification metrics for the +1 class (binary targets). */
function classificationMetrics(actuals, predictions) {
  let tp = 0;
  let fp = 0;
  let fn = 0;
  let tn = 0;
  for (let i = 0; i < actuals.length; i++) {
    const actual = actuals[i] > 0 ? 1 : -1;
    const predicted = predictions[i] > 0 ? 1 : -1;
    if (actual === 1 && predicted === 1) {
      tp++;
    } else if (actual === -1 && predicted === 1) {
      fp++;
    } else if (actual === 1 && predicted === -1) {
      fn++;
    } else {
      tn++;
    }
  }
  const accuracy = (tp + tn) / Math.max(1, actuals.length);
  const precision = tp + fp > 0 ? tp / (tp + fp) : 0;
  const recall = tp + fn > 0 ? tp / (tp + fn) : 0;
  const f1 = precision + recall > 0 ?
      2 * precision * recall / (precision + recall) : 0;
  return {accuracy, precision, recall, f1, confusion: [tn, fp, fn, tp]};
}

/**
 * Train the network and build the training report.
 *
 * @param {Object} result Preprocessed dataset (from preprocess.js):
 *   {features, labels, labelName, labelClassNames, labelMeta, rows}.
 * @param {Object} options {problem, hiddenLayers, activation, optimizer,
 *   learningRate, batchSize, epochs, trainRatio, regularizationRate}.
 * @return {Object} Training report: shape, activations, per-epoch
 *   train/test loss curves, final losses, metrics, sample predictions,
 *   warnings and timings.
 */
function train(result, options) {
  const problem = options.problem === "regression" ?
      "regression" : "classification";

  const inputCount = result.features[0].length;
  const hiddenLayers = (options.hiddenLayers != null &&
      options.hiddenLayers.length > 0) ? options.hiddenLayers : [4, 2];
  const shape = [inputCount].concat(hiddenLayers).concat([1]);

  const hiddenActivation = ACTIVATION_MAP[options.activation] ||
      nn.Activations.TANH;
  const outputActivation = problem === "regression" ?
      nn.Activations.LINEAR : nn.Activations.TANH;

  const inputIds = [];
  for (let i = 0; i < inputCount; i++) {
    inputIds.push("x" + (i + 1));
  }

  const learningRate = options.learningRate != null ?
      Number(options.learningRate) : 0.01;
  const batchSize = Math.max(1, Math.floor(Number(options.batchSize) || 32));
  const epochsRequested = Math.max(1, Math.floor(Number(options.epochs) ||
      100));
  const trainRatio = options.trainRatio != null ? Number(options.trainRatio) :
      0.8;
  const regularizationRate = options.regularizationRate != null ?
      Number(options.regularizationRate) : 0;
  const optimizer = nn.Optimizers[options.optimizer] || "sgd";

  // Shuffle the samples and split into train/test.
  const samples = [];
  for (let i = 0; i < result.rows; i++) {
    samples.push({
      features: result.features[i],
      label: result.labels[i]
    });
  }
  shuffle(samples);
  const splitIndex = Math.max(1,
      Math.floor(samples.length * trainRatio));
  const trainSamples = samples.slice(0, splitIndex);
  const testSamples = samples.slice(splitIndex);

  const warnings = [];

  // Cap the workload at MAX_SAMPLE_STEPS sample-steps.
  let epochs = epochsRequested;
  const maxEpochsByWorkload = Math.floor(MAX_SAMPLE_STEPS /
      Math.max(1, trainSamples.length));
  if (maxEpochsByWorkload < epochs) {
    epochs = maxEpochsByWorkload;
    warnings.push("Epoch count capped to " + epochs +
        " by the 25M sample-step workload limit.");
  }

  const network = nn.buildNetwork(shape, hiddenActivation, outputActivation,
      null, inputIds);
  nn.resetOptimizerState(network);

  const started = Date.now();
  let step = 1;
  const lossTrain = [];
  const lossTest = [];
  let finalTrainLoss = 0;
  let finalTestLoss = 0;
  let stoppedEarly = false;

  for (let epoch = 0; epoch < epochs; epoch++) {
    shuffle(trainSamples);
    for (let batchStart = 0; batchStart < trainSamples.length;
        batchStart += batchSize) {
      const batch = trainSamples.slice(batchStart,
          batchStart + batchSize);
      for (let i = 0; i < batch.length; i++) {
        nn.forwardProp(network, batch[i].features);
        nn.backProp(network, batch[i].label, nn.Errors.SQUARE);
      }
      nn.updateWeights(network, learningRate, regularizationRate,
          optimizer, step);
      step++;
    }

    const trainOutputs = trainSamples.map(sample =>
      nn.forwardProp(network, sample.features));
    const testOutputs = testSamples.map(sample =>
      nn.forwardProp(network, sample.features));
    const epochTrainLoss = meanSquaredError(trainOutputs,
      trainSamples.map(sample => sample.label));
    const epochTestLoss = meanSquaredError(testOutputs,
      testSamples.map(sample => sample.label));
    lossTrain.push(epochTrainLoss);
    lossTest.push(epochTestLoss);
    finalTrainLoss = epochTrainLoss;
    finalTestLoss = epochTestLoss;

    if (!isFinite(epochTrainLoss) || !isFinite(epochTestLoss)) {
      stoppedEarly = true;
      warnings.push("Training stopped early at epoch " + (epoch + 1) +
          ": the loss became non-finite (try a smaller learning rate).");
      break;
    }
  }

  // Metrics and predictions on the original label scale.
  const testOutputs = testSamples.map(sample =>
    nn.forwardProp(network, sample.features));
  let actuals = testSamples.map(sample => sample.label);
  let predictions = testOutputs;
  let metrics;

  if (problem === "regression") {
    const min = result.labelMeta.min;
    const max = result.labelMeta.max;
    actuals = actuals.map(value => min + value * (max - min));
    predictions = predictions.map(value => min + value * (max - min));
    metrics = regressionMetrics(actuals, predictions);
  } else {
    metrics = classificationMetrics(actuals, predictions);
  }

  const predictionsOut = [];
  for (let i = 0; i < Math.min(MAX_PREDICTIONS, testSamples.length); i++) {
    predictionsOut.push({
      index: i,
      actual: actuals[i],
      predicted: predictions[i]
    });
  }

  return {
    problem,
    shape,
    hiddenLayers,
    activation: options.activation || "tanh",
    outputActivation: problem === "regression" ? "linear" : "tanh",
    optimizer,
    learningRate,
    batchSize,
    epochsRequested,
    epochsTrained: stoppedEarly ? lossTrain.length : epochs,
    trainSize: trainSamples.length,
    testSize: testSamples.length,
    lossTrain,
    lossTest,
    finalTrainLoss,
    finalTestLoss,
    metrics,
    predictions: predictionsOut,
    warnings,
    trainingTimeMs: Date.now() - started
  };
}

module.exports = {train, regressionMetrics, classificationMetrics};
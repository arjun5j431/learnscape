/* Copyright 2026 LearnScape Team. All Rights Reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

import * as nn from "./nn";
import {HeatMap, reduceMatrix, AppendingLineChart} from "./viz";
import {
  State,
  datasets,
  regDatasets,
  activations,
  problems,
  regularizations,
  getKeyFromValue,
  Problem
} from "./state";
import {Example2D, shuffle} from "./dataset";
import {preprocessCSV, mapLabelsToBinary, mapLabelsToUnit,
    suggestProblemType} from "./preprocessing";
import {sampleLossSurface, LandscapeResult, computeHessianSpectrum,
    HessianSpectrum} from "./losslandscape";
import {initServerTrainingPanel} from "./backend";
import * as THREE from "three";
import * as d3 from 'd3';

let mainWidth;

// More scrolling
d3.select(".more button").on("click", function() {
  let position = 800;
  d3.transition()
    .duration(1000)
    .tween("scroll", scrollTween(position));
});

function scrollTween(offset) {
  return function() {
    let i = d3.interpolateNumber(window.pageYOffset ||
        document.documentElement.scrollTop, offset);
    return function(t) { scrollTo(0, i(t)); };
  };
}

const RECT_SIZE = 30;
const BIAS_SIZE = 5;
const NUM_SAMPLES_CLASSIFY = 500;
const NUM_SAMPLES_REGRESS = 1200;
const DENSITY = 100;
const MAX_CSV_FILE_SIZE_BYTES = 5 * 1024 * 1024;

enum HoverType {
  BIAS, WEIGHT
}

interface InputFeature {
  f: (x: number, y: number) => number;
  label?: string;
}

let INPUTS: {[name: string]: InputFeature} = {
  "x": {f: (x, y) => x, label: "X_1"},
  "y": {f: (x, y) => y, label: "X_2"},
  "xSquared": {f: (x, y) => x * x, label: "X_1^2"},
  "ySquared": {f: (x, y) => y * y,  label: "X_2^2"},
  "xTimesY": {f: (x, y) => x * y, label: "X_1X_2"},
  "sinX": {f: (x, y) => Math.sin(x), label: "sin(X_1)"},
  "sinY": {f: (x, y) => Math.sin(y), label: "sin(X_2)"},
};

let HIDABLE_CONTROLS = [
  ["Show test data", "showTestData"],
  ["Discretize output", "discretize"],
  ["Play button", "playButton"],
  ["Step button", "stepButton"],
  ["Reset button", "resetButton"],
  ["Learning rate", "learningRate"],
  ["Activation", "activation"],
  ["Regularization", "regularization"],
  ["Regularization rate", "regularizationRate"],
  ["Problem type", "problem"],
  ["Which dataset", "dataset"],
  ["Ratio train data", "percTrainData"],
  ["Noise level", "noise"],
  ["Batch size", "batchSize"],
  ["# of hidden layers", "numHiddenLayers"],
];

class Player {
  private timerIndex = 0;
  private isPlaying = false;
  private callback: (isPlaying: boolean) => void = null;

  /** Plays/pauses the player. */
  playOrPause() {
    if (this.isPlaying) {
      this.isPlaying = false;
      this.pause();
    } else {
      this.isPlaying = true;
      if (iter === 0) {
      }
      this.play();
    }
  }

  onPlayPause(callback: (isPlaying: boolean) => void) {
    this.callback = callback;
  }

  play() {
    this.pause();
    this.isPlaying = true;
    if (this.callback) {
      this.callback(this.isPlaying);
    }
    this.start(this.timerIndex);
  }

  pause() {
    this.timerIndex++;
    this.isPlaying = false;
    if (this.callback) {
      this.callback(this.isPlaying);
    }
  }

  private start(localTimerIndex: number) {
    d3.timer(() => {
      if (localTimerIndex < this.timerIndex) {
        return true;  // Done.
      }
      oneStep();
      return false;  // Not done.
    }, 0);
  }
}

let state = State.deserializeState();

// Filter out inputs that are hidden.
state.getHiddenProps().forEach(prop => {
  if (prop in INPUTS) {
    delete INPUTS[prop];
  }
});

let boundary: {[id: string]: number[][]} = {};
let selectedNodeId: string = null;
// Plot the heatmap.
let xDomain: [number, number] = [-6, 6];
let heatMap =
    new HeatMap(300, DENSITY, xDomain, xDomain, d3.select("#heatmap"),
        {showAxes: true});
let linkWidthScale = d3.scale.linear()
  .domain([0, 5])
  .range([1, 10])
  .clamp(true);
let colorScale = d3.scale.linear<string, number>()
                     .domain([-1, 0, 1])
                     .range(["#d7191c", "#f7f7f7", "#2c7bb6"])
                     .clamp(true);
let iter = 0;
let trainData: Example2D[] = [];
let testData: Example2D[] = [];
let csvData: Example2D[] = [];
// Raw (label-unmapped) CSV points; the mapping to -1/+1 (classification)
// or [0, 1] (regression) is re-applied in generateData() so switching the
// problem type after a CSV upload re-colors the data correctly.
let csvRawData: Example2D[] = [];
// Full CSV metadata: every column is a network input (the two features
// currently plotted on the canvas are chosen with the axis dropdowns).
let csvFeatureNames: string[] = [];
let csvLabelName = "";
// Per-column means of the normalized [0, 1] features; the 2D boundary
// holds the non-plotted features at these values (partial dependence).
let csvFeatureMeans: number[] = [];
let csvAxisX = 0;
let csvAxisY = 1;
let network: nn.Node[][] = null;
let lossTrain = 0;
let lossTest = 0;
let player = new Player();
let lineChart = new AppendingLineChart(d3.select("#linechart"),
    ["#777", "black"]);

// Loss-landscape state.
let trajectoryParams: number[][] = [];
let trajectoryEpochs: number[] = [];
let landscapeResult: LandscapeResult = null;
let hessianSpectrum: HessianSpectrum = null;
let correlationResult: {r: number, n: number} = null;
let gradientNorm = 0;
let optimizerStep = 0;
let tuningInProgress = false;
let correlateInProgress = false;
let landscapeComputing = false;
const MAX_TRAJECTORY_POINTS = 300;
let scene3D: any = null;
let camera3D: any = null;
let renderer3D: any = null;
let meshGroup: any = null;
let isDragging3D = false;
let lastMouseX = 0;
let lastMouseY = 0;
let rotX = 0.45;
let rotY = -0.7;
let camDist = 16;
let autoRotating = true;
let rotateLoopStarted = false;
let softwareMode = false;
let softwareCtx: CanvasRenderingContext2D = null;
let softwareMesh: {
  grid: number[][];
  size: number;
  radius: number;
  min: number;
  max: number;
  colors: Float32Array;
  trajectory: number[][];
  fitScale: number;
} = null;
// Screen-space grid positions for hover loss readout (both render modes).
let pickGrid: number[] = null;
let pickSize = 0;
let pickRadius = 0;
let pickPositions: Float32Array = null;
let pickMinI = 0;
let pickMinJ = 0;

function makeGUI() {
  d3.select("#reset-button").on("click", () => {
    reset();
    d3.select("#play-pause-button");
  });

  d3.select("#play-pause-button").on("click", function () {
    // Change the button's content.
    player.playOrPause();
  });

  player.onPlayPause(isPlaying => {
    d3.select("#play-pause-button").classed("playing", isPlaying);
  });

  d3.select("#next-step-button").on("click", () => {
    player.pause();
    if (iter === 0) {
    }
    oneStep();
  });

  d3.select("#data-regen-button").on("click", () => {
    generateData();
  });
 d3.select("#load-csv-button").on("click", () => {
  const input = document.getElementById("csv-file") as HTMLInputElement;

  if (input == null || input.files == null || input.files.length === 0) {
    d3.select("#csv-status").text("Please select a CSV file.");
    return;
  }

  const file = input.files[0];

  if (file.size > MAX_CSV_FILE_SIZE_BYTES) {
    d3.select("#csv-status")
      .text(
        "File too large (" + Math.round(file.size / 1024) + " KB). " +
        "Maximum allowed is " +
        (MAX_CSV_FILE_SIZE_BYTES / (1024 * 1024)) + " MB."
      );
    return;
  }

  const reader = new FileReader();

  reader.onload = () => {
    try {
      const csvText = reader.result as string;

      const result = preprocessCSV(csvText);

      // Store the full CSV metadata: the network trains on ALL feature
      // columns; the two canvas axes are chosen with the dropdowns.
      csvFeatureNames = result.featureNames;
      csvLabelName = result.labelName;
      csvAxisX = 0;
      csvAxisY = 1;
      // Raw (label-unmapped) CSV points; the mapping to -1/+1
      // (classification) or [0, 1] (regression) is re-applied in
      // generateData() so switching the problem type after upload
      // re-maps and re-colors the data.
      csvRawData = result.data;
      // Per-column means of the normalized features, used to hold the
      // non-plotted features fixed in the 2D boundary view.
      csvFeatureMeans = [];
      let featureCount = result.featureNames.length;
      for (let f = 0; f < featureCount; f++) {
        let sum = 0;
        csvRawData.forEach(point => {
          sum += point.features[f];
        });
        csvFeatureMeans.push(sum / csvRawData.length);
      }
      refreshCsvPlotData();
      populateCsvAxisControls();

      const isClassification = state.problem === Problem.CLASSIFICATION;
      csvData = isClassification ?
          mapLabelsToBinary(csvRawData) : mapLabelsToUnit(csvRawData);

      let statusMessage =
          "Loaded " +
          csvData.length +
          " samples from " +
          file.name +
          " (" + featureCount + " feature" +
          (featureCount === 1 ? "" : "s") +
          ", target '" + csvLabelName + "'). " +
          (isClassification ? "Labels mapped to -1/+1" :
              "Labels normalized to [0,1]") +
          (result.outliers != null && result.outliers.length > 0 ?
              ". " + result.outliers.length + " outlier" +
              (result.outliers.length === 1 ? "" : "s") +
              " flagged (|z| > 3)." : "");
      if (result.warnings != null && result.warnings.length > 0) {
        statusMessage += " Warnings: " + result.warnings.join(" ");
      }
      d3.select("#csv-status").text(statusMessage);

      showCsvSuggestion(result.labels);

      // Shuffles, splits into train/test, updates the heatmap and
      // rebuilds the network (now with one input per CSV column).
      generateData();
      reset();

    } catch (error) {
      d3.select("#csv-status")
        .text("Error loading CSV: " + error.message);
    }
  };

  reader.readAsText(file);
});

d3.select("#clear-csv-button").on("click", () => {
  clearCsvState();
});

  d3.select("#csv-axis-x").on("change", function() {
    if (!csvMode()) {
      return;
    }
    let newX = parseInt(this.value, 10);
    if (newX === csvAxisY) {
      // Keep the two plotted features distinct: swap instead.
      csvAxisY = csvAxisX;
      d3.select("#csv-axis-y").property("value", "" + csvAxisY);
    }
    csvAxisX = newX;
    refreshCsvPlotData();
    populateCsvAxisControls();
    generateData();
    reset();
  });

  d3.select("#csv-axis-y").on("change", function() {
    if (!csvMode()) {
      return;
    }
    let newY = parseInt(this.value, 10);
    if (newY === csvAxisX) {
      csvAxisX = csvAxisY;
      d3.select("#csv-axis-x").property("value", "" + csvAxisX);
    }
    csvAxisY = newY;
    refreshCsvPlotData();
    populateCsvAxisControls();
    generateData();
    reset();
  });
  let dataThumbnails = d3.selectAll("canvas[data-dataset]");
  dataThumbnails.on("click", function() {
    let newDataset = datasets[this.dataset.dataset];
    if (newDataset === state.dataset) {
      return; // No-op.
    }
    state.dataset =  newDataset;
    dataThumbnails.classed("selected", false);
    d3.select(this).classed("selected", true);
    clearCsvState();
  });

  let datasetKey = getKeyFromValue(datasets, state.dataset);
  // Select the dataset according to the current state.
  d3.select(`canvas[data-dataset=${datasetKey}]`)
    .classed("selected", true);

  let regDataThumbnails = d3.selectAll("canvas[data-regDataset]");
  regDataThumbnails.on("click", function() {
    let newDataset = regDatasets[this.dataset.regdataset];
    if (newDataset === state.regDataset) {
      return; // No-op.
    }
    state.regDataset =  newDataset;
    regDataThumbnails.classed("selected", false);
    d3.select(this).classed("selected", true);
    clearCsvState();
  });

  let regDatasetKey = getKeyFromValue(regDatasets, state.regDataset);
  // Select the dataset according to the current state.
  d3.select(`canvas[data-regDataset=${regDatasetKey}]`)
    .classed("selected", true);

  d3.select("#add-layers").on("click", () => {
    if (state.numHiddenLayers >= 6) {
      return;
    }
    state.networkShape[state.numHiddenLayers] = 2;
    state.numHiddenLayers++;
    reset();
  });

  d3.select("#remove-layers").on("click", () => {
    if (state.numHiddenLayers <= 0) {
      return;
    }
    state.numHiddenLayers--;
    state.networkShape.splice(state.numHiddenLayers);
    reset();
  });

  let showTestData = d3.select("#show-test-data").on("change", function() {
    state.showTestData = this.checked;
    state.serialize();
    heatMap.updateTestPoints(state.showTestData ? testData : []);
  });
  // Check/uncheck the checkbox according to the current state.
  showTestData.property("checked", state.showTestData);

  let discretize = d3.select("#discretize").on("change", function() {
    state.discretize = this.checked;
    state.serialize();
    updateUI();
  });
  // Check/uncheck the checkbox according to the current state.
  discretize.property("checked", state.discretize);
  updateDiscretizeControl();

  let percTrain = d3.select("#percTrainData").on("input", function() {
    state.percTrainData = +this.value;
    d3.select("label[for='percTrainData'] .value").text(this.value);
    generateData();
    reset();
  });
  percTrain.property("value", state.percTrainData);
  d3.select("label[for='percTrainData'] .value").text(state.percTrainData);

  let noise = d3.select("#noise").on("input", function() {
    state.noise = +this.value;
    d3.select("label[for='noise'] .value").text(this.value);
    generateData();
    reset();
  });
  let currentMax = parseInt(noise.property("max"));
  if (state.noise > currentMax) {
    if (state.noise <= 80) {
      noise.property("max", state.noise);
    } else {
      state.noise = 50;
    }
  } else if (state.noise < 0) {
    state.noise = 0;
  }
  noise.property("value", state.noise);
  d3.select("label[for='noise'] .value").text(state.noise);

  let batchSize = d3.select("#batchSize").on("input", function() {
    state.batchSize = +this.value;
    d3.select("label[for='batchSize'] .value").text(this.value);
    reset();
  });
  batchSize.property("value", state.batchSize);
  d3.select("label[for='batchSize'] .value").text(state.batchSize);

  let activationDropdown = d3.select("#activations").on("change", function() {
    state.activation = activations[this.value];
    reset();
  });
  activationDropdown.property("value",
      getKeyFromValue(activations, state.activation));

  let learningRate = d3.select("#learningRate").on("change", function() {
    state.learningRate = +this.value;
    state.serialize();
  });
  learningRate.property("value", state.learningRate);

  let regularDropdown = d3.select("#regularizations").on("change",
      function() {
    state.regularization = regularizations[this.value];
    reset();
  });
  regularDropdown.property("value",
      getKeyFromValue(regularizations, state.regularization));

  let regularRate = d3.select("#regularRate").on("change", function() {
    state.regularizationRate = +this.value;
    reset();
  });
  regularRate.property("value", state.regularizationRate);

  let optimizerDropdown = d3.select("#optimizer").on("change", function() {
    state.optimizer = nn.Optimizers[this.value];
    reset();
  });
  optimizerDropdown.property("value",
      getKeyFromValue(nn.Optimizers, state.optimizer));

  d3.select("#compute-landscape-button").on("click", () => {
    computeLandscape();
  });

  d3.select("#auto-tune-button").on("click", () => {
    autoTune();
  });

  d3.select("#correlate-button").on("click", () => {
    correlateGeometryGeneralization();
  });

  d3.select("#export-model-button").on("click", () => {
    exportModel();
  });

  d3.select("#feature-importance-button").on("click", () => {
    updateFeatureImportanceUI();
  });

  let problem = d3.select("#problem").on("change", function() {
    state.problem = problems[this.value];
    generateData();
    drawDatasetThumbnails();
    reset();
    updateDiscretizeControl();
  });
  problem.property("value", getKeyFromValue(problems, state.problem));

  // Add scale to the gradient color map.
  let x = d3.scale.linear().domain([-1, 1]).range([0, 144]);
  let xAxis = d3.svg.axis()
    .scale(x)
    .orient("bottom")
    .tickValues([-1, 0, 1])
    .tickFormat(d3.format("d"));
  d3.select("#colormap g.core").append("g")
    .attr("class", "x axis")
    .attr("transform", "translate(0,10)")
    .call(xAxis);

  // Listen for css-responsive changes and redraw the svg network.

  window.addEventListener("resize", () => {
    let newWidth = document.querySelector("#main-part")
        .getBoundingClientRect().width;
    if (newWidth !== mainWidth) {
      mainWidth = newWidth;
      drawNetwork(network);
      updateUI(true);
    }
  });

  // Hide the text below the visualization depending on the URL.
  if (state.hideText) {
    d3.select("#article-text").style("display", "none");
    d3.select("div.more").style("display", "none");
    d3.select("header").style("display", "none");
  }
}

function updateBiasesUI(network: nn.Node[][]) {
  nn.forEachNode(network, true, node => {
    d3.select(`rect#bias-${node.id}`).style("fill", colorScale(node.bias));
  });


}

function updateWeightsUI(network: nn.Node[][], container) {
  for (let layerIdx = 1; layerIdx < network.length; layerIdx++) {
    let currentLayer = network[layerIdx];
    // Update all the nodes in this layer.
    for (let i = 0; i < currentLayer.length; i++) {
      let node = currentLayer[i];
      for (let j = 0; j < node.inputLinks.length; j++) {
        let link = node.inputLinks[j];
        container.select(`#link${link.source.id}-${link.dest.id}`)
            .style({
              "stroke-dashoffset": -iter / 3,
              "stroke-width": linkWidthScale(Math.abs(link.weight)),
              "stroke": colorScale(link.weight)
            })
            .datum(link);
      }
    }
  }
}

function drawNode(cx: number, cy: number, nodeId: string, isInput: boolean,
    container, node?: nn.Node) {
  let x = cx - RECT_SIZE / 2;
  let y = cy - RECT_SIZE / 2;

  let nodeGroup = container.append("g")
    .attr({
      "class": "node",
      "id": `node${nodeId}`,
      "transform": `translate(${x},${y})`
    });

  // Draw the main rectangle.
  nodeGroup.append("rect")
    .attr({
      x: 0,
      y: 0,
      width: RECT_SIZE,
      height: RECT_SIZE,
    });
  let activeOrNotClass = "active";
  if (isInput && !csvMode()) {
    activeOrNotClass = state[nodeId] ? "active" : "inactive";
  }
  if (isInput) {
    let label = csvMode() ?
        (csvFeatureNames[featureIndexFromId(nodeId)] || nodeId) :
        (INPUTS[nodeId].label != null ? INPUTS[nodeId].label : nodeId);
    // Draw the input label.
    let text = nodeGroup.append("text").attr({
      class: "main-label",
      x: -10,
      y: RECT_SIZE / 2, "text-anchor": "end"
    });
    if (/[_^]/.test(label)) {
      let myRe = /(.*?)([_^])(.)/g;
      let myArray;
      let lastIndex;
      while ((myArray = myRe.exec(label)) != null) {
        lastIndex = myRe.lastIndex;
        let prefix = myArray[1];
        let sep = myArray[2];
        let suffix = myArray[3];
        if (prefix) {
          text.append("tspan").text(prefix);
        }
        text.append("tspan")
        .attr("baseline-shift", sep === "_" ? "sub" : "super")
        .style("font-size", "9px")
        .text(suffix);
      }
      if (label.substring(lastIndex)) {
        text.append("tspan").text(label.substring(lastIndex));
      }
    } else {
      text.append("tspan").text(label);
    }
    nodeGroup.classed(activeOrNotClass, true);
  }
  if (!isInput) {
    // Draw the node's bias.
    nodeGroup.append("rect")
      .attr({
        id: `bias-${nodeId}`,
        x: -BIAS_SIZE - 2,
        y: RECT_SIZE - BIAS_SIZE + 3,
        width: BIAS_SIZE,
        height: BIAS_SIZE,
      }).on("mouseenter", function() {
        updateHoverCard(HoverType.BIAS, node, d3.mouse(container.node()));
      }).on("mouseleave", function() {
        updateHoverCard(null);
      });
  }

  // Draw the node's canvas.
  let div = d3.select("#network").insert("div", ":first-child")
    .attr({
      "id": `canvas-${nodeId}`,
      "class": "canvas"
    })
    .style({
      position: "absolute",
      left: `${x + 3}px`,
      top: `${y + 3}px`
    })
    .on("mouseenter", function() {
      selectedNodeId = nodeId;
      div.classed("hovered", true);
      nodeGroup.classed("hovered", true);
      updateSingleNodeBoundary(network, nodeId);
      heatMap.updateBackground(boundary[nodeId], state.discretize);
    })
    .on("mouseleave", function() {
      selectedNodeId = null;
      div.classed("hovered", false);
      nodeGroup.classed("hovered", false);
      // The output node's boundary is kept fresh by updateUI() on every
      // training step, so no recomputation is needed here.
      heatMap.updateBackground(boundary[nn.getOutputNode(network).id],
          state.discretize);
    });
  if (isInput && !csvMode()) {
    // Built-in inputs can be toggled on/off; CSV inputs are always on
    // (every column is a feature).
    div.on("click", function() {
      state[nodeId] = !state[nodeId];
      reset();
    });
    div.style("cursor", "pointer");
  }
  if (isInput) {
    div.classed(activeOrNotClass, true);
  }
  let nodeHeatMap = new HeatMap(RECT_SIZE, DENSITY / 10, xDomain,
      xDomain, div, {noSvg: true});
  div.datum({heatmap: nodeHeatMap, id: nodeId});

}

// Draw network
function drawNetwork(network: nn.Node[][]): void {
  let svg = d3.select("#svg");
  // Remove all svg elements.
  svg.select("g.core").remove();
  // Remove all div elements.
  d3.select("#network").selectAll("div.canvas").remove();
  d3.select("#network").selectAll("div.plus-minus-neurons").remove();

  // Get the width of the svg container.
  let padding = 3;
  let co = d3.select(".column.output").node() as HTMLDivElement;
  let cf = d3.select(".column.features").node() as HTMLDivElement;
  let width = co.offsetLeft - cf.offsetLeft;
  svg.attr("width", width);

  // Map of all node coordinates.
  let node2coord: {[id: string]: {cx: number, cy: number}} = {};
  let container = svg.append("g")
    .classed("core", true)
    .attr("transform", `translate(${padding},${padding})`);
  // Draw the network layer by layer.
  let numLayers = network.length;
  let featureWidth = 118;
  let layerScale = d3.scale.ordinal<number, number>()
      .domain(d3.range(1, numLayers - 1))
      .rangePoints([featureWidth, width - RECT_SIZE], 0.7);
  let nodeIndexScale = (nodeIndex: number) => nodeIndex * (RECT_SIZE + 25);


  let calloutThumb = d3.select(".callout.thumbnail").style("display", "none");
  let calloutWeights = d3.select(".callout.weights").style("display", "none");
  let idWithCallout = null;
  let targetIdWithCallout = null;

  // Draw the input layer separately.
  let cx = RECT_SIZE / 2 + 50;
  let nodeIds = csvMode() ?
      network[0].map(node => node.id) : Object.keys(INPUTS);
  let maxY = nodeIndexScale(nodeIds.length);
  nodeIds.forEach((nodeId, i) => {
    let cy = nodeIndexScale(i) + RECT_SIZE / 2;
    node2coord[nodeId] = {cx, cy};
    drawNode(cx, cy, nodeId, true, container);
  });

  // Draw the intermediate layers.
  for (let layerIdx = 1; layerIdx < numLayers - 1; layerIdx++) {
    let numNodes = network[layerIdx].length;
    let cx = layerScale(layerIdx) + RECT_SIZE / 2;
    maxY = Math.max(maxY, nodeIndexScale(numNodes));
    addPlusMinusControl(layerScale(layerIdx), layerIdx);
    for (let i = 0; i < numNodes; i++) {
      let node = network[layerIdx][i];
      let cy = nodeIndexScale(i) + RECT_SIZE / 2;
      node2coord[node.id] = {cx, cy};
      drawNode(cx, cy, node.id, false, container, node);

      // Show callout to thumbnails.
      let numNodes = network[layerIdx].length;
      let nextNumNodes = network[layerIdx + 1].length;
      if (idWithCallout == null &&
          i === numNodes - 1 &&
          nextNumNodes <= numNodes) {
        calloutThumb.style({
          display: null,
          top: `${20 + 3 + cy}px`,
          left: `${cx}px`
        });
        idWithCallout = node.id;
      }

      // Draw links.
      for (let j = 0; j < node.inputLinks.length; j++) {
        let link = node.inputLinks[j];
        let path: SVGPathElement = drawLink(link, node2coord, network,
            container, j === 0, j, node.inputLinks.length).node() as any;
        // Show callout to weights.
        let prevLayer = network[layerIdx - 1];
        let lastNodePrevLayer = prevLayer[prevLayer.length - 1];
        if (targetIdWithCallout == null &&
            i === numNodes - 1 &&
            link.source.id === lastNodePrevLayer.id &&
            (link.source.id !== idWithCallout || numLayers <= 5) &&
            link.dest.id !== idWithCallout &&
            prevLayer.length >= numNodes) {
          let midPoint = path.getPointAtLength(path.getTotalLength() * 0.7);
          calloutWeights.style({
            display: null,
            top: `${midPoint.y + 5}px`,
            left: `${midPoint.x + 3}px`
          });
          targetIdWithCallout = link.dest.id;
        }
      }
    }
  }

  // Draw the output node separately.
  cx = width + RECT_SIZE / 2;
  let node = network[numLayers - 1][0];
  let cy = nodeIndexScale(0) + RECT_SIZE / 2;
  node2coord[node.id] = {cx, cy};
  // Draw links.
  for (let i = 0; i < node.inputLinks.length; i++) {
    let link = node.inputLinks[i];
    drawLink(link, node2coord, network, container, i === 0, i,
        node.inputLinks.length);
  }
  // Adjust the height of the svg.
  svg.attr("height", maxY);

  // Adjust the height of the features column.
  let height = Math.max(
    getRelativeHeight(calloutThumb),
    getRelativeHeight(calloutWeights),
    getRelativeHeight(d3.select("#network"))
  );
  d3.select(".column.features").style("height", height + "px");
}

function getRelativeHeight(selection) {
  let node = selection.node() as HTMLAnchorElement;
  return node.offsetHeight + node.offsetTop;
}

function addPlusMinusControl(x: number, layerIdx: number) {
  let div = d3.select("#network").append("div")
    .classed("plus-minus-neurons", true)
    .style("left", `${x - 10}px`);

  let i = layerIdx - 1;
  let firstRow = div.append("div").attr("class", `ui-numNodes${layerIdx}`);
  firstRow.append("button")
      .attr("class", "mdl-button mdl-js-button mdl-button--icon")
      .on("click", () => {
        let numNeurons = state.networkShape[i];
        if (numNeurons >= 8) {
          return;
        }
        state.networkShape[i]++;
        reset();
      })
    .append("i")
      .attr("class", "material-icons")
      .text("add");

  firstRow.append("button")
      .attr("class", "mdl-button mdl-js-button mdl-button--icon")
      .on("click", () => {
        let numNeurons = state.networkShape[i];
        if (numNeurons <= 1) {
          return;
        }
        state.networkShape[i]--;
        reset();
      })
    .append("i")
      .attr("class", "material-icons")
      .text("remove");

  let suffix = state.networkShape[i] > 1 ? "s" : "";
  div.append("div").text(
    state.networkShape[i] + " neuron" + suffix
  );
}

function updateHoverCard(type: HoverType, nodeOrLink?: nn.Node | nn.Link,
    coordinates?: [number, number]) {
  let hovercard = d3.select("#hovercard");
  if (type == null) {
    hovercard.style("display", "none");
    d3.select("#svg").on("click", null);
    return;
  }
  d3.select("#svg").on("click", () => {
    hovercard.select(".value").style("display", "none");
    let input = hovercard.select("input");
    input.style("display", null);
    input.on("input", function() {
      if (this.value != null && this.value !== "") {
        if (type === HoverType.WEIGHT) {
          (nodeOrLink as nn.Link).weight = +this.value;
        } else {
          (nodeOrLink as nn.Node).bias = +this.value;
        }
        updateUI();
      }
    });
    input.on("keypress", () => {
      if ((d3.event as any).keyCode === 13) {
        updateHoverCard(type, nodeOrLink, coordinates);
      }
    });
    (input.node() as HTMLInputElement).focus();
  });
  let value = (type === HoverType.WEIGHT) ?
    (nodeOrLink as nn.Link).weight :
    (nodeOrLink as nn.Node).bias;
  let name = (type === HoverType.WEIGHT) ? "Weight" : "Bias";
  hovercard.style({
    "left": `${coordinates[0] + 20}px`,
    "top": `${coordinates[1]}px`,
    "display": "block"
  });
  hovercard.select(".type").text(name);
  hovercard.select(".value")
    .style("display", null)
    .text(value.toPrecision(2));
  hovercard.select("input")
    .property("value", value.toPrecision(2))
    .style("display", "none");
}

function drawLink(
    input: nn.Link, node2coord: {[id: string]: {cx: number, cy: number}},
    network: nn.Node[][], container,
    isFirst: boolean, index: number, length: number) {
  let line = container.insert("path", ":first-child");
  let source = node2coord[input.source.id];
  let dest = node2coord[input.dest.id];
  let datum = {
    source: {
      y: source.cx + RECT_SIZE / 2 + 2,
      x: source.cy
    },
    target: {
      y: dest.cx - RECT_SIZE / 2,
      x: dest.cy + ((index - (length - 1) / 2) / length) * 12
    }
  };
  let diagonal = d3.svg.diagonal().projection(d => [d.y, d.x]);
  line.attr({
    "marker-start": "url(#markerArrow)",
    class: "link",
    id: "link" + input.source.id + "-" + input.dest.id,
    d: diagonal(datum, 0)
  });

  // Add an invisible thick link that will be used for
  // showing the weight value on hover.
  container.append("path")
    .attr("d", diagonal(datum, 0))
    .attr("class", "link-hover")
    .on("mouseenter", function() {
      updateHoverCard(HoverType.WEIGHT, input, d3.mouse(this));
    }).on("mouseleave", function() {
      updateHoverCard(null);
    });
  return line;
}

/**
 * Given a neural network, it asks the network for the output (prediction)
 * of every node in the network using inputs sampled on a square grid.
 * It returns a map where each key is the node ID and the value is a square
 * matrix of the outputs of the network for each input in the grid respectively.
 */
function updateDecisionBoundary(network: nn.Node[][], firstTime: boolean) {
  // Input-layer canvas ids: every built-in feature toggle (enabled or
  // not) in built-in mode, every CSV column otherwise.
  let inputNodeIds = csvMode() ?
      network[0].map(node => node.id) : Object.keys(INPUTS);
  if (firstTime) {
    boundary = {};
    nn.forEachNode(network, true, node => {
      boundary[node.id] = new Array(DENSITY);
    });
    // Go through all input-layer nodes.
    inputNodeIds.forEach(nodeId => {
      boundary[nodeId] = new Array(DENSITY);
    });
  }
  let xScale = d3.scale.linear().domain([0, DENSITY - 1]).range(xDomain);
  let yScale = d3.scale.linear().domain([DENSITY - 1, 0]).range(xDomain);

  let i = 0, j = 0;
  for (i = 0; i < DENSITY; i++) {
    if (firstTime) {
      nn.forEachNode(network, true, node => {
        boundary[node.id][i] = new Array(DENSITY);
      });
      // Go through all input-layer nodes.
      inputNodeIds.forEach(nodeId => {
        boundary[nodeId][i] = new Array(DENSITY);
      });
    }
    for (j = 0; j < DENSITY; j++) {
      // 1 for points inside the circle, and 0 for points outside the circle.
      let x = xScale(i);
      let y = yScale(j);
      let input = constructInput(x, y);
      nn.forwardProp(network, input);
      nn.forEachNode(network, true, node => {
        boundary[node.id][i][j] = node.output;
      });
      if (firstTime) {
        // Go through all input-layer nodes.
        inputNodeIds.forEach(nodeId => {
          boundary[nodeId][i][j] = inputFeatureValue(nodeId, x, y);
        });
      }
    }
  }
}

/**
 * Recomputes the decision boundary of a single node (used on hover).
 * Unlike updateDecisionBoundary(), it only stores the hovered node's
 * grid instead of every node's, so each forward propagation is used for
 * exactly one matrix cell.
 */
function updateSingleNodeBoundary(network: nn.Node[][], nodeId: string) {
  if (boundary[nodeId] == null) {
    boundary[nodeId] = new Array(DENSITY);
  }

  let nodeRef: nn.Node = null;
  nn.forEachNode(network, false, node => {
    if (node.id === nodeId) {
      nodeRef = node;
    }
  });
  // Input-layer nodes show their feature value over the canvas (for CSV
  // inputs: the plotted features vary, the rest sit at their mean).
  let isInputNode = csvMode() ?
      (network[0].some(node => node.id === nodeId)) :
      (INPUTS[nodeId] != null);

  let xScale = d3.scale.linear().domain([0, DENSITY - 1]).range(xDomain);
  let yScale = d3.scale.linear().domain([DENSITY - 1, 0]).range(xDomain);

  for (let i = 0; i < DENSITY; i++) {
    if (boundary[nodeId][i] == null) {
      boundary[nodeId][i] = new Array(DENSITY);
    }
    for (let j = 0; j < DENSITY; j++) {
      let x = xScale(i);
      let y = yScale(j);
      let input = constructInput(x, y);
      nn.forwardProp(network, input);
      if (isInputNode) {
        boundary[nodeId][i][j] = inputFeatureValue(nodeId, x, y);
      } else if (nodeRef != null) {
        boundary[nodeId][i][j] = nodeRef.output;
      }
    }
  }
}

function getLoss(network: nn.Node[][], dataPoints: Example2D[]): number {
  if (dataPoints.length === 0) {
    return 0;
  }
  let loss = 0;
  for (let i = 0; i < dataPoints.length; i++) {
    let dataPoint = dataPoints[i];
    let input = constructInput(dataPoint.x, dataPoint.y, dataPoint);
    let output = nn.forwardProp(network, input);
    loss += nn.Errors.SQUARE.error(output, dataPoint.label);
  }
  return loss / dataPoints.length;
}

function updateUI(firstStep = false) {
  // Update the links visually.
  updateWeightsUI(network, d3.select("g.core"));
  // Update the bias values visually.
  updateBiasesUI(network);
  // Get the decision boundary of the network.
  updateDecisionBoundary(network, firstStep);
  let selectedId = selectedNodeId != null ?
      selectedNodeId : nn.getOutputNode(network).id;
  heatMap.updateBackground(boundary[selectedId], state.discretize);

  // Update all decision boundaries.
  d3.select("#network").selectAll("div.canvas")
      .each(function(data: {heatmap: HeatMap, id: string}) {
    data.heatmap.updateBackground(reduceMatrix(boundary[data.id], 10),
        state.discretize);
  });

  function zeroPad(n: number): string {
    let pad = "000000";
    return (pad + n).slice(-pad.length);
  }

  function addCommas(s: string): string {
    return s.replace(/\B(?=(\d{3})+(?!\d))/g, ",");
  }

  function humanReadable(n: number): string {
    return n.toFixed(3);
  }

  // Update loss and iteration number.
  d3.select("#loss-train").text(humanReadable(lossTrain));
  d3.select("#loss-test").text(humanReadable(lossTest));
  d3.select("#iter-number").text(addCommas(zeroPad(iter)));
  lineChart.addDataPoint([lossTrain, lossTest]);
  updateModelSummary();
}

function constructInputIds(): string[] {
  if (csvMode()) {
    // Every CSV column is an input; ids are "f0", "f1", ... with the
    // display names kept in csvFeatureNames.
    let ids: string[] = [];
    for (let i = 0; i < csvFeatureNames.length; i++) {
      ids.push("f" + i);
    }
    return ids;
  }
  let result: string[] = [];
  for (let inputName in INPUTS) {
    if (state[inputName]) {
      result.push(inputName);
    }
  }
  return result;
}

/** True when an uploaded CSV is active (overrides the built-in datasets). */
function csvMode(): boolean {
  return csvRawData.length > 0;
}

/** Maps a normalized [0, 1] feature value onto the [-6, 6] canvas. */
function normToCanvas(value: number): number {
  return value * 2 * 6 - 6;
}

/** Maps a canvas coordinate back to the normalized [0, 1] feature scale. */
function canvasToNorm(value: number): number {
  return (value + 6) / 12;
}

/** Index of a CSV input node id ("fN" -> N), or -1 for non-CSV ids. */
function featureIndexFromId(nodeId: string): number {
  if (nodeId.length > 1 && nodeId.charAt(0) === "f") {
    let index = parseInt(nodeId.substring(1), 10);
    if (isFinite(index)) {
      return index;
    }
  }
  return -1;
}

/**
 * Value of an input-layer node over the canvas. For built-in inputs this
 * is the feature function (x, y, x^2, ...). For CSV inputs it is the
 * normalized feature value: the two plotted features vary with the
 * cursor, every other feature is held at its column mean.
 */
function inputFeatureValue(nodeId: string, x: number, y: number): number {
  if (csvMode()) {
    let index = featureIndexFromId(nodeId);
    if (index === csvAxisX) {
      return canvasToNorm(x);
    }
    if (index === csvAxisY) {
      return canvasToNorm(y);
    }
    return (index >= 0 && index < csvFeatureMeans.length) ?
        csvFeatureMeans[index] : 0;
  }
  return INPUTS[nodeId] != null ? INPUTS[nodeId].f(x, y) : 0;
}

function constructInput(x: number, y: number, point?: Example2D): number[] {
  if (csvMode()) {
    // Training/evaluation: use the point's full feature vector.
    if (point != null && point.features != null &&
        point.features.length > 0) {
      return point.features.slice();
    }
    // Boundary grid: partial dependence over the two plotted features,
    // all other features fixed at their column means.
    let input = csvFeatureMeans.slice();
    input[csvAxisX] = canvasToNorm(x);
    input[csvAxisY] = canvasToNorm(y);
    return input;
  }
  let input: number[] = [];
  for (let inputName in INPUTS) {
    if (state[inputName]) {
      input.push(INPUTS[inputName].f(x, y));
    }
  }
  return input;
}

/**
 * Re-derives the plotted x/y of every raw CSV point from the currently
 * selected axis features (normalized [0, 1] -> [-6, 6] canvas range).
 */
function refreshCsvPlotData() {
  if (csvRawData.length === 0) {
    return;
  }
  csvRawData.forEach(point => {
    point.x = normToCanvas(point.features[csvAxisX]);
    point.y = normToCanvas(point.features[csvAxisY]);
  });
}

/** Fills the X/Y axis dropdowns with the CSV feature names. */
function populateCsvAxisControls() {
  let xSelect = d3.select("#csv-axis-x");
  let ySelect = d3.select("#csv-axis-y");
  xSelect.html("");
  ySelect.html("");
  csvFeatureNames.forEach((name, i) => {
    xSelect.append("option").attr("value", "" + i).text(name);
    ySelect.append("option").attr("value", "" + i).text(name);
  });
  xSelect.property("value", "" + csvAxisX);
  ySelect.property("value", "" + csvAxisY);
  d3.select("#csv-axis-row").style("display", "block");
  heatMap.setAxisLabels(csvFeatureNames[csvAxisX], csvFeatureNames[csvAxisY]);
}

/**
 * Shows the suggested problem type (classification vs regression) with a
 * one-click Apply button, based on the target's distinct-value count.
 */
function showCsvSuggestion(labels: number[]) {
  let suggestion = suggestProblemType(labels);
  let box = d3.select("#csv-suggestion");
  let currentKey = getKeyFromValue(problems, state.problem);
  if (currentKey === suggestion.problem) {
    // The user is already on the suggested problem type.
    box.style("display", "none");
    return;
  }
  box.style("display", "block");
  d3.select("#csv-suggestion-text").html(
    "<b>Suggested problem: " +
    (suggestion.problem === "classification" ?
        "Classification" : "Regression") +
    "</b> - " + suggestion.reason + "."
  );
  d3.select("#csv-suggestion-apply").on("click", () => {
    state.problem = problems[suggestion.problem];
    d3.select("#problem").property("value", suggestion.problem);
    generateData();
    reset();
    updateDiscretizeControl();
    box.style("display", "none");
  });
}

/** Drops the loaded CSV and restores the built-in datasets. */
function clearCsvState() {
  csvData = [];
  csvRawData = [];
  csvFeatureNames = [];
  csvLabelName = "";
  csvFeatureMeans = [];
  csvAxisX = 0;
  csvAxisY = 1;
  d3.select("#csv-axis-row").style("display", "none");
  d3.select("#csv-suggestion").style("display", "none");
  heatMap.setAxisLabels(null, null);
  d3.select("#csv-status")
    .text("CSV data cleared. Using built-in datasets.");
  generateData();
  reset();
}

function oneStep(): void {
  iter++;
  let gradNormSum = 0;
  let gradCount = 0;
  trainData.forEach((point, i) => {
    let input = constructInput(point.x, point.y, point);
    nn.forwardProp(network, input);
    nn.backProp(network, point.label, nn.Errors.SQUARE);
    gradNormSum += nn.getGradientNorm(network);
    gradCount++;
    if ((i + 1) % state.batchSize === 0) {
      optimizerStep++;
      nn.updateWeights(network, state.learningRate, state.regularizationRate,
          state.optimizer, optimizerStep);
    }
  });
  gradientNorm = (gradCount > 0) ? gradNormSum / gradCount : 0;
  // Record the parameter trajectory for the loss landscape.
  if (trajectoryParams.length < MAX_TRAJECTORY_POINTS) {
    trajectoryParams.push(nn.getParams(network));
    trajectoryEpochs.push(iter);
  }
  // Compute the loss.
  lossTrain = getLoss(network, trainData);
  lossTest = getLoss(network, testData);
  updateUI();
}

function reset(onStartup=false) {
  lineChart.reset();
  state.serialize();
  if (!onStartup) {
  }
  player.pause();

  let suffix = state.numHiddenLayers !== 1 ? "s" : "";
  d3.select("#layers-label").text("Hidden layer" + suffix);
  d3.select("#num-layers").text(state.numHiddenLayers);

  // Make a simple network.
  iter = 0;
  optimizerStep = 0;
  gradientNorm = 0;
  trajectoryParams = [];
  trajectoryEpochs = [];
  let numInputs = constructInput(0 , 0).length;
  let shape = [numInputs].concat(state.networkShape).concat([1]);
  let outputActivation = (state.problem === Problem.REGRESSION) ?
      nn.Activations.LINEAR : nn.Activations.TANH;
  network = nn.buildNetwork(shape, state.activation, outputActivation,
      state.regularization, constructInputIds(), state.initZero);
  nn.resetOptimizerState(network);
  // A new network invalidates any previously computed landscape.
  landscapeResult = null;
  hessianSpectrum = null;
  correlationResult = null;
  clearLandscapeCanvases();
  updateLandscapeStats();
  lossTrain = getLoss(network, trainData);
  lossTest = getLoss(network, testData);
  drawNetwork(network);
  updateUI(true);
};

function computeLandscape() {
  if (landscapeComputing) {
    return;
  }
  landscapeComputing = true;
  let status = d3.select("#landscape-status");
  status.text("Computing loss landscape...");
  // Yield so the status text paints before the heavy sampling starts.
  setTimeout(() => {
    try {
      let data = (trainData.length > 0) ? trainData : testData;
      if (data.length === 0) {
        status.text("No training data available.");
        landscapeComputing = false;
        return;
      }
      landscapeResult = sampleLossSurface(
        network, data, trajectoryParams, trajectoryEpochs, 40, undefined,
        (point) => constructInput(point.x, point.y, point));
      hessianSpectrum = computeHessianSpectrum(network, data,
        (point) => constructInput(point.x, point.y, point));
      renderLossSurface2D();
      renderLossSurface3D();
      updateLandscapeStats();
      updateLandscapeLegend();
      updateLandscapeInsight();
      status.text(
        "Done. Grid: " + landscapeResult.size + "x" + landscapeResult.size +
        ", radius=" + landscapeResult.radius.toFixed(3) +
        ". Blue = low loss, orange = high loss; the white line is the " +
        "training path and the ring marks the lowest loss. Drag the 3D view " +
        "to rotate, scroll to zoom, hover to read values."
      );
    } catch (e) {
      status.text("Error: " + e.message);
    }
    landscapeComputing = false;
  }, 30);
}
function statCard(icon: string, name: string, value: string, desc: string,
    anim: string, delay: number): string {
  return "<div class='landscape-stat'>" +
      "<div class='stat-head'>" +
      "<span class='stat-icon anim-" + anim + "' style='animation-delay:" +
      delay.toFixed(1) + "s'>" + icon + "</span>" +
      "<span class='stat-name'>" + name + "</span></div>" +
      "<span class='stat-value'>" + value + "</span>" +
      "<div class='stat-desc'>" + desc + "</div></div>";
}

function updateLandscapeStats() {
  let el = d3.select("#landscape-stats");
  if (landscapeResult == null) {
    el.html("No loss landscape computed. Train the network, then click " +
        "<b>Compute loss landscape</b>.");
    d3.select("#landscape-insight").html("");
    d3.select("#legend-min").text("--");
    d3.select("#legend-max").text("--");
    return;
  }
  let m = landscapeResult.metrics;
  let gap = lossTest - lossTrain;
  let delay = 0;
  let cards: string[] = [];
  cards.push(statCard("\u{1F3AF}", "Center loss", m.centerLoss.toFixed(4),
      "How wrong the network is right now. Lower is better.", "pulse",
      delay));
  delay = Math.min(delay + 0.2, 1.6);
  cards.push(statCard("\u{1F3C6}", "Min loss (grid)", m.minLoss.toFixed(4),
      "The best answer found anywhere on this map.", "glow", delay));
  delay = Math.min(delay + 0.2, 1.6);
  cards.push(statCard("\u{1F33E}", "Flat basin %",
      (100 * m.flatness).toFixed(1) + "%",
      "Share of the map that is flat and forgiving. Higher = more room " +
      "for error.", "float", delay));
  delay = Math.min(delay + 0.2, 1.6);
  cards.push(statCard("\u{1F4C8}", "Curvature u", m.curvatureU.toFixed(4),
      "How steep the valley is along one direction.", "wiggle", delay));
  delay = Math.min(delay + 0.2, 1.6);
  cards.push(statCard("\u{1F4C9}", "Curvature v", m.curvatureV.toFixed(4),
      "How steep the valley is along the other direction.", "wiggle",
      delay));
  delay = Math.min(delay + 0.2, 1.6);
  cards.push(statCard("\u{1F3C3}", "Grad norm (last epoch)",
      gradientNorm.toFixed(4),
      "How fast the network was still changing at the end of training. " +
      "Near 0 = it has finished learning.", "dash", delay));
  delay = Math.min(delay + 0.2, 1.6);
  cards.push(statCard("\u{1F4DA}", "Train loss", lossTrain.toFixed(4),
      "Error on the data it practiced on.", "bounce", delay));
  delay = Math.min(delay + 0.2, 1.6);
  cards.push(statCard("\u{1F4DD}", "Test loss", lossTest.toFixed(4),
      "Error on new data it never saw. This is the one that matters.",
      "bounce", delay));
  delay = Math.min(delay + 0.2, 1.6);
  cards.push(statCard("\u{1F9E9}", "Generalization gap", gap.toFixed(4),
      "The difference between the two errors above. A big gap means it " +
      "memorized the training data instead of learning.", "dash", delay));
  delay = Math.min(delay + 0.2, 1.6);
  cards.push(statCard("\u{1F6E4}", "Trajectory points",
      "" + landscapeResult.trajectory.length,
      "Steps shown by the white path on the map.", "pulse", delay));
  if (hessianSpectrum != null) {
    delay = Math.min(delay + 0.2, 1.6);
    cards.push(statCard("\u{26F0}\u{FE0F}", "Hessian \u03BBmax",
        hessianSpectrum.lambdaMax.toFixed(4),
        "How sharp the steepest peak is. Lower = wider, safer minimum.",
        "bounce", delay));
    delay = Math.min(delay + 0.2, 1.6);
    cards.push(statCard("\u{1F573}\u{FE0F}", "Hessian \u03BBmin",
        hessianSpectrum.lambdaMin.toFixed(4),
        "The flattest direction. Near 0 = you can wiggle the weights " +
        "without hurting results.", "glow", delay));
    delay = Math.min(delay + 0.2, 1.6);
    cards.push(statCard("\u{2696}\u{FE0F}", "Hessian \u03BBmean",
        hessianSpectrum.lambdaMean.toFixed(4),
        "Average sharpness of the whole minimum.", "wiggle", delay));
  }
  if (correlationResult != null) {
    delay = Math.min(delay + 0.2, 1.6);
    cards.push(statCard("\u{1F517}", "Geometry\u2194generalization r",
        correlationResult.r.toFixed(3),
        "Connection between sharpness and overfitting across " +
        correlationResult.n + " training runs.", "float", delay));
  }
  el.html(cards.join(""));
}

function updateLandscapeLegend() {
  if (landscapeResult == null) {
    return;
  }
  let min = landscapeResult.grid[0][0];
  let max = landscapeResult.grid[0][0];
  let size = landscapeResult.size;
  for (let i = 0; i < size; i++) {
    for (let j = 0; j < size; j++) {
      min = Math.min(min, landscapeResult.grid[i][j]);
      max = Math.max(max, landscapeResult.grid[i][j]);
    }
  }
  d3.select("#legend-min").text(min.toFixed(4));
  d3.select("#legend-max").text(max.toFixed(4));
}

function updateLandscapeInsight() {
  let el = d3.select("#landscape-insight");
  let verdict = d3.select("#landscape-verdict");
  if (landscapeResult == null) {
    el.html("");
    el.attr("class", "landscape-insight");
    verdict.html("");
    verdict.attr("class", "landscape-verdict");
    verdict.style("display", "none");
    return;
  }
  let m = landscapeResult.metrics;
  let size = landscapeResult.size;
  let radius = landscapeResult.radius;
  // How far the training path's end is from the grid minimum, relative to
  // the plotted radius.
  let minAlpha = -radius + landscapeResult.minI / (size - 1) * 2 * radius;
  let minBeta = -radius + landscapeResult.minJ / (size - 1) * 2 * radius;
  let trajEnd = landscapeResult.trajectory[
      landscapeResult.trajectory.length - 1];
  let endDist = (trajEnd != null) ?
      Math.sqrt(Math.pow(trajEnd[0] - minAlpha, 2) +
          Math.pow(trajEnd[1] - minBeta, 2)) / radius : 1;
  let converged = lossTrain < 0.001;
  let nearMin = endDist < 0.18 || converged ||
      (lossTrain < 0.05 && m.centerLoss <= m.minLoss * 1.01);
  let genGap = lossTest - lossTrain;
  let overfit = nearMin && genGap > 0.01 && genGap > 3 * lossTrain;

  let level: string;
  let badge: string;
  let lead: string;
  if (overfit) {
    level = "warn";
    badge = "Overfitting";
    lead = "<b>Overfitting.</b> Training reached the valley floor, but " +
        "test error (" + lossTest.toFixed(4) + ") is much higher than " +
        "training error (" + lossTrain.toFixed(4) + ") - the network " +
        "memorized the training data instead of learning the pattern. The " +
        "valley is narrow (" + (100 * m.flatness).toFixed(0) + "%), so tiny " +
        "weight changes destroy accuracy.";
  } else if (nearMin && m.flatness >= 0.3) {
    level = "good";
    badge = "Solved - robust";
    lead = "<b>Solved.</b> Training reached the valley floor and it is " +
        "flat and wide (" + (100 * m.flatness).toFixed(0) + "% of the " +
        "sampled area), so nearby weights perform almost as well - a " +
        "robust solution that should generalize.";
  } else if (nearMin) {
    level = "good";
    badge = "Solved";
    let genNote = (genGap <= Math.max(0.005, 0.5 * lossTrain)) ?
        "the network matches training (" + lossTrain.toFixed(4) +
        ") and test (" + lossTest.toFixed(4) +
        ") error, so it generalizes well" :
        "training (" + lossTrain.toFixed(4) + ") and test (" +
        lossTest.toFixed(4) + ") error are both low";
    lead = "<b>Solved.</b> Training reached the valley floor and " +
        genNote + ". The valley is narrow along the training path " +
        "directions (" + (100 * m.flatness).toFixed(0) + "%), which is " +
        "typical for networks with many parameters.";
  } else {
    level = "train";
    badge = "Still improving";
    lead = "<b>Still improving.</b> The training path (white line) has not " +
        "reached the valley floor yet - train longer, or click " +
        "<b>Auto-tune</b> for a better learning rate and batch size.";
  }

  verdict.html(badge);
  verdict.attr("class", "landscape-verdict " + level);
  verdict.style("display", "block");
  el.attr("class", "landscape-insight level-" + level);

  let parts: string[] = [lead];
  let gap = m.centerLoss - m.minLoss;
  if (gap > 0.0005 && !nearMin) {
    parts.push("The trained network (center) has loss " +
        m.centerLoss.toFixed(4) + " vs. the lowest point found " +
        m.minLoss.toFixed(4) + " (a " + (100 * gap / m.minLoss).toFixed(1) +
        "% gap) - the dashed line shows how far training still is from the " +
        "minimum.");
  }
  let maxCurv = Math.max(m.curvatureU, m.curvatureV);
  if (maxCurv > 1e-3 && !overfit) {
    parts.push("The surface is curved (max curvature " +
        maxCurv.toExponential(1) + "), a genuine valley rather than a flat " +
        "random region.");
  }
  if (hessianSpectrum != null && hessianSpectrum.lambdaMax > 1e-8) {
    let sharp = hessianSpectrum.lambdaMax > 1;
    let eigenNote = hessianSpectrum.eigenvalues.filter(
      (value) => value < 1e-3).length;
    parts.push("The Hessian at the solution has " +
        hessianSpectrum.eigenvalues.length + " eigenvalues " +
        "(&lambda;max " + hessianSpectrum.lambdaMax.toFixed(3) +
        ", &lambda;min " + hessianSpectrum.lambdaMin.toExponential(1) +
        "). The minimum is " + (sharp ? "sharp" : "relatively flat") +
        (eigenNote > 0 ? " with " + eigenNote + " near-flat direction" +
        (eigenNote === 1 ? "" : "s") : "") + (sharp ?
        " - flatness/&lambda;max results below suggest how well it will " +
        "generalize." : " - a promising sign for generalization."));
  }
  el.html(parts.join(" "));
}

function renderLossSurface2D() {
  let canvas = document.getElementById("landscape-2d-canvas") as
      HTMLCanvasElement;
  if (canvas == null || landscapeResult == null) {
    return;
  }
  let result = landscapeResult;
  let size = result.size;
  let min = result.grid[0][0];
  let max = result.grid[0][0];
  for (let i = 0; i < size; i++) {
    for (let j = 0; j < size; j++) {
      min = Math.min(min, result.grid[i][j]);
      max = Math.max(max, result.grid[i][j]);
    }
  }
  let scale = d3.scale.linear<string, string>()
      .domain([min, (min + max) / 2, max])
      .range(["#0877bd", "#e8eaeb", "#f59322"])
      .clamp(true);

  let off = document.createElement("canvas");
  off.width = size;
  off.height = size;
  let offContext = off.getContext("2d");
  let image = offContext.createImageData(size, size);
  for (let i = 0; i < size; i++) {
    for (let j = 0; j < size; j++) {
      let c = d3.rgb(scale(result.grid[i][j]));
      let idx = (j * size + i) * 4;
      image.data[idx] = c.r;
      image.data[idx + 1] = c.g;
      image.data[idx + 2] = c.b;
      image.data[idx + 3] = 255;
    }
  }
  offContext.putImageData(image, 0, 0);

  let context = canvas.getContext("2d");
  context.clearRect(0, 0, canvas.width, canvas.height);
  context.imageSmoothingEnabled = true;
  context.drawImage(off, 0, 0, canvas.width, canvas.height);

  let toPixel = (value: number) =>
      (value + result.radius) / (2 * result.radius) * canvas.width;

  // Training trajectory overlay (white polyline, start dot).
  context.strokeStyle = "rgba(255,255,255,0.9)";
  context.lineWidth = 2;
  context.beginPath();
  result.trajectory.forEach((point, index) => {
    let px = toPixel(point[0]);
    let py = toPixel(point[1]);
    if (index === 0) {
      context.moveTo(px, py);
    } else {
      context.lineTo(px, py);
    }
  });
  context.stroke();
  if (result.trajectory.length > 0) {
    let start = result.trajectory[0];
    context.fillStyle = "#00ff88";
    context.beginPath();
    context.arc(toPixel(start[0]), toPixel(start[1]), 4, 0, 2 * Math.PI);
    context.fill();
  }

  // Minimum marker (white ring).
  let mx = result.minI / (size - 1) * canvas.width;
  let my = result.minJ / (size - 1) * canvas.height;
  context.strokeStyle = "#ffffff";
  context.lineWidth = 3;
  context.beginPath();
  context.arc(mx, my, 6, 0, 2 * Math.PI);
  context.stroke();
  context.strokeStyle = "#000000";
  context.lineWidth = 1;
  context.beginPath();
  context.arc(mx, my, 7.5, 0, 2 * Math.PI);
  context.stroke();
}

function init3D() {
  if (renderer3D != null || softwareMode) {
    return;
  }
  let canvas = document.getElementById("landscape-3d-canvas") as
      HTMLCanvasElement;
  if (canvas == null) {
    return;
  }
  try {
    renderer3D = new THREE.WebGLRenderer({canvas: canvas, antialias: true});
  } catch (e) {
    renderer3D = null;
    softwareMode = true;
    softwareCtx = canvas.getContext("2d");
    let status = d3.select("#landscape-status");
    status.text("WebGL unavailable - rendering the 3D surface with the "
        + "software renderer (interactive, but slower than GPU).");
  }
  if (renderer3D != null) {
    renderer3D.setSize(400, 400);
    scene3D = new THREE.Scene();
    camera3D = new THREE.PerspectiveCamera(45, 1, 0.1, 1000);
    camera3D.position.set(camDist, camDist, camDist * 0.8);
    camera3D.lookAt(0, 0, 0);
    scene3D.add(camera3D);
  }

  canvas.addEventListener("mousedown", (event) => {
    isDragging3D = true;
    lastMouseX = event.clientX;
    lastMouseY = event.clientY;
    fadeCanvasHint();
  });
  window.addEventListener("mouseup", () => {
    isDragging3D = false;
  });
  canvas.addEventListener("mousemove", (event) => {
    if (isDragging3D) {
      rotY += (event.clientX - lastMouseX) * 0.01;
      rotX += (event.clientY - lastMouseY) * 0.01;
      lastMouseX = event.clientX;
      lastMouseY = event.clientY;
      if (meshGroup != null) {
        meshGroup.rotation.set(rotX, rotY, 0);
      }
    }
    render3D();
    updateLossReadout(event);
  });
  canvas.addEventListener("mouseleave", () => {
    let readout = document.getElementById("loss-readout");
    if (readout != null) {
      readout.style.display = "none";
    }
  });
  canvas.addEventListener("mouseenter", () => {
    autoRotating = false;
  });
  canvas.addEventListener("mouseleave", () => {
    autoRotating = true;
  });
  canvas.addEventListener("wheel", (event) => {
    event.preventDefault();
    fadeCanvasHint();
    camDist = Math.max(3, Math.min(60, camDist + event.deltaY * 0.02));
    if (camera3D != null) {
      camera3D.position.set(camDist, camDist, camDist * 0.8);
      camera3D.lookAt(0, 0, 0);
    }
    render3D();
  });
  startRotateLoop();
}

function startRotateLoop() {
  if (rotateLoopStarted) {
    return;
  }
  rotateLoopStarted = true;
  setInterval(() => {
    if (!autoRotating || document.hidden || landscapeResult == null) {
      return;
    }
    if (renderer3D == null && !softwareMode) {
      return;
    }
    rotY += 0.004;
    render3D();
  }, 50);
}

function fadeCanvasHint() {
  let hint = document.getElementById("canvas-hint-3d");
  if (hint != null) {
    hint.classList.add("faded");
  }
}

function updateLossReadout(event: MouseEvent) {
  let readout = document.getElementById("loss-readout");
  if (readout == null || pickPositions == null || pickGrid == null) {
    return;
  }
  let best = -1;
  let bestDist = 1e9;
  let count = pickSize * pickSize;
  for (let k = 0; k < count; k++) {
    let dx = pickPositions[k * 2] - event.offsetX;
    let dy = pickPositions[k * 2 + 1] - event.offsetY;
    let dist = dx * dx + dy * dy;
    if (dist < bestDist) {
      bestDist = dist;
      best = k;
    }
  }
  if (best >= 0 && bestDist <= pickRadius * pickRadius) {
    readout.textContent = "loss " + pickGrid[best].toFixed(4);
    readout.style.display = "block";
  } else {
    readout.style.display = "none";
  }
}

function refreshPickPositions() {
  if (landscapeResult == null || softwareMesh == null) {
    pickPositions = null;
    return;
  }
  // Same projection as the software renderer, so hover values match the
  // drawn surface (used when the GPU renderer is active).
  let size = landscapeResult.size;
  let radius = landscapeResult.radius;
  let span = 2 * radius;
  let scale = softwareMesh.fitScale * 16 / camDist;
  let f = camDist + 8;
  let cyr = Math.cos(rotY);
  let syr = Math.sin(rotY);
  let cxr = Math.cos(rotX);
  let sxr = Math.sin(rotX);
  let proj = new Float32Array(size * size * 2);
  for (let i = 0; i < size; i++) {
    for (let j = 0; j < size; j++) {
      let alpha = -radius + i / (size - 1) * span;
      let beta = -radius + j / (size - 1) * span;
      let z = (softwareMesh.max > softwareMesh.min) ?
          (softwareMesh.grid[i][j] - softwareMesh.min) /
          (softwareMesh.max - softwareMesh.min) * 3 : 0;
      let x1 = alpha * cyr + z * syr;
      let z1 = -alpha * syr + z * cyr;
      let y2 = beta * cxr - z1 * sxr;
      let z2 = beta * sxr + z1 * cxr;
      let persp = f / (f - z2);
      proj[j * size * 2 + i * 2] = x1 * scale * persp;
      proj[j * size * 2 + i * 2 + 1] = -y2 * scale * persp;
    }
  }
  let bx0 = 1e9;
  let by0 = 1e9;
  let bx1 = -1e9;
  let by1 = -1e9;
  for (let k = 0; k < size * size; k++) {
    bx0 = Math.min(bx0, proj[k * 2]);
    bx1 = Math.max(bx1, proj[k * 2]);
    by0 = Math.min(by0, proj[k * 2 + 1]);
    by1 = Math.max(by1, proj[k * 2 + 1]);
  }
  let offX = 200 - (bx0 + bx1) / 2;
  let offY = 200 - (by0 + by1) / 2;
  for (let k = 0; k < size * size; k++) {
    proj[k * 2] += offX;
    proj[k * 2 + 1] += offY;
  }
  pickPositions = proj;
}

function render3D() {
  if (renderer3D != null) {
    if (meshGroup != null) {
      meshGroup.rotation.set(rotX, rotY, 0);
    }
    renderer3D.render(scene3D, camera3D);
    refreshPickPositions();
    return;
  }
  if (softwareMode) {
    renderSoftware3D();
  }
}

function projectSoftware(alpha: number, beta: number, z: number,
    cyr: number, syr: number, cxr: number, sxr: number,
    f: number, scale: number): [number, number] {
  let x1 = alpha * cyr + z * syr;
  let y1 = beta;
  let z1 = -alpha * syr + z * cyr;
  let x2 = x1;
  let y2 = y1 * cxr - z1 * sxr;
  let z2 = y1 * sxr + z1 * cxr;
  let persp = f / (f - z2);
  return [x2 * scale * persp, -y2 * scale * persp];
}

function renderSoftware3D() {
  let canvas = document.getElementById("landscape-3d-canvas") as
      HTMLCanvasElement;
  if (canvas == null || softwareCtx == null || softwareMesh == null) {
    return;
  }
  let ctx = softwareCtx;
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  let size = softwareMesh.size;
  let radius = softwareMesh.radius;
  let span = 2 * radius;
  let scale = softwareMesh.fitScale * 16 / camDist;
  let f = camDist + 8;
  let cyr = Math.cos(rotY);
  let syr = Math.sin(rotY);
  let cxr = Math.cos(rotX);
  let sxr = Math.sin(rotX);

  let sz = new Float32Array(size * size);
  let wx = new Float32Array(size * size);
  let wy = new Float32Array(size * size);
  let wz = new Float32Array(size * size);
  let projected = new Float32Array(size * size * 2);
  for (let i = 0; i < size; i++) {
    for (let j = 0; j < size; j++) {
      let alpha = -radius + i / (size - 1) * span;
      let beta = -radius + j / (size - 1) * span;
      let z = (softwareMesh.max > softwareMesh.min) ?
          (softwareMesh.grid[i][j] - softwareMesh.min) /
          (softwareMesh.max - softwareMesh.min) * 3 : 0;
      let x1 = alpha * cyr + z * syr;
      let y1 = beta;
      let z1 = -alpha * syr + z * cyr;
      let x2 = x1;
      let y2 = y1 * cxr - z1 * sxr;
      let z2 = y1 * sxr + z1 * cxr;
      let idx = j * size + i;
      let persp = f / (f - z2);
      wx[idx] = x2;
      wy[idx] = y2;
      wz[idx] = z2;
      projected[idx * 2] = x2 * scale * persp;
      projected[idx * 2 + 1] = -y2 * scale * persp;
      sz[idx] = z2;
    }
  }
  // Keep the projected surface centered on the canvas at any rotation.
  let bx0 = 1e9;
  let by0 = 1e9;
  let bx1 = -1e9;
  let by1 = -1e9;
  for (let k = 0; k < size * size; k++) {
    bx0 = Math.min(bx0, projected[k * 2]);
    bx1 = Math.max(bx1, projected[k * 2]);
    by0 = Math.min(by0, projected[k * 2 + 1]);
    by1 = Math.max(by1, projected[k * 2 + 1]);
  }
  let offX = canvas.width / 2 - (bx0 + bx1) / 2;
  let offY = canvas.height / 2 - (by0 + by1) / 2;
  for (let k = 0; k < size * size; k++) {
    projected[k * 2] += offX;
    projected[k * 2 + 1] += offY;
  }

  // Floor at z = 0, so the surface height is readable.
  let floorPts = [
    projectSoftware(-radius, -radius, 0, cyr, syr, cxr, sxr, f, scale),
    projectSoftware(radius, -radius, 0, cyr, syr, cxr, sxr, f, scale),
    projectSoftware(radius, radius, 0, cyr, syr, cxr, sxr, f, scale),
    projectSoftware(-radius, radius, 0, cyr, syr, cxr, sxr, f, scale)
  ];
  ctx.fillStyle = "rgba(0,0,0,0.07)";
  ctx.strokeStyle = "rgba(0,0,0,0.15)";
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(floorPts[0][0] + offX, floorPts[0][1] + offY);
  for (let k = 1; k < 4; k++) {
    ctx.lineTo(floorPts[k][0] + offX, floorPts[k][1] + offY);
  }
  ctx.closePath();
  ctx.fill();
  ctx.stroke();

  // Painter's algorithm: draw quads back-to-front with flat shading.
  let quads: {depth: number, r: number, g: number, bl: number,
      shade: number, a: number, b: number, c: number, d: number}[] = [];
  let lightX = 0.4;
  let lightY = 0.5;
  let lightZ = 0.8;
  let lightLen = Math.sqrt(lightX * lightX + lightY * lightY + lightZ * lightZ);
  for (let i = 0; i < size - 1; i++) {
    for (let j = 0; j < size - 1; j++) {
      let a = j * size + i;
      let b = j * size + i + 1;
      let c = (j + 1) * size + i;
      let d = (j + 1) * size + i + 1;
      let ax = wx[b] - wx[a];
      let ay = wy[b] - wy[a];
      let az = wz[b] - wz[a];
      let bx = wx[c] - wx[a];
      let by = wy[c] - wy[a];
      let bz = wz[c] - wz[a];
      let nx = ay * bz - az * by;
      let ny = az * bx - ax * bz;
      let nz = ax * by - ay * bx;
      let nl = Math.sqrt(nx * nx + ny * ny + nz * nz);
      if (nl > 0) {
        nx /= nl;
        ny /= nl;
        nz /= nl;
      }
      let shade = 0.85 + 0.3 * Math.max(0,
          (nx * lightX + ny * lightY + nz * lightZ) / lightLen);
      let colors = softwareMesh.colors;
      quads.push({
        depth: (sz[a] + sz[b] + sz[c] + sz[d]) / 4,
        r: (colors[a * 3] + colors[b * 3] + colors[c * 3]
            + colors[d * 3]) / 4,
        g: (colors[a * 3 + 1] + colors[b * 3 + 1] + colors[c * 3 + 1]
            + colors[d * 3 + 1]) / 4,
       bl: (colors[a * 3 + 2] + colors[b * 3 + 2] + colors[c * 3 + 2]
            + colors[d * 3 + 2]) / 4,
        shade: shade,
        a: a, b: b, c: c, d: d
      });
    }
  }
  quads.sort((p, q) => q.depth - p.depth);
  for (let k = 0; k < quads.length; k++) {
    let q = quads[k];
    let r = Math.round(255 * Math.min(1, q.r * q.shade));
    let g = Math.round(255 * Math.min(1, q.g * q.shade));
    let b = Math.round(255 * Math.min(1, q.bl * q.shade));
    ctx.fillStyle = "rgb(" + r + "," + g + "," + b + ")";
    ctx.beginPath();
    ctx.moveTo(projected[q.a * 2], projected[q.a * 2 + 1]);
    ctx.lineTo(projected[q.b * 2], projected[q.b * 2 + 1]);
    ctx.lineTo(projected[q.d * 2], projected[q.d * 2 + 1]);
    ctx.lineTo(projected[q.c * 2], projected[q.c * 2 + 1]);
    ctx.closePath();
    ctx.fill();
  }

  // Training trajectory (white polyline, z slightly above the plane).
  let traj = softwareMesh.trajectory;
  if (traj != null && traj.length > 1) {
    ctx.strokeStyle = "#ffffff";
    ctx.lineWidth = 2;
    ctx.beginPath();
    for (let p = 0; p < traj.length; p++) {
      let out = projectSoftware(traj[p][0], traj[p][1], 0.15,
          cyr, syr, cxr, sxr, f, scale);
      let tx = out[0] + offX;
      let ty = out[1] + offY;
      if (p === 0) {
        ctx.moveTo(tx, ty);
      } else {
        ctx.lineTo(tx, ty);
      }
    }
    ctx.stroke();
  }

  // Minimum marker: stem from the plane up to the surface point + ring.
  let minAlpha = -radius + pickMinI / (size - 1) * span;
  let minBeta = -radius + pickMinJ / (size - 1) * span;
  let minZ = (softwareMesh.max > softwareMesh.min) ?
      (softwareMesh.grid[pickMinI][pickMinJ] - softwareMesh.min) /
      (softwareMesh.max - softwareMesh.min) * 3 : 0;
  let stemTop = projectSoftware(minAlpha, minBeta, minZ,
      cyr, syr, cxr, sxr, f, scale);
  let stemBot = projectSoftware(minAlpha, minBeta, 0,
      cyr, syr, cxr, sxr, f, scale);
  ctx.strokeStyle = "rgba(255,255,255,0.85)";
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  ctx.moveTo(stemBot[0] + offX, stemBot[1] + offY);
  ctx.lineTo(stemTop[0] + offX, stemTop[1] + offY);
  ctx.stroke();
  ctx.strokeStyle = "#ffffff";
  ctx.lineWidth = 3;
  ctx.beginPath();
  ctx.arc(stemTop[0] + offX, stemTop[1] + offY, 5, 0, 2 * Math.PI);
  ctx.stroke();
  ctx.strokeStyle = "rgba(0,0,0,0.5)";
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.arc(stemTop[0] + offX, stemTop[1] + offY, 6.5, 0, 2 * Math.PI);
  ctx.stroke();

  // Dashed connector: how far the training path still is from the minimum.
  if (traj != null && traj.length > 1) {
    let endP = traj[traj.length - 1];
    let endOut = projectSoftware(endP[0], endP[1], 0.15,
        cyr, syr, cxr, sxr, f, scale);
    let minOut = projectSoftware(minAlpha, minBeta, minZ,
        cyr, syr, cxr, sxr, f, scale);
    ctx.strokeStyle = "rgba(255,255,255,0.75)";
    ctx.setLineDash([4, 3]);
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(endOut[0] + offX, endOut[1] + offY);
    ctx.lineTo(minOut[0] + offX, minOut[1] + offY);
    ctx.stroke();
    ctx.setLineDash([]);
  }

  // u / v axis labels.
  ctx.fillStyle = "rgba(0,0,0,0.55)";
  ctx.font = "11px Roboto, sans-serif";
  let uTip = projectSoftware(radius * 0.95, 0, 0, cyr, syr, cxr, sxr, f, scale);
  let vTip = projectSoftware(0, radius * 0.95, 0, cyr, syr, cxr, sxr, f, scale);
  ctx.fillText("u", uTip[0] + offX + 4, uTip[1] + offY - 4);
  ctx.fillText("v", vTip[0] + offX + 4, vTip[1] + offY - 4);
  ctx.fillText("taller = worse", 8, 16);

  // Height reference stems from the floor up to the surface.
  ctx.strokeStyle = "rgba(0,0,0,0.14)";
  ctx.lineWidth = 1;
  for (let i = 0; i < size; i += 4) {
    for (let j = 0; j < size; j += 4) {
      let alpha = -radius + i / (size - 1) * span;
      let beta = -radius + j / (size - 1) * span;
      let z = (softwareMesh.max > softwareMesh.min) ?
          (softwareMesh.grid[i][j] - softwareMesh.min) /
          (softwareMesh.max - softwareMesh.min) * 3 : 0;
      let top = projectSoftware(alpha, beta, z, cyr, syr, cxr, sxr, f, scale);
      let bot = projectSoftware(alpha, beta, 0, cyr, syr, cxr, sxr, f, scale);
      ctx.beginPath();
      ctx.moveTo(bot[0] + offX, bot[1] + offY);
      ctx.lineTo(top[0] + offX, top[1] + offY);
      ctx.stroke();
    }
  }

  // Current weights marker (center of the plot, cyan ring) + min label.
  let centerI = Math.floor((size - 1) / 2);
  let centerJ = Math.floor((size - 1) / 2);
  let centerZ = (softwareMesh.max > softwareMesh.min) ?
      (softwareMesh.grid[centerI][centerJ] - softwareMesh.min) /
      (softwareMesh.max - softwareMesh.min) * 3 : 0;
  let centerPt = projectSoftware(0, 0, centerZ, cyr, syr, cxr, sxr, f, scale);
  ctx.strokeStyle = "#00c8ff";
  ctx.lineWidth = 2.5;
  ctx.beginPath();
  ctx.arc(centerPt[0] + offX, centerPt[1] + offY, 5, 0, 2 * Math.PI);
  ctx.stroke();
  ctx.fillStyle = "#00a2d1";
  ctx.fillText("now", centerPt[0] + offX + 8, centerPt[1] + offY + 4);
  ctx.fillStyle = "rgba(0,0,0,0.65)";
  ctx.fillText("min", stemTop[0] + offX + 8, stemTop[1] + offY + 4);

  // Trajectory start (green dot) and end (white dot) labels.
  if (traj != null && traj.length > 1) {
    let start = projectSoftware(traj[0][0], traj[0][1], 0.15,
        cyr, syr, cxr, sxr, f, scale);
    let end = projectSoftware(traj[traj.length - 1][0],
        traj[traj.length - 1][1], 0.15, cyr, syr, cxr, sxr, f, scale);
    ctx.fillStyle = "#00ff88";
    ctx.beginPath();
    ctx.arc(start[0] + offX, start[1] + offY, 4, 0, 2 * Math.PI);
    ctx.fill();
    ctx.fillStyle = "#0a7a45";
    ctx.fillText("start", start[0] + offX + 7, start[1] + offY + 4);
    ctx.fillStyle = "#ffffff";
    ctx.strokeStyle = "rgba(0,0,0,0.7)";
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.arc(end[0] + offX, end[1] + offY, 4, 0, 2 * Math.PI);
    ctx.fill();
    ctx.stroke();
    ctx.fillStyle = "rgba(0,0,0,0.65)";
    ctx.fillText("end", end[0] + offX + 7, end[1] + offY + 4);
  }

  // Hover readout uses the same projected positions as the drawn surface.
  pickPositions = projected;
}

function renderLossSurface3D() {
  if (landscapeResult == null) {
    return;
  }
  init3D();
  if (renderer3D != null && meshGroup != null) {
    scene3D.remove(meshGroup);
    meshGroup = null;
  }
  let result = landscapeResult;
  let size = result.size;
  let min = result.grid[0][0];
  let max = result.grid[0][0];
  for (let i = 0; i < size; i++) {
    for (let j = 0; j < size; j++) {
      min = Math.min(min, result.grid[i][j]);
      max = Math.max(max, result.grid[i][j]);
    }
  }
  let scale = d3.scale.linear<string, string>()
      .domain([min, (min + max) / 2, max])
      .range(["#0877bd", "#e8eaeb", "#f59322"])
      .clamp(true);
  let zRange = (max > min) ? 3 : 1;

  meshGroup = new THREE.Group();
  let positions = new Float32Array(size * size * 3);
  let colors = new Float32Array(size * size * 3);
  for (let i = 0; i < size; i++) {
    for (let j = 0; j < size; j++) {
      let alpha = -result.radius + i / (size - 1) * 2 * result.radius;
      let beta = -result.radius + j / (size - 1) * 2 * result.radius;
      let z = (max > min) ?
          (result.grid[i][j] - min) / (max - min) * zRange : 0;
      let idx = j * size + i;
      positions[idx * 3] = alpha;
      positions[idx * 3 + 1] = beta;
      positions[idx * 3 + 2] = z;
      let c = d3.rgb(scale(result.grid[i][j]));
      colors[idx * 3] = c.r / 255;
      colors[idx * 3 + 1] = c.g / 255;
      colors[idx * 3 + 2] = c.b / 255;
    }
  }
  // Fit scale: pixel-per-unit so the whole surface fills the canvas at
  // the default camera distance. Measured over both the head-on view and
  // the default rotation so it fits the initial 3D view.
  let fitCanvas = document.getElementById("landscape-3d-canvas") as
      HTMLCanvasElement;
  let fitRotX = 0.45;
  let fitRotY = -0.7;
  let maxX = 0;
  let maxY = 0;
  let f24 = 24;
  for (let i = 0; i < size; i++) {
    for (let j = 0; j < size; j++) {
      let alpha = -result.radius + i / (size - 1) * 2 * result.radius;
      let beta = -result.radius + j / (size - 1) * 2 * result.radius;
      let z = (max > min) ?
          (result.grid[i][j] - min) / (max - min) * 3 : 0;
      let persp = f24 / (f24 - z);
      maxX = Math.max(maxX, Math.abs(alpha) * persp);
      maxY = Math.max(maxY, Math.abs(beta) * persp);
      let cyr = Math.cos(fitRotY);
      let syr = Math.sin(fitRotY);
      let cxr = Math.cos(fitRotX);
      let sxr = Math.sin(fitRotX);
      let x1 = alpha * cyr + z * syr;
      let z1 = -alpha * syr + z * cyr;
      let x2 = x1;
      let y2 = beta * cxr - z1 * sxr;
      maxX = Math.max(maxX, Math.abs(x2 * persp));
      maxY = Math.max(maxY, Math.abs(y2 * persp));
    }
  }
  let fitScale = (maxX > 0 && maxY > 0) ?
      Math.min(fitCanvas.width * 0.42 / maxX,
          fitCanvas.height * 0.38 / maxY) : 100;
  softwareMesh = {
    grid: result.grid,
    size: size,
    radius: result.radius,
    min: min,
    max: max,
    colors: colors,
    trajectory: result.trajectory,
    fitScale: fitScale
  };
  // Hover-readout data.
  pickGrid = [];
  pickSize = size;
  pickRadius = 16;
  pickMinI = result.minI;
  pickMinJ = result.minJ;
  for (let i = 0; i < size; i++) {
    for (let j = 0; j < size; j++) {
      pickGrid.push(result.grid[i][j]);
    }
  }
  if (softwareMode) {
    render3D();
    return;
  }
  let indices = new Uint16Array((size - 1) * (size - 1) * 6);
  let k = 0;
  for (let i = 0; i < size - 1; i++) {
    for (let j = 0; j < size - 1; j++) {
      let a = j * size + i;
      let b = j * size + i + 1;
      let c = (j + 1) * size + i;
      let d = (j + 1) * size + i + 1;
      indices[k++] = a;
      indices[k++] = c;
      indices[k++] = b;
      indices[k++] = b;
      indices[k++] = c;
      indices[k++] = d;
    }
  }
  let geometry = new THREE.BufferGeometry();
  geometry.setIndex(new THREE.BufferAttribute(indices, 1));
  geometry.setAttribute("position",
      new THREE.BufferAttribute(positions, 3));
  geometry.setAttribute("color",
      new THREE.BufferAttribute(colors, 3));
  let material = new THREE.MeshBasicMaterial({
    vertexColors: THREE.VertexColors,
    side: THREE.DoubleSide
  });
  meshGroup.add(new THREE.Mesh(geometry, material));

  // Training trajectory: the white polyline now rides on the surface
  // (z = loss at each point) so the descent into the basin is visible.
  if (result.trajectory.length > 1) {
    let tPositions = new Float32Array(result.trajectory.length * 3);
    for (let p = 0; p < result.trajectory.length; p++) {
      tPositions[p * 3] = result.trajectory[p][0];
      tPositions[p * 3 + 1] = result.trajectory[p][1];
      let tz = (result.trajectoryLoss != null && max > min) ?
          (result.trajectoryLoss[p] - min) / (max - min) * zRange : 0.15;
      tPositions[p * 3 + 2] = Math.max(0, Math.min(zRange, tz));
    }
    let trajectoryGeometry = new THREE.BufferGeometry();
    trajectoryGeometry.setAttribute("position",
        new THREE.BufferAttribute(tPositions, 3));
    let line = new THREE.Line(trajectoryGeometry,
        new THREE.LineBasicMaterial({color: 0xffffff}));
    meshGroup.add(line);
  }

  // Marker spheres: current weights (cyan), trajectory start (green) and
  // end (white), grid minimum (ring on the surface).
  let centerI = Math.floor((size - 1) / 2);
  let centerJ = Math.floor((size - 1) / 2);
  let centerZ = (max > min) ?
      (result.grid[centerI][centerJ] - min) / (max - min) * zRange : 0;
  let centerSphere = new THREE.Mesh(
      new THREE.SphereGeometry(0.08, 16, 16),
      new THREE.MeshBasicMaterial({color: 0x00c8ff}));
  centerSphere.position.set(0, 0, centerZ);
  meshGroup.add(centerSphere);
  if (result.trajectory.length > 1) {
    let trajStartZ = (result.trajectoryLoss != null && max > min) ?
        (result.trajectoryLoss[0] - min) / (max - min) * zRange : 0.15;
    let trajEndZ = (result.trajectoryLoss != null && max > min) ?
        (result.trajectoryLoss[result.trajectoryLoss.length - 1] - min) /
        (max - min) * zRange : 0.15;
    let startSphere = new THREE.Mesh(
        new THREE.SphereGeometry(0.07, 16, 16),
        new THREE.MeshBasicMaterial({color: 0x00ff88}));
    startSphere.position.set(result.trajectory[0][0],
        result.trajectory[0][1],
        Math.max(0, Math.min(zRange, trajStartZ)));
    meshGroup.add(startSphere);
    let endSphere = new THREE.Mesh(
        new THREE.SphereGeometry(0.07, 16, 16),
        new THREE.MeshBasicMaterial({color: 0xffffff}));
    endSphere.position.set(
        result.trajectory[result.trajectory.length - 1][0],
        result.trajectory[result.trajectory.length - 1][1],
        Math.max(0, Math.min(zRange, trajEndZ)));
    meshGroup.add(endSphere);
  }
  let minAlpha = -result.radius +
      result.minI / (size - 1) * 2 * result.radius;
  let minBeta = -result.radius +
      result.minJ / (size - 1) * 2 * result.radius;
  let minZ = (max > min) ?
      (result.grid[result.minI][result.minJ] - min) / (max - min) * zRange : 0;
  let stemPositions = new Float32Array(6);
  stemPositions[0] = minAlpha;
  stemPositions[1] = minBeta;
  stemPositions[2] = 0;
  stemPositions[3] = minAlpha;
  stemPositions[4] = minBeta;
  stemPositions[5] = minZ;
  let stemGeometry = new THREE.BufferGeometry();
  stemGeometry.setAttribute("position",
      new THREE.BufferAttribute(stemPositions, 3));
  meshGroup.add(new THREE.Line(stemGeometry,
      new THREE.LineBasicMaterial({color: 0xffffff})));
  let ring = new THREE.Mesh(
      new THREE.RingGeometry(0.06, 0.11, 20),
      new THREE.MeshBasicMaterial({color: 0xffffff}));
  ring.position.set(minAlpha, minBeta, minZ + 0.02);
  meshGroup.add(ring);
  if (result.trajectory.length > 1) {
    let endP = result.trajectory[result.trajectory.length - 1];
    let connStartZ = (result.trajectoryLoss != null && max > min) ?
        (result.trajectoryLoss[result.trajectoryLoss.length - 1] - min) /
        (max - min) * zRange : 0.15;
    connStartZ = Math.max(0, Math.min(zRange, connStartZ));
    let connPositions = new Float32Array(6);
    connPositions[0] = endP[0];
    connPositions[1] = endP[1];
    connPositions[2] = connStartZ;
    connPositions[3] = minAlpha;
    connPositions[4] = minBeta;
    connPositions[5] = minZ + 0.02;
    let connGeometry = new THREE.BufferGeometry();
    connGeometry.setAttribute("position",
        new THREE.BufferAttribute(connPositions, 3));
    meshGroup.add(new THREE.Line(connGeometry,
        new THREE.LineBasicMaterial({color: 0xffffff})));
  }

  scene3D.add(meshGroup);
  meshGroup.rotation.set(rotX, rotY, 0);
  render3D();
}

function clearLandscapeCanvases() {
  let canvas2D = document.getElementById("landscape-2d-canvas") as
      HTMLCanvasElement;
  if (canvas2D != null) {
    canvas2D.getContext("2d")
        .clearRect(0, 0, canvas2D.width, canvas2D.height);
  }
  if (softwareMode) {
    softwareMesh = null;
    let canvas3D = document.getElementById("landscape-3d-canvas") as
        HTMLCanvasElement;
    if (canvas3D != null && softwareCtx != null) {
      softwareCtx.clearRect(0, 0, canvas3D.width, canvas3D.height);
    }
    return;
  }
  if (meshGroup != null && scene3D != null) {
    scene3D.remove(meshGroup);
    meshGroup = null;
    render3D();
  }
}

function autoTune() {
  if (tuningInProgress) {
    return;
  }
  if (trainData.length === 0) {
    d3.select("#tune-status").text("No training data available.");
    return;
  }
  tuningInProgress = true;
  let status = d3.select("#tune-status");
  let learningRates = [0.003, 0.01, 0.03];
  let batchSizes = [5, 10, 20];
  let epochsPerTrial = 150;
  let trials = learningRates.length * batchSizes.length;
  let trialIndex = 0;
  let best: {lr: number, batch: number, testLoss: number} = null;

  let evaluate = (net: nn.Node[][]): number => {
    // Prefer the test set; fall back to the training set when the user
    // split 100% to training (otherwise every trial would score 0 and
    // the "best" config would be arbitrary).
    let data = (testData.length > 0) ? testData : trainData;
    if (data.length === 0) {
      return 0;
    }
    let loss = 0;
    for (let i = 0; i < data.length; i++) {
      let point = data[i];
      let output = nn.forwardProp(net, constructInput(point.x, point.y, point));
      loss += nn.Errors.SQUARE.error(output, point.label);
    }
    return loss / data.length;
  };

  let runNextTrial = () => {
    if (trialIndex >= trials) {
      if (best == null) {
        status.text("Auto-tuning failed.");
        tuningInProgress = false;
        return;
      }
      // Apply the best configuration found.
      state.learningRate = best.lr;
      state.batchSize = best.batch;
      reset();
      d3.select("#learningRate").property("value", state.learningRate);
      d3.select("#batchSize").property("value", state.batchSize);
      d3.select("label[for='batchSize'] .value").text(state.batchSize);
      status.text(
        "Best: lr=" + best.lr + ", batch=" + best.batch +
        ", test loss=" + best.testLoss.toFixed(4) +
        (testData.length === 0 ?
            " (evaluated on the training set - train % is 100)" : "") + "."
      );
      tuningInProgress = false;
      return;
    }
    let lr = learningRates[Math.floor(trialIndex / batchSizes.length)];
    let batch = batchSizes[trialIndex % batchSizes.length];
    status.text(
      "Trial " + (trialIndex + 1) + "/" + trials +
      ": lr=" + lr + ", batch=" + batch + "..."
    );
    // Build a throw-away network identical in shape to the live one.
    let numInputs = constructInput(0, 0).length;
    let shape = [numInputs].concat(state.networkShape).concat([1]);
    let outputActivation = (state.problem === Problem.REGRESSION) ?
        nn.Activations.LINEAR : nn.Activations.TANH;
    let net = nn.buildNetwork(shape, state.activation, outputActivation,
        state.regularization, constructInputIds(), state.initZero);
    let step = 0;
    for (let epoch = 0; epoch < epochsPerTrial; epoch++) {
      trainData.forEach((point, i) => {
        let input = constructInput(point.x, point.y, point);
        nn.forwardProp(net, input);
        nn.backProp(net, point.label, nn.Errors.SQUARE);
        if ((i + 1) % batch === 0) {
          step++;
          nn.updateWeights(net, lr, state.regularizationRate,
              state.optimizer, step);
        }
      });
    }
    let testLoss = evaluate(net);
    if (best == null || testLoss < best.testLoss) {
      best = {lr: lr, batch: batch, testLoss: testLoss};
    }
    trialIndex++;
    setTimeout(runNextTrial, 0);
  };

  runNextTrial();
}

/**
 * Quantitative geometry &harr; generalization analysis. Trains several
 * throw-away networks with different (learning rate, batch size) configs,
 * and for each records the Hessian &lambda;max (geometry/sharpness) and the
 * generalization gap (test - train loss). Reports the Pearson correlation
 * between the two across runs.
 */
function correlateGeometryGeneralization() {
  if (correlateInProgress) {
    return;
  }
  if (trainData.length === 0) {
    d3.select("#correlate-status").text("No training data available.");
    return;
  }
  correlateInProgress = true;
  let status = d3.select("#correlate-status");
  let learningRates = [0.003, 0.01, 0.03];
  let batchSizes = [5, 20];
  let epochsPerTrial = 150;
  let trials = learningRates.length * batchSizes.length;
  let trialIndex = 0;
  let lambdaMaxes: number[] = [];
  let gaps: number[] = [];

  let evaluateLoss = (net: nn.Node[][], data: Example2D[]): number => {
    if (data.length === 0) {
      return 0;
    }
    let loss = 0;
    for (let i = 0; i < data.length; i++) {
      let point = data[i];
      let output = nn.forwardProp(net, constructInput(point.x, point.y, point));
      loss += nn.Errors.SQUARE.error(output, point.label);
    }
    return loss / data.length;
  };

  let runNextTrial = () => {
    if (trialIndex >= trials) {
      correlationResult = pearsonCorrelation(lambdaMaxes, gaps);
      if (correlationResult == null) {
        status.text("Correlation analysis failed: not enough variance " +
            "across runs to compute r.");
      } else {
        status.text(
          "Pearson r = " + correlationResult.r.toFixed(3) + " over " +
          correlationResult.n + " runs (&lambda;max vs. generalization " +
          "gap). " + (correlationResult.r < -0.3 ?
            "Negative: sharper minima generalize worse - the classic " +
            "sharpness finding (Keskar et al.)." :
          correlationResult.r > 0.3 ?
            "Positive: sharper minima generalize better on this dataset." :
            "Near zero: no clear geometry-generalization relationship here.")
        );
        updateLandscapeStats();
      }
      correlateInProgress = false;
      return;
    }
    let lr = learningRates[Math.floor(trialIndex / batchSizes.length)];
    let batch = batchSizes[trialIndex % batchSizes.length];
    status.text(
      "Run " + (trialIndex + 1) + "/" + trials +
      ": lr=" + lr + ", batch=" + batch + "..."
    );
    // Build a throw-away network identical in shape to the live one.
    let numInputs = constructInput(0, 0).length;
    let shape = [numInputs].concat(state.networkShape).concat([1]);
    let outputActivation = (state.problem === Problem.REGRESSION) ?
        nn.Activations.LINEAR : nn.Activations.TANH;
    let net = nn.buildNetwork(shape, state.activation, outputActivation,
        state.regularization, constructInputIds(), state.initZero);
    let step = 0;
    for (let epoch = 0; epoch < epochsPerTrial; epoch++) {
      trainData.forEach((point, i) => {
        let input = constructInput(point.x, point.y, point);
        nn.forwardProp(net, input);
        nn.backProp(net, point.label, nn.Errors.SQUARE);
        if ((i + 1) % batch === 0) {
          step++;
          nn.updateWeights(net, lr, state.regularizationRate,
              state.optimizer, step);
        }
      });
    }
    let trainLoss = evaluateLoss(net, trainData);
    let testLoss = evaluateLoss(net, testData);
    let spectrum = computeHessianSpectrum(net, trainData,
        (point) => constructInput(point.x, point.y, point));
    if (spectrum == null) {
      status.text("Hessian skipped: parameter count too large.");
      correlateInProgress = false;
      return;
    }
    lambdaMaxes.push(spectrum.lambdaMax);
    gaps.push(testLoss - trainLoss);
    trialIndex++;
    setTimeout(runNextTrial, 0);
  };

  runNextTrial();
}

/** Pearson correlation coefficient between two arrays of equal length. */
function pearsonCorrelation(x: number[], y: number[]): {r: number, n: number} {
  if (x.length !== y.length || x.length < 2) {
    return null;
  }
  let meanX = 0;
  let meanY = 0;
  for (let i = 0; i < x.length; i++) {
    meanX += x[i];
    meanY += y[i];
  }
  meanX /= x.length;
  meanY /= y.length;
  let cov = 0;
  let varX = 0;
  let varY = 0;
  for (let i = 0; i < x.length; i++) {
    let dx = x[i] - meanX;
    let dy = y[i] - meanY;
    cov += dx * dy;
    varX += dx * dx;
    varY += dy * dy;
  }
  if (varX === 0 || varY === 0) {
    return null;
  }
  return {r: cov / Math.sqrt(varX * varY), n: x.length};
}

/**
 * Export the current model (weights, biases, config) as a JSON download.
 * Supports reproducibility and the LearnScape Explainable-AI workflow.
 */
function exportModel() {
  if (network == null) {
    return;
  }
  let params = nn.getParams(network);
  let exportData: any = {
    model: "LearnScape-MLP",
    timestamp: new Date().toISOString(),
    seed: state.seed,
    problem: getKeyFromValue(problems, state.problem),
    activation: getKeyFromValue(activations, state.activation),
    regularization: getKeyFromValue(regularizations, state.regularization),
    optimizer: getKeyFromValue(nn.Optimizers, state.optimizer),
    regularizationRate: state.regularizationRate,
    learningRate: state.learningRate,
    batchSize: state.batchSize,
    percTrainData: state.percTrainData,
    noise: state.noise,
    networkShape: state.networkShape.slice(),
    inputIds: constructInputIds(),
    featureNames: csvMode() ? csvFeatureNames.slice() : constructInputIds(),
    labelName: csvMode() ? csvLabelName : "label",
    params: params,
    paramCount: params.length,
    trainSize: trainData.length,
    testSize: testData.length,
    lossTrain: lossTrain,
    lossTest: lossTest,
    iter: iter
  };
  let json = JSON.stringify(exportData, null, 2);
  let blob = new Blob([json], {type: "application/json"});
  let url = URL.createObjectURL(blob);
  let a = document.createElement("a");
  a.href = url;
  a.download = "learnscape-model-" + iter + ".json";
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  URL.revokeObjectURL(url);
  d3.select("#model-summary").text("Model exported (" + params.length + " params, epoch " + iter + ").");
}

/**
 * Weight-magnitude feature importance (Explainable AI).
 * For each input, sums absolute outgoing weights to the first hidden layer,
 * normalized to 0-100%.
 */
function computeFeatureImportance(): {name: string, score: number}[] {
  if (network == null || network.length < 2) {
    return [];
  }
  let inputLayer = network[0];
  let firstHidden = network[1];
  let scores: {name: string, score: number}[] = [];
  for (let i = 0; i < inputLayer.length; i++) {
    let node = inputLayer[i];
    let sum = 0;
    for (let j = 0; j < node.outputs.length; j++) {
      sum += Math.abs(node.outputs[j].weight);
    }
    let name: string;
    if (csvMode()) {
      name = csvFeatureNames[i] || node.id;
    } else {
      name = (INPUTS[node.id] != null && INPUTS[node.id].label != null) ?
          INPUTS[node.id].label : node.id;
    }
    scores.push({name: name, score: sum});
  }
  let total = 0;
  for (let i = 0; i < scores.length; i++) {
    total += scores[i].score;
  }
  if (total > 0) {
    for (let i = 0; i < scores.length; i++) {
      scores[i].score = scores[i].score / total * 100;
    }
  }
  scores.sort((a, b) => b.score - a.score);
  return scores;
}

function updateFeatureImportanceUI() {
  let el = d3.select("#feature-importance");
  let bars = d3.select("#fi-bars");
  if (el.empty() || bars.empty()) {
    return;
  }
  let scores = computeFeatureImportance();
  if (scores.length === 0) {
    el.style("display", "none");
    return;
  }
  let isVisible = el.style("display") !== "none";
  if (isVisible) {
    el.style("display", "none");
    return;
  }
  el.style("display", "block");
  bars.html("");
  for (let i = 0; i < scores.length; i++) {
    let row = bars.append("div").attr("class", "fi-bar");
    row.append("div").attr("class", "fi-name").text(scores[i].name);
    let track = row.append("div").attr("class", "fi-track");
    track.append("div").attr("class", "fi-fill")
        .style("width", scores[i].score.toFixed(1) + "%");
    row.append("div").attr("class", "fi-value")
        .text(scores[i].score.toFixed(1) + "%");
  }
}

function updateModelSummary() {
  let el = d3.select("#model-summary");
  if (el.empty()) {
    return;
  }
  if (network == null) {
    el.text("");
    return;
  }
  let params = nn.getParams(network);
  let arch = network.map(layer => layer.length).join("→");
  el.html(
      "<b>Model</b> " + arch + " · " + params.length + " params · " +
      "<b>Data</b> " + trainData.length + "/" + testData.length + " train/test · " +
      "<b>Epoch</b> " + iter + " · " +
      "<b>Loss</b> " + lossTrain.toFixed(4) + "/" + lossTest.toFixed(4)
  );
}

const BUILTIN_CLASS_NAMES: {[key: string]: [string, string]} = {
  circle: ["Inside the circle", "Outside the circle"],
  xor: ["Same signs", "Opposite signs"],
  gauss: ["Top-right blob", "Bottom-left blob"],
  spiral: ["First arm", "Second arm"]
};

/**
 * Legend for the data points on the heatmap: explains what the blue and
 * orange dots mean, using the actual classes of the loaded dataset.
 */
function updateDataLegend() {
  let el = d3.select("#data-legend");
  if (el.empty()) {
    return;
  }
  if (state.problem === Problem.REGRESSION) {
    el.html(
      "<div class='legend-entry'>" +
        "<svg class='legend-swatch' width='90' height='10'>" +
          "<rect width='90' height='10' fill='url(#gradient)'></rect>" +
        "</svg>" +
        "<span>Low value</span>" +
        "<span class='legend-arrow'>&rarr;</span>" +
        "<span>High value</span>" +
      "</div>"
    );
    return;
  }
  let blueName: string;
  let orangeName: string;
  if (csvRawData.length > 0) {
    let values: number[] = [];
    csvRawData.forEach(p => {
      if (values.indexOf(p.label) < 0) {
        values.push(p.label);
      }
    });
    values.sort((a, b) => a - b);
    let maxValue = values[values.length - 1];
    let others = values.slice(0, values.length - 1);
    blueName = "class " + maxValue;
    orangeName = (others.length <= 1) ? "class " + others[0] :
        "any other class";
  } else {
    let key = getKeyFromValue(datasets, state.dataset);
    let names = BUILTIN_CLASS_NAMES[key] || ["Blue class", "Orange class"];
    blueName = names[0];
    orangeName = names[1];
  }
  el.html(
    "<div class='legend-entry'>" +
      "<svg class='legend-swatch' width='12' height='12'>" +
        "<circle cx='6' cy='6' r='5' fill='#2c7bb6'></circle>" +
      "</svg>" +
      "<span>" + blueName + "</span>" +
    "</div>" +
    "<div class='legend-entry'>" +
      "<svg class='legend-swatch' width='12' height='12'>" +
        "<circle cx='6' cy='6' r='5' fill='#d7191c'></circle>" +
      "</svg>" +
      "<span>" + orangeName + "</span>" +
    "</div>"
  );
}

function drawDatasetThumbnails() {
  function renderThumbnail(canvas, dataGenerator) {
    let w = 100;
    let h = 100;
    canvas.setAttribute("width", w);
    canvas.setAttribute("height", h);
    let context = canvas.getContext("2d");
    let data = dataGenerator(200, 0);
    data.forEach(function(d) {
      context.fillStyle = colorScale(d.label);
      context.fillRect(w * (d.x + 6) / 12, h * (d.y + 6) / 12, 4, 4);
    });
    d3.select(canvas.parentNode).style("display", null);
  }
  d3.selectAll(".dataset").style("display", "none");

  if (state.problem === Problem.CLASSIFICATION) {
    for (let dataset in datasets) {
      let canvas: any =
          document.querySelector(`canvas[data-dataset=${dataset}]`);
      let dataGenerator = datasets[dataset];
      renderThumbnail(canvas, dataGenerator);
    }
  }
  if (state.problem === Problem.REGRESSION) {
    for (let regDataset in regDatasets) {
      let canvas: any =
          document.querySelector(`canvas[data-regDataset=${regDataset}]`);
      let dataGenerator = regDatasets[regDataset];
      renderThumbnail(canvas, dataGenerator);
    }
  }
}

function hideControls() {
  // Set display:none to all the UI elements that are hidden.
  let hiddenProps = state.getHiddenProps();
  hiddenProps.forEach(prop => {
    let controls = d3.selectAll(`.ui-${prop}`);
    if (controls.size() === 0) {
      console.warn(`0 html elements found with class .ui-${prop}`);
    }
    controls.style("display", "none");
  });

  // Also add checkbox for each hidable control in the "use it in classrom"
  // section.
  let hideControls = d3.select(".hide-controls");
  HIDABLE_CONTROLS.forEach(([text, id]) => {
    let label = hideControls.append("label")
      .attr("class", "mdl-checkbox mdl-js-checkbox mdl-js-ripple-effect");
    let input = label.append("input")
      .attr({
        type: "checkbox",
        class: "mdl-checkbox__input",
      });
    if (hiddenProps.indexOf(id) === -1) {
      input.attr("checked", "true");
    }
    input.on("change", function() {
      state.setHideProperty(id, !this.checked);
      state.serialize();
      d3.select(".hide-controls-link")
        .attr("href", window.location.href);
    });
    label.append("span")
      .attr("class", "mdl-checkbox__label label")
      .text(text);
  });
  d3.select(".hide-controls-link")
    .attr("href", window.location.href);
}

/**
 * Discretize (threshold at 0) only makes sense for classification
 * outputs in [-1, 1]; regression outputs are [0, 1]-ish and would
 * flatten to a single color.
 */
function updateDiscretizeControl() {
  let isRegression = state.problem === Problem.REGRESSION;
  d3.select("#discretize").property("disabled", isRegression);
  if (isRegression) {
    d3.select("#discretize").property("checked", false);
    state.discretize = false;
  }
}

function generateData(firstTime = false) {
  if (!firstTime) {
    // Change the seed.
    state.seed = Math.random().toFixed(5);
    state.serialize();
  }
  Math.seedrandom(state.seed);
  let numSamples = (state.problem === Problem.REGRESSION) ?
      NUM_SAMPLES_REGRESS : NUM_SAMPLES_CLASSIFY;
  let generator = state.problem === Problem.CLASSIFICATION ?
      state.dataset : state.regDataset;
  let data: Example2D[];

if (csvRawData.length > 0) {
  csvData = (state.problem === Problem.CLASSIFICATION) ?
      mapLabelsToBinary(csvRawData) : mapLabelsToUnit(csvRawData);
}
if (csvData.length > 0) {
  data = [...csvData];
} else {
  data = generator(numSamples, state.noise / 100);
}
  // Shuffle the data in-place.
  shuffle(data);
  // Split into train and test data.
  let splitIndex = Math.floor(data.length * state.percTrainData / 100);
  if (data.length > 0 && splitIndex === 0) {
    // Never leave the training set empty, otherwise the loss becomes NaN.
    splitIndex = 1;
  }
  trainData = data.slice(0, splitIndex);
  testData = data.slice(splitIndex);
  // Target the heatmap color scale at the actual label range so points
  // and the decision boundary are visible for arbitrary CSV targets
  // (classification keeps [-1, 1]; regression follows the label range).
  if (state.problem === Problem.CLASSIFICATION) {
    heatMap.setColorDomain([-1, 1]);
  } else {
    let labelMin = data.length > 0 ? data[0].label : 0;
    let labelMax = data.length > 0 ? data[0].label : 1;
    data.forEach(point => {
      labelMin = Math.min(labelMin, point.label);
      labelMax = Math.max(labelMax, point.label);
    });
    heatMap.setColorDomain([labelMin, labelMax]);
  }
  heatMap.updatePoints(trainData);
  heatMap.updateTestPoints(state.showTestData ? testData : []);
  updateDataLegend();
}

drawDatasetThumbnails();
makeGUI();
initServerTrainingPanel();
generateData(true);
reset(true);
hideControls();

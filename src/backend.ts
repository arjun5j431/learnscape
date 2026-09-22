import * as d3 from "d3";

/**
 * Frontend for the dedicated training backend (server/server.js).
 *
 * The playground's own network is hardcoded to two canvas coordinates,
 * so real CSVs (multi-column, categorical, regression targets) cannot be
 * trained in the browser. This module talks to the Node backend over
 * HTTP:
 *
 *   POST /api/preview - parse + analyze the CSV (column stats, outliers,
 *                       warnings) so the user can pick the target column.
 *   POST /api/train  - preprocess with all features, train with the
 *                      hand-rolled network, return loss curves, metrics
 *                      and sample predictions.
 *
 * The backend is served together with dist/ on port 3001
 * (`npm run serve-backend`). When the page is served from another port,
 * requests go to http://localhost:3001.
 */

const BACKEND_BASE = (window.location.port === "3001") ?
    "" : "http://localhost:3001";

/** Local copy of the last preview response (used by the train request). */
let serverPreview: any = null;
let serverCsvText: string = null;

interface BackendRequest {
  csv: string;
  targetColumn: string;
  problem: string;
  hiddenLayers: number[];
  activation: string;
  optimizer: string;
  learningRate: number;
  batchSize: number;
  epochs: number;
  trainRatio: number;
}

/** POST a JSON payload to a backend endpoint via XMLHttpRequest. */
function postJSON(url: string, payload: any,
    onSuccess: (response: any) => void, onError: (message: string) => void) {
  const request = new XMLHttpRequest();
  request.open("POST", BACKEND_BASE + url, true);
  request.setRequestHeader("Content-Type", "application/json");
  request.onreadystatechange = () => {
    if (request.readyState !== XMLHttpRequest.DONE) {
      return;
    }
    let response: any = null;
    try {
      response = JSON.parse(request.responseText);
    } catch (e) {
      onError("Backend returned an invalid response (HTTP " +
          request.status + "). Is the backend running? " +
          "Run `npm run serve-backend`.");
      return;
    }
    if (request.status >= 200 && request.status < 300 && response.ok) {
      onSuccess(response);
    } else {
      onError(response.error || ("Request failed (HTTP " +
          request.status + ")."));
    }
  };
  request.onerror = () => {
    onError("Could not reach the backend at " + BACKEND_BASE +
        ". Start it with `npm run serve-backend`.");
  };
  request.send(JSON.stringify(payload));
}

/** Read a selected file's text (used for the CSV file input). */
function readFileText(file: File, onDone: (text: string) => void,
    onError: (message: string) => void) {
  const reader = new FileReader();
  reader.onload = () => {
    onDone(reader.result as string);
  };
  reader.onerror = () => {
    onError("Could not read the selected file.");
  };
  reader.readAsText(file);
}

/** Turn a comma-separated layers string like "4,2" into [4, 2]. */
function parseLayers(value: string): number[] {
  return value.split(",")
    .map(part => parseInt(part.trim(), 10))
    .filter(layer => isFinite(layer) && layer > 0)
    .slice(0, 6);
}

/** Number formatting helpers for the results view. */
function formatNumber(value: number, digits: number): string {
  if (!isFinite(value)) {
    return "--";
  }
  return value.toFixed(digits);
}

function formatBigNumber(value: number): string {
  if (!isFinite(value)) {
    return "--";
  }
  if (Math.abs(value) >= 10000) {
    return value.toExponential(2);
  }
  return value.toFixed(3);
}

/** Update the panel status line. */
function setStatus(selector: string, text: string) {
  d3.select(selector).text(text);
}

/** Reset the panel to its empty state. */
function clearPanel() {
  serverPreview = null;
  serverCsvText = null;
  setStatus("#server-csv-status", "No CSV loaded.");
  d3.select("#server-suggestion").style("display", "none").html("");
  d3.select("#server-config").style("display", "none");
  d3.select("#server-train-button").property("disabled", true);
  d3.select("#server-results").html("");
}

/** Populate the target-column dropdown from the preview response. */
function populateTargetColumn(preview: any) {
  const select = d3.select("#server-target-column");
  const previous = select.property("value") as string;
  select.html("");
  preview.headers.forEach((name: string) => {
    select.append("option").attr("value", name).text(name);
  });
  // Keep the user's selection when possible; otherwise default to the
  // last column (matches the CSV convention).
  const selected = (previous != null &&
      preview.headers.indexOf(previous) >= 0) ?
      previous : preview.headers[preview.headers.length - 1];
  select.property("value", selected);
}

/** Show column stats from the preview as a small table. */
function renderColumnStats(preview: any) {
  const table = d3.select("#server-results").append("table")
    .attr("class", "server-table");
  table.append("caption")
    .text("Columns (" + preview.rows.toLocaleString() + " rows)");
  const header = table.append("thead").append("tr");
  ["Column", "Type", "Distinct", "Missing", "Min", "Max", "Mean"]
    .forEach(name => header.append("th").text(name));
  const body = table.append("tbody");
  preview.columns.forEach((column: any) => {
    const row = body.append("tr");
    row.append("td").text(column.name);
    row.append("td").text(column.type);
    row.append("td").text(column.distinct);
    row.append("td").text(column.missing);
    row.append("td").text(column.min == null ? "--" :
        formatBigNumber(column.min));
    row.append("td").text(column.max == null ? "--" :
        formatBigNumber(column.max));
    row.append("td").text(column.mean == null ? "--" :
        formatBigNumber(column.mean));
  });
}

/** Show a warning/outlier list in the results area. */
function renderWarnings(warnings: string[]) {
  if (warnings.length === 0) {
    return;
  }
  const list = d3.select("#server-results").append("div")
    .attr("class", "server-warnings");
  list.append("h5").text("Warnings");
  warnings.forEach(warning => {
    list.append("div").attr("class", "server-warning").text(warning);
  });
}

/**
 * Show the backend's suggested problem type (regression vs binary vs
 * multi-class classification) with its justification. Every field is
 * guarded so an older backend response can never break the render.
 */
function renderSuggestion(preview: any) {
  const box = d3.select("#server-suggestion");
  box.html("").style("display", "none");

  const problem: string = (preview.suggestedProblem === "regression") ?
      "regression" : "classification";
  const kind: string = preview.suggestedProblemKind;
  let label = "Classification";
  if (problem === "regression") {
    label = "Regression";
  } else if (kind === "multi-class-classification") {
    label = "Multi-class classification";
  } else if (kind === "binary-classification") {
    label = "Binary classification";
  }

  box.append("div").attr("class", "server-suggestion-title")
    .text("Suggested problem type: " + label);

  const classCount: number = preview.suggestedClassCount;
  const extras: string[] = [];
  if (isFinite(classCount) && classCount > 0) {
    extras.push(classCount + (classCount === 1 ?
        " distinct target value" : " distinct target values"));
  }
  const reason: string = preview.suggestedReason || "";
  if (reason !== "") {
    extras.push(reason);
  }
  if (extras.length > 0) {
    box.append("div").attr("class", "server-suggestion-reason")
      .text(extras.join(" — "));
  }
  if (problem === "classification") {
    box.append("div").attr("class", "server-suggestion-note")
      .text("Multi-class targets are trained as binary one-vs-rest " +
          "(most frequent class = +1). Switch the Problem type below " +
          "to override the suggestion.");
  }
  box.style("display", "block");
}

/** Render the training report: metrics, loss curves, predictions. */
function renderTrainingReport(response: any) {
  const report = response.training;
  const results = d3.select("#server-results");
  results.html("");

  // Metrics chips.
  const chips = results.append("div").attr("class", "server-metrics");
  const metricValues: {[key: string]: number} = report.metrics;
  const metricKeys = Object.keys(metricValues).filter(key =>
    key !== "confusion");
  metricKeys.forEach(key => {
    const chip = chips.append("div").attr("class", "server-metric-chip");
    chip.append("div").attr("class", "server-metric-name").text(key);
    chip.append("div").attr("class", "server-metric-value")
      .text(formatNumber(metricValues[key], 4));
  });
  const lossChip = chips.append("div").attr("class", "server-metric-chip");
  lossChip.append("div").attr("class", "server-metric-name")
    .text("final train/test loss");
  lossChip.append("div").attr("class", "server-metric-value")
    .text(formatNumber(report.finalTrainLoss, 4) + " / " +
        formatNumber(report.finalTestLoss, 4));

  // Training summary line.
  results.append("p").attr("class", "server-summary").text(
    "Network " + report.shape.join(" × ") + " · activation " +
    report.activation + " · optimizer " + report.optimizer + " · lr " +
    report.learningRate + " · batch " + report.batchSize + " · " +
    report.epochsTrained + " epochs · " + report.trainSize +
    " train / " + report.testSize + " test samples · " +
    report.trainingTimeMs + " ms");

  // Loss curve.
  const curve = results.append("div").attr("class", "server-curve");
  curve.append("h5").text("Loss per epoch (train vs test)");
  renderLossCurve(curve, report);

  // Predictions table.
  const preds = results.append("div").attr("class", "server-predictions");
  preds.append("h5").text("Sample predictions (test set, original scale)");
  const table = preds.append("table").attr("class", "server-table");
  const header = table.append("thead").append("tr");
  ["Row", "Actual", "Predicted"].forEach(name =>
    header.append("th").text(name));
  const body = table.append("tbody");
  report.predictions.forEach((prediction: any) => {
    const row = body.append("tr");
    row.append("td").text(prediction.index + 1);
    row.append("td").text(formatBigNumber(prediction.actual));
    row.append("td").text(formatBigNumber(prediction.predicted));
  });

  renderColumnStats(response);
  renderWarnings(response.warnings);
}

/** Draw the train/test loss curves with d3 v3 line charts. */
function renderLossCurve(container: any, report: any) {
  const width = 480;
  const height = 160;
  const margin = {top: 10, right: 10, bottom: 22, left: 42};
  const svg = container.append("svg")
    .attr("width", width)
    .attr("height", height);

  const epochs = report.lossTrain.length;
  const allLoss = report.lossTrain.concat(report.lossTest);
  let maxLoss = 0;
  allLoss.forEach(loss => {
    if (isFinite(loss) && loss > maxLoss) {
      maxLoss = loss;
    }
  });
  if (maxLoss === 0) {
    maxLoss = 1;
  }

  const xScale = d3.scale.linear()
    .domain([0, Math.max(1, epochs - 1)])
    .range([margin.left, width - margin.right]);
  const yScale = d3.scale.linear()
    .domain([0, maxLoss])
    .range([height - margin.bottom, margin.top]);

  const line: any = d3.svg.line()
    .x((d: any, i: number) => xScale(i))
    .y((d: any) => yScale(d));

  svg.append("g").attr("class", "server-axis").append("g")
    .attr("transform", "translate(0," + (height - margin.bottom) + ")")
    .call(d3.svg.axis().scale(xScale).ticks(6).orient("bottom"));
  svg.append("g").attr("class", "server-axis").append("g")
    .attr("transform", "translate(" + margin.left + ",0)")
    .call(d3.svg.axis().scale(yScale).ticks(5).orient("left"));

  const paths = [
    {label: "train", data: report.lossTrain, color: "#f59322"},
    {label: "test", data: report.lossTest, color: "#0877bd"}
  ];
  paths.forEach(series => {
    svg.append("path")
      .datum(series.data)
      .attr("d", line)
      .attr("fill", "none")
      .attr("stroke", series.color)
      .attr("stroke-width", 1.5);
    svg.append("text")
      .attr("x", width - margin.right - 60)
      .attr("y", series.label === "train" ? 16 : 30)
      .attr("fill", series.color)
      .style("font-size", "11px")
      .text(series.label);
  });
}

/** Assemble the /api/train payload from the current UI state. */
function buildTrainRequest(): BackendRequest {
  const layers = parseLayers(
    (d3.select("#server-layers").property("value") as string) || "4,2");
  return {
    csv: serverCsvText,
    targetColumn: d3.select("#server-target-column").property("value"),
    problem: d3.select("#server-problem").property("value"),
    hiddenLayers: layers,
    activation: d3.select("#server-activation").property("value"),
    optimizer: d3.select("#server-optimizer").property("value"),
    learningRate: parseFloat(d3.select("#server-lr").property("value")),
    batchSize: parseInt(d3.select("#server-batch").property("value"), 10),
    epochs: parseInt(d3.select("#server-epochs").property("value"), 10),
    trainRatio: parseInt(d3.select("#server-train-ratio").property("value"),
        10) / 100
  };
}

/** Upload a CSV file for preview and populate the panel. */
function loadCsvForPreview(file: File) {
  setStatus("#server-csv-status", "Uploading " + file.name + "...");

  readFileText(file, csvText => {
    serverCsvText = csvText;
    previewCsv(csvText);
  }, message => {
    setStatus("#server-csv-status", "Error: " + message);
  });
}

/** Send the CSV to /api/preview and render the column analysis. */
function previewCsv(csvText: string) {
  const targetColumn = d3.select("#server-target-column").property("value");
  const payload: any = {csv: csvText};
  if (targetColumn != null && targetColumn !== "") {
    payload.targetColumn = targetColumn;
  }
  postJSON("/api/preview", payload, preview => {
    serverPreview = preview;
    populateTargetColumn(preview);
    d3.select("#server-problem").property("value",
        preview.suggestedProblem === "regression" ?
        "regression" : "classification");
    d3.select("#server-config").style("display", "block");
    d3.select("#server-train-button").property("disabled", false);
    d3.select("#server-results").html("");
    const status = "Loaded " + preview.rows.toLocaleString() +
        " rows · " + preview.columns.length + " columns" +
        (preview.outliers.length > 0 ?
            " · " + preview.outliers.length + " outliers flagged" : "");
    setStatus("#server-csv-status", status);
    renderSuggestion(preview);
    renderColumnStats(preview);
    renderWarnings(preview.warnings);
  }, message => {
    setStatus("#server-csv-status", "Error: " + message);
  });
}

/** Bind all UI events for the server-training panel. */
export function initServerTrainingPanel() {
  d3.select("#server-train-button").property("disabled", true);
  clearPanel();

  d3.select("#server-load-csv").on("click", () => {
    const input = document.getElementById("server-csv-file") as
        HTMLInputElement;
    if (input == null || input.files == null || input.files.length === 0) {
      setStatus("#server-csv-status", "Please select a CSV file first.");
      return;
    }
    loadCsvForPreview(input.files[0]);
  });

  // Changing the target column re-analyzes the CSV (outliers exclude the
  // target, and the suggested problem follows the target's cardinality).
  d3.select("#server-target-column").on("change", () => {
    if (serverCsvText != null) {
      previewCsv(serverCsvText);
    }
  });

  d3.select("#server-clear-csv").on("click", () => {
    clearPanel();
    const input = document.getElementById("server-csv-file") as
        HTMLInputElement;
    if (input != null) {
      input.value = "";
    }
  });

  d3.select("#server-train-button").on("click", () => {
    if (serverCsvText == null) {
      return;
    }
    const request = buildTrainRequest();
    if (request.hiddenLayers.length === 0) {
      setStatus("#server-status", "Invalid hidden layers: use e.g. 4,2");
      return;
    }
    setStatus("#server-status",
        "Training on server (this can take a while)...");
    d3.select("#server-train-button").property("disabled", true);

    postJSON("/api/train", request, response => {
      d3.select("#server-train-button").property("disabled", false);
      setStatus("#server-status", "Training finished.");
      renderTrainingReport(response);
    }, message => {
      d3.select("#server-train-button").property("disabled", false);
      setStatus("#server-status", "Error: " + message);
    });
  });
}
"use strict";

/**
 * Dedicated training backend for the Neural Network Loss Landscape
 * Explorer.
 *
 * Zero-dependency Node.js HTTP server (built-in http module) that:
 *
 *   - Serves the built frontend from dist/ (same static content as
 *     `npm run serve`, so the app + backend share one port).
 *   - POST /api/preview — parse a CSV and report column types, stats,
 *     outliers and data-quality warnings without training.
 *   - POST /api/train — preprocess the CSV (arbitrary feature count,
 *     chosen target column, categorical encoding, normalization) and
 *     train the hand-rolled network (server/nn.js) with full optimizer
 *     support, returning per-epoch loss curves, metrics and predictions.
 *   - GET /api/health — liveness probe.
 *
 * Run with: `npm run serve-backend` (builds, then `node server/server.js`).
 * Default port: 3001 (override with PORT env var).
 */

const http = require("http");
const fs = require("fs");
const path = require("path");
const preprocess = require("./preprocess.js");
const trainer = require("./train.js");

const PORT = Number(process.env.PORT) || 3001;
const DIST_DIR = path.join(__dirname, "..", "dist");
const MAX_BODY_BYTES = 30 * 1024 * 1024; // 30 MB

/** Numeric targets with more distinct values than this are regression. */
const REGRESSION_MIN_DISTINCT = 30;

const MIME_TYPES = {
  ".html": "text/html; charset=utf-8",
  ".js": "application/javascript; charset=utf-8",
  ".css": "text/css; charset=utf-8",
  ".json": "application/json; charset=utf-8",
  ".map": "application/json; charset=utf-8",
  ".png": "image/png",
  ".svg": "image/svg+xml",
  ".jpg": "image/jpeg",
  ".jpeg": "image/jpeg",
  ".gif": "image/gif",
  ".ico": "image/x-icon",
  ".txt": "text/plain; charset=utf-8",
  ".woff": "font/woff",
  ".woff2": "font/woff2",
  ".ttf": "font/ttf"
};

function sendJSON(res, statusCode, payload) {
  const body = JSON.stringify(payload);
  res.writeHead(statusCode, {
    "Content-Type": "application/json; charset=utf-8",
    "Content-Length": Buffer.byteLength(body),
    "Access-Control-Allow-Origin": "*",
    "Access-Control-Allow-Headers": "Content-Type",
    "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
    "Cache-Control": "no-store"
  });
  res.end(body);
}

function sendError(res, statusCode, message) {
  sendJSON(res, statusCode, {ok: false, error: message});
}

/** Read the request body as a UTF-8 string, enforcing the size limit. */
function readBody(req) {
  return new Promise((resolve, reject) => {
    const chunks = [];
    let total = 0;

    req.on("data", chunk => {
      total += chunk.length;
      if (total > MAX_BODY_BYTES) {
        reject(new Error("Request body exceeds the 30 MB limit."));
        req.destroy();
        return;
      }
      chunks.push(chunk);
    });

    req.on("end", () => {
      resolve(Buffer.concat(chunks).toString("utf8"));
    });

    req.on("error", reject);
  });
}

function parseJSONBody(body) {
  if (body.trim() === "") {
    throw new Error("Empty request body: expected JSON.");
  }
  return JSON.parse(body);
}

/** Parse hidden layers from either [4, 2] or "4,2" input. */
function parseHiddenLayers(value) {
  if (value == null) {
    return [4, 2];
  }
  if (Array.isArray(value)) {
    const layers = value.map(layer => Math.max(1, Math.floor(Number(layer))));
    return layers.slice(0, 6);
  }
  const layers = String(value)
    .split(",")
    .map(part => Math.max(1, Math.floor(Number(part.trim()))))
    .filter(layer => isFinite(layer));
  return layers.length > 0 ? layers.slice(0, 6) : [4, 2];
}

/** Serve a static file from dist/ (falling back to index.html). */
function serveStatic(req, res) {
  let urlPath = decodeURIComponent(req.url.split("?")[0]);
  if (urlPath === "/") {
    urlPath = "/index.html";
  }

  const filePath = path.normalize(path.join(DIST_DIR, urlPath));
  if (!filePath.startsWith(DIST_DIR)) {
    sendError(res, 403, "Forbidden path.");
    return;
  }

  fs.readFile(filePath, (err, data) => {
    if (err) {
      if (err.code === "ENOENT") {
        sendError(res, 404, "Not found: " + urlPath);
      } else {
        sendError(res, 500, "Failed to read " + urlPath + ".");
      }
      return;
    }
    const ext = path.extname(filePath).toLowerCase();
    res.writeHead(200, {
      "Content-Type": MIME_TYPES[ext] || "application/octet-stream",
      "Content-Length": data.length
    });
    res.end(data);
  });
}

/** POST /api/preview — analyze a CSV without training. */
function handlePreview(req, res, body) {
  const params = parseJSONBody(body);

  // Target column is optional for previews; default to the last column
  // (the CSV convention) when the user has not chosen one yet.
  let targetColumn = params.targetColumn;
  if (typeof targetColumn !== "string" || targetColumn === "") {
    try {
      targetColumn = preprocess.parseCSV(params.csv)[0].slice(-1)[0];
    } catch (error) {
      sendError(res, 400, "Preview failed: " + error.message);
      return;
    }
  }

  // Guess whether the target is a classification or regression target:
  // a numeric target with many distinct values is almost certainly
  // regression, so class-balance warnings would be misleading. The guess
  // also reports the classification kind (binary vs multi-class) and a
  // human-readable reason shown in the panel's suggestion box.
  const guess = guessProblem(params.csv, targetColumn);
  const problem = guess.problem;
  const result = preprocess.preprocess(
    params.csv, targetColumn, params.featureColumns, problem);

  sendJSON(res, 200, {
    ok: true,
    rows: result.rows,
    headers: result.headers,
    columns: result.columnInfo,
    outliers: result.outliers,
    warnings: result.warnings,
    preview: result.preview,
    featureNames: result.featureNames,
    suggestedProblem: problem,
    suggestedProblemKind: guess.kind,
    suggestedClassCount: guess.classCount,
    suggestedReason: guess.reason
  });
}

/** Count distinct non-empty values in a string array. */
function countDistinct(values) {
  const distinct = {};
  values.forEach(value => {
    distinct[value] = true;
  });
  return Object.keys(distinct).length;
}

/**
 * Guess the problem type from the target column and explain the choice.
 *
 * Numeric targets with more than REGRESSION_MIN_DISTINCT distinct values
 * are treated as regression (a continuous quantity). Everything else is
 * classification, split into binary (<= 2 classes) vs multi-class
 * (> 2 classes) so the panel can tell the user which kind fits.
 *
 * @return {Object} {problem, kind, classCount, reason} — problem is
 *   "regression" or "classification" (used by the preprocessing), kind
 *   is "regression" | "binary-classification" | "multi-class-classification"
 *   (display label), classCount is the number of distinct target values
 *   and reason is the human-readable justification.
 */
function guessProblem(csvText, targetColumn) {
  const fallback = {
    problem: "classification",
    kind: "classification",
    classCount: 0,
    reason: "Could not analyze the target column."
  };
  try {
    const rows = preprocess.parseCSV(csvText);
    const headers = rows[0];
    const labelIndex = headers.indexOf(targetColumn);
    if (labelIndex < 0) {
      return {
        problem: "classification",
        kind: "classification",
        classCount: 0,
        reason: "Target column '" + targetColumn +
            "' was not found in the header."
      };
    }
    const values = rows.slice(1).map(row => row[labelIndex]).filter(
      value => value !== "");
    if (values.length === 0) {
      return {
        problem: "classification",
        kind: "classification",
        classCount: 0,
        reason: "Target column '" + targetColumn + "' has no values."
      };
    }

    const distinct = countDistinct(values);

    if (!preprocess.isNumericColumn(values)) {
      const kind = distinct > 2 ?
          "multi-class-classification" : "binary-classification";
      return {
        problem: "classification",
        kind,
        classCount: distinct,
        reason: "Target '" + targetColumn + "' is categorical with " +
            distinct + " distinct value" + (distinct === 1 ? "" : "s") +
            " — " + (kind === "binary-classification" ?
            "binary classification" : "multi-class classification") +
            " fits this dataset best."
      };
    }

    if (distinct > REGRESSION_MIN_DISTINCT) {
      return {
        problem: "regression",
        kind: "regression",
        classCount: distinct,
        reason: "Target '" + targetColumn + "' is numeric with " + distinct +
            " distinct values (a continuous quantity) — this dataset is " +
            "more suitable for regression than classification."
      };
    }

    if (distinct <= 1) {
      return {
        problem: "classification",
        kind: "classification",
        classCount: distinct,
        reason: "Target '" + targetColumn + "' has only " + distinct +
            " distinct value — a constant target; no model can learn " +
            "meaningfully from it."
      };
    }

    // Numeric with few distinct values: ambiguous. Report the class count
    // so the panel can label it binary vs multi-class classification.
    const kind = distinct > 2 ?
        "multi-class-classification" : "binary-classification";
    return {
      problem: "classification",
      kind,
      classCount: distinct,
      reason: "Target '" + targetColumn + "' is numeric with " + distinct +
          " distinct values — treat it as " +
          (kind === "binary-classification" ?
          "binary classification" : "multi-class classification") +
          " (or regression if the values form a discrete scale)."
    };
  } catch (error) {
    return fallback;
  }
}

/** POST /api/train — preprocess + train the network. */
function handleTrain(req, res, body) {
  const params = parseJSONBody(body);

  if (typeof params.csv !== "string" || params.csv.trim() === "") {
    sendError(res, 400, "Missing 'csv' field.");
    return;
  }
  if (typeof params.targetColumn !== "string" ||
      params.targetColumn === "") {
    sendError(res, 400, "Missing 'targetColumn' field.");
    return;
  }

  const problem = params.problem === "regression" ?
      "regression" : "classification";

  const result = preprocess.preprocess(
    params.csv, params.targetColumn, params.featureColumns, problem);

  const options = {
    problem,
    hiddenLayers: parseHiddenLayers(params.hiddenLayers),
    activation: params.activation || "tanh",
    optimizer: params.optimizer || "sgd",
    learningRate: params.learningRate,
    batchSize: params.batchSize,
    epochs: params.epochs,
    trainRatio: params.trainRatio,
    regularizationRate: params.regularizationRate
  };

  const report = trainer.train(result, options);

  sendJSON(res, 200, {
    ok: true,
    rows: result.rows,
    labelName: result.labelName,
    labelClassNames: result.labelClassNames,
    featureNames: result.featureNames,
    columns: result.columnInfo,
    outliers: result.outliers,
    warnings: result.warnings.concat(report.warnings),
    training: report
  });
}

const server = http.createServer((req, res) => {
  // CORS preflight.
  if (req.method === "OPTIONS") {
    res.writeHead(204, {
      "Access-Control-Allow-Origin": "*",
      "Access-Control-Allow-Headers": "Content-Type",
      "Access-Control-Allow-Methods": "GET, POST, OPTIONS"
    });
    res.end();
    return;
  }

  const urlPath = req.url.split("?")[0];

  if (req.method === "GET" && urlPath === "/api/health") {
    sendJSON(res, 200, {ok: true, service: "deep-playground-backend"});
    return;
  }

  if (req.method === "POST" && urlPath === "/api/preview") {
    readBody(req).then(body => {
      try {
        handlePreview(req, res, body);
      } catch (error) {
        sendError(res, 400, "Preview failed: " + error.message);
      }
    }).catch(error => {
      sendError(res, 400, error.message);
    });
    return;
  }

  if (req.method === "POST" && urlPath === "/api/train") {
    readBody(req).then(body => {
      try {
        handleTrain(req, res, body);
      } catch (error) {
        sendError(res, 400, "Training failed: " + error.message);
      }
    }).catch(error => {
      sendError(res, 400, error.message);
    });
    return;
  }

  if (req.method === "GET") {
    serveStatic(req, res);
    return;
  }

  sendError(res, 405, "Method not allowed.");
});

server.listen(PORT, "127.0.0.1", () => {
  console.log("Deep Playground backend listening on http://127.0.0.1:" +
      PORT + " (serving dist/ + /api)");
});
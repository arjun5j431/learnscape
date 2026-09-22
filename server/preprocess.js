"use strict";

/**
 * Server-side CSV preprocessing for the dedicated training backend.
 *
 * Unlike the browser pipeline (which is hardcoded to 2 features mapped
 * onto a 2D canvas), this module supports arbitrary numbers of feature
 * columns, arbitrary target columns, categorical encoding, missing-value
 * imputation, and both classification and regression label encodings.
 *
 * Zero-dependency CommonJS (Node >= 10).
 */

/** Number of preview rows returned in /api/preview responses. */
const PREVIEW_ROWS = 5;

/** Outlier z-score threshold (robust median/MAD). */
const Z_SCORE_THRESHOLD = 3;
const MAD_Z_FACTOR = 0.6745;

/** Hard cap on classification classes before one-vs-rest mapping. */
const MAX_CLASSES_BINARY = 2;

/**
 * Parse CSV text into rows (header first). Mirrors the browser parser:
 * trims whitespace, requires a header and at least one data row, and
 * throws on rows whose column count differs from the header.
 */
function parseCSV(csvText) {
  const lines = String(csvText || "")
    .replace(/\r\n/g, "\n")
    .split("\n")
    .map(line => line.trim())
    .filter(line => line.length > 0);

  if (lines.length < 2) {
    throw new Error("CSV must contain a header and at least one row.");
  }

  const rows = lines.map(line => line.split(",").map(value => value.trim()));
  const numColumns = rows[0].length;

  rows.slice(1).forEach((row, index) => {
    if (row.length !== numColumns) {
      throw new Error(
        "Invalid CSV row at line " + (index + 2) +
        ": expected " + numColumns + " columns, got " +
        row.length + "."
      );
    }
  });

  return rows;
}

/** Is every non-empty value in the column a finite number? */
function isNumericColumn(values) {
  return values.every(value => {
    if (value === "") {
      return true;
    }
    return isFinite(Number(value));
  });
}

/** Convert a string column to numbers (numeric or first-seen encoding). */
function convertColumn(values) {
  const numericValues = values.map(value => {
    if (value === "") {
      return NaN;
    }
    const numberValue = Number(value);
    return isFinite(numberValue) ? numberValue : NaN;
  });

  const isNumeric = numericValues.every(value => !isNaN(value));

  if (isNumeric) {
    const validValues = numericValues.filter(value => !isNaN(value));
    const mean = validValues.reduce((sum, value) => sum + value, 0) /
        validValues.length;
    return numericValues.map(value => (isNaN(value) ? mean : value));
  }

  // Categorical: encode in first-seen order, missing -> "Unknown".
  const mapping = {};
  let nextValue = 0;
  const cleaned = values.map(value => (value === "" ? "Unknown" : value));
  return cleaned.map(value => {
    if (!(value in mapping)) {
      mapping[value] = nextValue++;
    }
    return mapping[value];
  });
}

/** Min-max normalize a column to [0, 1]; constant columns become 0. */
function normalize(values) {
  let min = Infinity;
  let max = -Infinity;
  for (let i = 0; i < values.length; i++) {
    if (values[i] < min) {
      min = values[i];
    }
    if (values[i] > max) {
      max = values[i];
    }
  }
  if (max === min) {
    return values.map(() => 0);
  }
  return values.map(value => (value - min) / (max - min));
}

/** Robust median/MAD z-scores: |z| > 3 flags an outlier cell. */
function detectOutliers(columns, columnNames, rowCount) {
  const outliers = [];

  columns.forEach((column, columnIndex) => {
    const finite = column.filter(value => isFinite(value));
    if (finite.length === 0) {
      return;
    }

    const sorted = finite.slice().sort((a, b) => a - b);
    const median = sorted[Math.floor(sorted.length / 2)];
    const deviations = finite
      .map(value => Math.abs(value - median))
      .sort((a, b) => a - b);
    const mad = deviations[Math.floor(deviations.length / 2)];

    if (mad === 0) {
      // Degenerate column: fall back to mean/std.
      const mean = finite.reduce((sum, value) => sum + value, 0) /
          finite.length;
      const variance = finite.reduce(
        (sum, value) => sum + (value - mean) * (value - mean),
        0
      ) / finite.length;
      const std = Math.sqrt(variance);
      if (std === 0) {
        return;
      }
      column.forEach((value, rowIndex) => {
        if (isFinite(value) && Math.abs(value - mean) / std > Z_SCORE_THRESHOLD) {
          outliers.push({
            column: columnNames[columnIndex],
            row: rowIndex + 2,
            value,
            zScore: Math.abs(value - mean) / std
          });
        }
      });
      return;
    }

    column.forEach((value, rowIndex) => {
      if (!isFinite(value)) {
        return;
      }
      const zScore = MAD_Z_FACTOR * (value - median) / mad;
      if (zScore > Z_SCORE_THRESHOLD) {
        outliers.push({
          column: columnNames[columnIndex],
          row: rowIndex + 2,
          value,
          zScore
        });
      }
    });
  });

  return outliers;
}

/** Summarize each column for the /api/preview response. */
function describeColumns(headers, numericalColumns, rawRows, featureIndices) {
  return featureIndices.map((colIndex, i) => {
    const values = numericalColumns[colIndex];
    let min = null;
    let max = null;
    let mean = null;
    let missing = 0;
    const distinct = {};
    let constant = true;

    for (let r = 0; r < values.length; r++) {
      const value = values[r];
      if (rawRows[r][colIndex] === "") {
        missing++;
      }
      distinct[value] = true;
      if (isFinite(value)) {
        if (min === null || value < min) {
          min = value;
        }
        if (max === null || value > max) {
          max = value;
        }
      }
      if (r > 0 && value !== values[r - 1]) {
        constant = false;
      }
    }

    if (values.length > 0) {
      mean = values.reduce((sum, value) => sum + (isFinite(value) ? value : 0), 0) /
          values.length;
    }

    return {
      name: headers[colIndex],
      type: isNumericColumn(
        rawRows.map(row => row[colIndex])
      ) ? "numeric" : "categorical",
      missing,
      distinct: Object.keys(distinct).length,
      min,
      max,
      mean,
      constant
    };
  });
}

/** Data-quality warnings: missing labels, class imbalance, constants. */
function buildWarnings(headers, numericalColumns, rawRows, featureIndices,
    labelIndex, labelClassNames, problem) {
  const warnings = [];

  // Missing label cells.
  let badLabels = 0;
  for (let r = 0; r < rawRows.length; r++) {
    const value = rawRows[r][labelIndex];
    if (value === "" || !isFinite(Number(value))) {
      badLabels++;
    }
  }
  if (badLabels > 0) {
    warnings.push(
      badLabels + " label value" + (badLabels === 1 ? " was" : "s were") +
      " missing or non-numeric and " +
      (badLabels === 1 ? "was" : "were") + " mean-filled."
    );
  }

  // Class imbalance (only meaningful for classification targets).
  const labelValues = numericalColumns[labelIndex];
  const counts = {};
  for (let i = 0; i < labelValues.length; i++) {
    const key = labelValues[i];
    counts[key] = (counts[key] || 0) + 1;
  }
  const classSizes = Object.keys(counts).map(key => counts[key]);
  if (problem === "classification" && classSizes.length > 1) {
    const maxClass = Math.max.apply(null, classSizes);
    const minClass = Math.min.apply(null, classSizes);
    if (minClass > 0 && maxClass / minClass >= 2) {
      warnings.push(
        "Imbalanced classes: largest has " + maxClass + " samples, " +
        "smallest " + minClass + " (ratio " +
        (maxClass / minClass).toFixed(1) + ":1)."
      );
    }
  }

  // Constant (zero-variance) feature columns.
  featureIndices.forEach((colIndex, i) => {
    const column = numericalColumns[colIndex];
    if (column.every(value => value === column[0])) {
      warnings.push(
        "Column '" + headers[colIndex] + "' is constant and carries no " +
        "information."
      );
    }
  });

  // Multi-class binary mapping note.
  if (labelClassNames != null && labelClassNames.length > MAX_CLASSES_BINARY) {
    warnings.push(
      labelClassNames.length + " classes detected; training uses binary " +
      "one-vs-rest (most frequent class = +1, the rest = -1)."
    );
  }

  return warnings;
}

/**
 * Preprocess a CSV for training.
 *
 * @param {string} csvText Raw CSV text.
 * @param {string} targetColumn Name of the target/label column.
 * @param {string[]} [featureColumns] Explicit feature column names; when
 *   omitted, every column except the target is a feature.
 * @param {string} [problem] "classification" or "regression".
 * @return {Object} Preprocessed dataset:
 *   {features, featureNames, labels, labelName, labelClassNames,
 *    labelMeta, outliers, warnings, columnInfo, rows, headers}
 */
function preprocess(csvText, targetColumn, featureColumns, problem) {
  const rows = parseCSV(csvText);
  const headers = rows[0];
  const dataRows = rows.slice(1);

  if (headers.length < 2) {
    throw new Error("CSV must have at least two columns (one label).");
  }

  const labelIndex = headers.indexOf(targetColumn);
  if (labelIndex < 0) {
    throw new Error(
      "Target column '" + targetColumn + "' not found in the CSV header."
    );
  }

  let featureIndices = [];
  if (featureColumns != null && featureColumns.length > 0) {
    featureIndices = featureColumns.map(name => {
      const index = headers.indexOf(name);
      if (index < 0) {
        throw new Error(
          "Feature column '" + name + "' not found in the CSV header."
        );
      }
      return index;
    });
  } else {
    for (let i = 0; i < headers.length; i++) {
      if (i !== labelIndex) {
        featureIndices.push(i);
      }
    }
  }

  const numericalColumns = headers.map((header, colIndex) =>
    convertColumn(dataRows.map(row => row[colIndex]))
  );

  const featureColumns2D = featureIndices.map(index =>
    numericalColumns[index]
  );
  const normalizedFeatures = featureColumns2D.map(column =>
    normalize(column)
  );

  // Row-oriented feature vectors.
  const features = [];
  for (let r = 0; r < dataRows.length; r++) {
    const row = [];
    for (let f = 0; f < normalizedFeatures.length; f++) {
      row.push(normalizedFeatures[f][r]);
    }
    features.push(row);
  }

  const featureNames = featureIndices.map(index => headers[index]);
  const labelName = headers[labelIndex];
  const rawLabelColumn = dataRows.map(row => row[labelIndex]);

  // Label encoding.
  let labels = numericalColumns[labelIndex];
  let labelClassNames = null;
  let labelMeta = null;

  if (problem === "classification") {
    // Distinct classes in first-seen order.
    const distinctValues = [];
    const classNames = [];
    for (let i = 0; i < labels.length; i++) {
      if (distinctValues.indexOf(labels[i]) < 0) {
        distinctValues.push(labels[i]);
        classNames.push(rawLabelColumn[i]);
      }
    }
    labelClassNames = classNames;

    if (distinctValues.length <= MAX_CLASSES_BINARY) {
      // Binary: map class 0 -> -1, class 1 -> +1.
      labels = labels.map(value =>
        value === distinctValues[0] ? -1 : 1
      );
    } else {
      // One-vs-rest: most frequent class -> +1, everything else -> -1.
      const counts = {};
      for (let i = 0; i < labels.length; i++) {
        counts[labels[i]] = (counts[labels[i]] || 0) + 1;
      }
      let maxClass = distinctValues[0];
      let maxCount = -1;
      for (let i = 0; i < distinctValues.length; i++) {
        if (counts[distinctValues[i]] > maxCount) {
          maxCount = counts[distinctValues[i]];
          maxClass = distinctValues[i];
        }
      }
      labels = labels.map(value => (value === maxClass ? 1 : -1));
    }
    labelMeta = {classNames: labelClassNames};
  } else {
    // Regression: min-max normalize the target to [0, 1] for stable
    // training with a LINEAR output; keep min/max for un-normalizing.
    let min = Infinity;
    let max = -Infinity;
    for (let i = 0; i < labels.length; i++) {
      if (labels[i] < min) {
        min = labels[i];
      }
      if (labels[i] > max) {
        max = labels[i];
      }
    }
    if (max === min) {
      max = min + 1; // Degenerate target: avoid division by zero.
    }
    labelMeta = {min, max};
    labels = labels.map(value => (value - min) / (max - min));
  }

  const columnInfo = describeColumns(
    headers, numericalColumns, dataRows, featureIndices);

  const outliers = detectOutliers(featureColumns2D, featureNames,
    dataRows.length);

  const warnings = buildWarnings(
    headers, numericalColumns, dataRows, featureIndices, labelIndex,
    labelClassNames, problem);

  return {
    rows: dataRows.length,
    headers,
    featureNames,
    features,
    labels,
    labelName,
    labelClassNames,
    labelMeta,
    outliers,
    warnings,
    columnInfo,
    preview: dataRows.slice(0, PREVIEW_ROWS)
  };
}

module.exports = {
  PREVIEW_ROWS,
  parseCSV,
  preprocess,
  isNumericColumn,
  convertColumn,
  normalize,
  detectOutliers
};
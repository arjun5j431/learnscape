import {Example2D} from "./dataset";

export interface PreprocessedData {
  data: Example2D[];

  // ALL features from the CSV
  features: number[][];

  featureNames: string[];

  // Target column
  labels: number[];
  labelName: string;

  // Outliers detected in numeric feature columns (|z-score| > threshold)
  outliers?: OutlierInfo[];

  // Non-fatal data-quality warnings (missing labels, class imbalance,
  // constant columns), shown in the CSV status line.
  warnings?: string[];
}

export interface OutlierInfo {
  column: string;
  row: number;
  value: number;
  zScore: number;
}
/**
 * Parse a CSV string into rows.
 */
export function parseCSV(csvText: string): string[][] {
  const lines = csvText
    .trim()
    .split(/\r?\n/)
    .filter(line => line.trim() !== "");

  if (lines.length < 2) {
    throw new Error("CSV must contain a header and at least one row.");
  }

  const rows = lines.map(line => {
    return line.split(",").map(value => value.trim());
  });

  const numColumns = rows[0].length;

  // Validate that every row has the same number of columns as the
  // header. Otherwise malformed rows would be silently mean-filled.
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

/**
 * Convert categorical values into numbers.
 *
 * Example:
 *
 * red   -> 0
 * blue  -> 1
 * green -> 2
 */
function encodeCategoricalColumn(values: string[]): number[] {
  const mapping: {[key: string]: number} = {};
  let nextValue = 0;

  return values.map(value => {
    if (!(value in mapping)) {
      mapping[value] = nextValue++;
    }

    return mapping[value];
  });
}

/**
 * Convert a column into numerical values.
 *
 * Numeric values remain numeric.
 * Categorical values are encoded.
 * Missing values are replaced by the column mean.
 */
function convertColumn(values: string[]): number[] {
  const numericValues = values.map(value => {
    if (value === "") {
      return NaN;
    }

    const numberValue = Number(value);

    // isFinite rejects Infinity/-Infinity as well as NaN.
    return isFinite(numberValue) ? numberValue : NaN;
  });

  const isNumeric = numericValues.every(value => !isNaN(value));

  if (isNumeric) {
    const validValues = numericValues.filter(value => !isNaN(value));

    const mean =
      validValues.reduce((sum, value) => sum + value, 0) /
      validValues.length;

    return numericValues.map(value =>
      isNaN(value) ? mean : value
    );
  }

  // Treat column as categorical.
  const cleanedValues = values.map(value =>
    value === "" ? "Unknown" : value
  );

  return encodeCategoricalColumn(cleanedValues);
}

/**
 * Normalize values to the range [0, 1].
 */
function normalize(values: number[]): number[] {
  const min = Math.min(...values);
  const max = Math.max(...values);

  if (max === min) {
    return values.map(() => 0);
  }

  return values.map(value =>
    (value - min) / (max - min)
  );
}

/**
 * The LearnScape data canvas is fixed to the [-6, 6] domain (see
 * xDomain in the main workbench module). Normalized [0, 1] values are mapped
 * onto this range so uploaded points are fully visible and use the same
 * coordinate scale as the built-in datasets.
 */
const CANVAS_HALF_RANGE = 6;

function toCanvasRange(values: number[]): number[] {
  return values.map(value =>
    value * 2 * CANVAS_HALF_RANGE - CANVAS_HALF_RANGE
  );
}

/**
 * Maps labels to the -1/+1 convention LearnScape expects for
 * classification (tanh output activation, color scale [-1, 0, 1] and a
 * discretize threshold at 0). The largest label value maps to +1 and
 * everything else to -1. Callers must only apply this for
 * classification problems; regression labels are used as-is.
 */
export function mapLabelsToBinary(points: Example2D[]): Example2D[] {
  if (points.length === 0) {
    return points;
  }

  const maxLabel = Math.max(...points.map(point => point.label));

  return points.map(point => ({
    x: point.x,
    y: point.y,
    label: point.label === maxLabel ? 1 : -1,
    features: point.features
  }));
}

/**
 * Min-max normalizes labels to the [0, 1] range (used for regression
 * CSVs). The network's LINEAR output is naturally bounded to roughly
 * [0, 1] for normalized targets, and the heatmap colors points and the
 * decision boundary on a shared scale. Constant labels map to 0.5
 * (neutral).
 */
export function mapLabelsToUnit(points: Example2D[]): Example2D[] {
  if (points.length === 0) {
    return points;
  }

  let min = points[0].label;
  let max = points[0].label;
  points.forEach(point => {
    min = Math.min(min, point.label);
    max = Math.max(max, point.label);
  });

  if (max === min) {
    return points.map(point => ({
      x: point.x,
      y: point.y,
      label: 0.5,
      features: point.features
    }));
  }

  return points.map(point => ({
    x: point.x,
    y: point.y,
    label: (point.label - min) / (max - min),
    features: point.features
  }));
}

/**
 * Suggests whether a dataset is a classification or a regression
 * problem based on the number of distinct target values. Targets with
 * few distinct values (including encoded categorical labels) are
 * classification; targets with many distinct numeric values are
 * regression. Mirrors the backend's threshold.
 */
export function suggestProblemType(labels: number[]): {
    problem: string, reason: string} {
  const distinct: {[key: number]: boolean} = {};
  labels.forEach(label => {
    distinct[label] = true;
  });
  const count = Object.keys(distinct).length;
  const REGRESSION_MIN_DISTINCT = 30;
  if (count <= REGRESSION_MIN_DISTINCT) {
    return {
      problem: "classification",
      reason: "the target has " + count + " distinct value" +
          (count === 1 ? "" : "s") + " - classify the groups"
    };
  }
  return {
    problem: "regression",
    reason: "the target has " + count + " distinct values - predict " +
        "a continuous number"
  };
}

/**
 * Detects outliers in numeric columns using a robust z-score based on the
 * median and median absolute deviation (MAD). Returns one entry per
 * flagged cell. Non-finite and categorical columns are skipped.
 */
function detectOutliers(
    columns: number[][],
    columnNames: string[],
    rows: number): OutlierInfo[] {
  const Z_SCORE_THRESHOLD = 3;
  const MAD_Z_FACTOR = 0.6745;
  const outliers: OutlierInfo[] = [];

  columns.forEach((column, columnIndex) => {
    const finite = column.filter(value => isFinite(value));

    if (finite.length === 0) {
      return;
    }

    const sorted = finite.slice().sort((a, b) => a - b);
    const median = sorted[Math.floor(sorted.length / 2)];
    const deviations = finite.map(value => Math.abs(value - median))
        .sort((a, b) => a - b);
    const mad = deviations[Math.floor(deviations.length / 2)];

    if (mad === 0) {
      // Fall back to mean/std when all values are (nearly) identical.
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
        if (isFinite(value) &&
            Math.abs(value - mean) / std > Z_SCORE_THRESHOLD) {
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

/**
 * Data-quality checks on the preprocessed columns. Returns a list of
 * human-readable warnings: missing/non-numeric label cells, imbalanced
 * label classes, and constant (zero-variance) feature columns.
 */
function validateData(
    rawDataRows: string[][],
    headers: string[],
    numericalColumns: number[][],
    normalizedFeatureColumns: number[][]): string[] {
  const warnings: string[] = [];

  // Missing or non-numeric label cells (last column). convertColumn
  // mean-fills them silently, so surface it.
  const labelColumn = rawDataRows.map(row =>
    row[row.length - 1] || ""
  );
  let badLabels = labelColumn.filter(value =>
    value === "" || !isFinite(Number(value))
  ).length;
  if (badLabels > 0) {
    warnings.push(
      badLabels + " label value" + (badLabels === 1 ? " was" : "s were") +
      " missing or non-numeric and " +
      (badLabels === 1 ? "was" : "were") + " mean-filled."
    );
  }

  // Class balance: ratio of the largest to smallest distinct label class.
  const labelValues = numericalColumns[numericalColumns.length - 1];
  const counts: {[key: number]: number} = {};
  for (let i = 0; i < labelValues.length; i++) {
    const key = labelValues[i];
    counts[key] = (counts[key] || 0) + 1;
  }
  const classSizes = Object.keys(counts).map(key => counts[key]);
  if (classSizes.length > 1) {
    const maxClass = Math.max(...classSizes);
    const minClass = Math.min(...classSizes);
    if (minClass > 0 && maxClass / minClass >= 2) {
      warnings.push(
        "Imbalanced classes: largest has " + maxClass + " samples, " +
        "smallest " + minClass + " (ratio " +
        (maxClass / minClass).toFixed(1) + ":1)."
      );
    }
  }

  // Constant (zero-variance) feature columns.
  normalizedFeatureColumns.forEach((column, index) => {
    if (column.every(value => value === 0)) {
      warnings.push(
        "Column '" + headers[index] + "' is constant and carries no " +
        "information."
      );
    }
  });

  return warnings;
}

/**
 * Preprocess CSV data.
 *
 * Expected structure:
 *
 * feature1,feature2,label
 * 10,20,1
 * 15,25,0
 *
 * The first two columns become X and Y.
 * The last column becomes the label.
 */
export function preprocessCSV(csvText: string): PreprocessedData {
  const rows = parseCSV(csvText);

  const headers = rows[0];
  const dataRows = rows.slice(1);

  if (headers.length < 3) {
    throw new Error(
      "Dataset must contain at least two features and one label."
    );
  }

  const columns: string[][] = [];

  for (let columnIndex = 0; columnIndex < headers.length; columnIndex++) {
    const column: string[] = [];

    for (let rowIndex = 0; rowIndex < dataRows.length; rowIndex++) {
      column.push(dataRows[rowIndex][columnIndex] || "");
    }

    columns.push(column);
  }

  const numericalColumns = columns.map(column =>
    convertColumn(column)
  );
  // All columns except the last one are features.
const featureColumns =
  numericalColumns.slice(
    0,
    numericalColumns.length - 1
  );

// Normalize every feature independently.
const normalizedFeatureColumns =
  featureColumns.map(column =>
    normalize(column)
  );

// Convert column-oriented data into
// row-oriented feature vectors.
//
// Example:
//
// [areaColumn, bedroomColumn, bathroomColumn]
//
// becomes:
//
// [
//   [area1, bedroom1, bathroom1],
//   [area2, bedroom2, bathroom2],
//   ...
// ]

const features: number[][] = [];

for (
  let rowIndex = 0;
  rowIndex < dataRows.length;
  rowIndex++
) {
  const row: number[] = [];

  for (
    let featureIndex = 0;
    featureIndex <
    normalizedFeatureColumns.length;
    featureIndex++
  ) {
    row.push(
      normalizedFeatureColumns[
        featureIndex
      ][rowIndex]
    );
  }

  features.push(row);
}

  // First two columns are used for visualization. Normalized [0, 1]
  // values are mapped onto the canvas range [-6, 6] so uploaded data is
  // fully visible and shares the built-in datasets' coordinate scale.
  const xValues = toCanvasRange(normalize(numericalColumns[0]));
  const yValues = toCanvasRange(normalize(numericalColumns[1]));

  // Last column is the target.
  const labelValues = numericalColumns[numericalColumns.length - 1];

  const data: Example2D[] = [];

  for (let i = 0; i < dataRows.length; i++) {
    data.push({
      x: xValues[i],
      y: yValues[i],
      label: labelValues[i],
      // FULL feature vector (all columns except the label, normalized
      // to [0, 1]); this is what the network trains on.
      features: features[i]
    });
  }
  
  const featureNames = headers.slice(0, headers.length - 1);
  const labelName = headers[headers.length - 1];

  return {
    data,

    // ALL feature values
    features,

    featureNames,

    // Target values
    labels: labelValues,

    labelName,

    // Outliers detected in the numeric feature columns
    outliers: detectOutliers(
      numericalColumns.slice(0, numericalColumns.length - 1),
      featureNames,
      dataRows.length
    ),

    // Data-quality warnings (missing labels, class imbalance, constants)
    warnings: validateData(
      dataRows,
      headers,
      numericalColumns,
      normalizedFeatureColumns
    )
  };
}
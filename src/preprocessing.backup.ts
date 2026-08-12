
import {Example2D} from "./dataset";

/**
 * Represents the result of preprocessing a CSV dataset.
 */
export interface PreprocessedData {
  data: Example2D[];
  featureNames: string[];
  labelName: string;
}

/**
 * Parse CSV text into rows.
 *
 * Expected format:
 *
 * feature1,feature2,label
 * 1.2,3.4,1
 * 2.1,1.8,0
 */
export function parseCSV(csvText: string): string[][] {
  const lines = csvText
    .trim()
    .split(/\r?\n/)
    .filter(line => line.trim() !== "");

  return lines.map(line => {
    return line
      .split(",")
      .map(value => value.trim());
  });
}

/**
 * Calculate the median of an array of numbers.
 */
function median(values: number[]): number {
  if (values.length === 0) {
    return 0;
  }

  const sorted = values.slice().sort((a, b) => a - b);

  const middle = Math.floor(sorted.length / 2);

  if (sorted.length % 2 === 0) {
    return (sorted[middle - 1] + sorted[middle]) / 2;
  }

  return sorted[middle];
}

/**
 * Replace missing values with the median of the column.
 */
function fillMissingValues(values: number[]): number[] {
  const validValues = values.filter(value => !isNaN(value));

  const replacement = median(validValues);

  return values.map(value => {
    return isNaN(value) ? replacement : value;
  });
}

/**
 * Normalize values to approximately [-1, 1].
 *
 * This works well with the existing Playground visualisation.
 */
function normalize(values: number[]): number[] {
  if (values.length === 0) {
    return [];
  }

  const min = Math.min.apply(null, values);
  const max = Math.max.apply(null, values);

  // Avoid division by zero when all values are identical.
  if (max === min) {
    return values.map(() => 0);
  }

  return values.map(value => {
    return 2 * ((value - min) / (max - min)) - 1;
  });
}

/**
 * Convert CSV data into the Example2D format
 * expected by TensorFlow Playground.
 *
 * The CSV must contain:
 *
 * feature1,feature2,label
 */
export function preprocessCSV(csvText: string): PreprocessedData {
  const rows = parseCSV(csvText);

  if (rows.length < 2) {
    throw new Error("CSV must contain a header and at least one data row.");
  }

  const header = rows[0];

  if (header.length < 3) {
    throw new Error(
      "CSV must contain at least two feature columns and one label column."
    );
  }

  const featureNames = [header[0], header[1]];
  const labelName = header[header.length - 1];

  const xValues: number[] = [];
  const yValues: number[] = [];
  const labels: number[] = [];

  for (let i = 1; i < rows.length; i++) {
    const row = rows[i];

    if (row.length < 3) {
      continue;
    }

    const x = parseFloat(row[0]);
    const y = parseFloat(row[1]);
    const label = parseFloat(row[row.length - 1]);

    xValues.push(x);
    yValues.push(y);
    labels.push(label);
  }

  if (xValues.length === 0) {
    throw new Error("No valid data rows found in CSV.");
  }

  // Handle missing feature values.
  const cleanX = fillMissingValues(xValues);
  const cleanY = fillMissingValues(yValues);

  // Normalize the two input features.
  const normalizedX = normalize(cleanX);
  const normalizedY = normalize(cleanY);

  const data: Example2D[] = [];

  for (let i = 0; i < normalizedX.length; i++) {
    if (isNaN(labels[i])) {
      continue;
    }

    data.push({
      x: normalizedX[i],
      y: normalizedY[i],
      label: labels[i]
    });
  }

  if (data.length === 0) {
    throw new Error("No valid labelled data found.");
  }

  return {
    data,
    featureNames,
    labelName
  };
}


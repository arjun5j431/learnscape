import {Example2D} from "./dataset";

export interface PreprocessedData {
  data: Example2D[];

  // ALL features from the CSV
  features: number[][];

  featureNames: string[];

  // Target column
  labels: number[];
  labelName: string;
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

  return lines.map(line => {
    return line.split(",").map(value => value.trim());
  });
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

    return isNaN(numberValue) ? NaN : numberValue;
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
  console.log("🔥 preprocessCSV CALLED");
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

  // First two columns are used for visualization.
  const xValues = normalize(numericalColumns[0]);
  const yValues = normalize(numericalColumns[1]);

  // Last column is the target.
  const labelValues = numericalColumns[numericalColumns.length - 1];

  const data: Example2D[] = [];

  for (let i = 0; i < dataRows.length; i++) {
    data.push({
      x: xValues[i],
      y: yValues[i],
      label: labelValues[i]
    });
  }
  
  return {
  data,

  // ALL feature values
  features,

  featureNames:
    headers.slice(
      0,
      headers.length - 1
    ),

  // Target values
  labels: labelValues,

  labelName:
    headers[
      headers.length - 1
    ]
};
}
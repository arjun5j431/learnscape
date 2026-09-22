/**
 * End-to-end tests for the Deep Playground loss-landscape explorer.
 *
 * Covers: page load, the training loop, control wiring (optimizer,
 * datasets, CSV upload incl. outlier report, clear CSV), the loss
 * landscape pipeline (2D + 3D render, stats), and auto-tune.
 *
 * Requires: `npm run build` in the playground root, then `npm test`
 * here (the config starts its own static server on port 8123).
 */
const {test, expect} = require("@playwright/test");

const CONSOLE_NOISE = [
  /favicon/i,
  /WebGL/i,
  /deprecat/i
];

async function collectPageErrors(page) {
  const errors = [];
  page.on("console", (msg) => {
    if (msg.type() === "error" &&
        !CONSOLE_NOISE.some((re) => re.test(msg.text()))) {
      errors.push(msg.text());
    }
  });
  page.on("pageerror", (err) => errors.push(String(err)));
  return errors;
}

async function gotoApp(page) {
  await page.goto("/");
  await expect(page.locator("#svg")).toBeVisible();
}

async function epochNumber(page) {
  // The counter is zero-padded with thousand grouping, e.g. "000,001".
  const text = await page.locator("#iter-number").textContent();
  return parseInt(text.replace(/,/g, ""), 10);
}

async function expectEpochs(page, expected) {
  await page.waitForFunction(
    (n) => parseInt(
      document.getElementById("iter-number").textContent.replace(/,/g, ""),
      10) === n,
    expected,
    {timeout: 30_000}
  );
}

test("app loads with the full control surface", async ({page}) => {
  const errors = await collectPageErrors(page);
  await gotoApp(page);

  await expect(page).toHaveTitle(/Neural Network Playground/);
  await expect(page.locator("#play-pause-button")).toBeVisible();
  await expect(page.locator("#next-step-button")).toBeVisible();
  await expect(page.locator("#reset-button")).toBeVisible();
  await expect(page.locator("#optimizer")).toHaveValue("sgd");
  await expect(page.locator("#activations")).toBeVisible();
  await expect(page.locator("#heatmap canvas")).toBeVisible();
  await expect(page.locator("#landscape-panel")).toBeVisible();
  await expect(page.locator("#landscape-stats")).toContainText(
    "No loss landscape computed");

  expect(errors).toEqual([]);
});

test("step button trains the network and updates the loss readouts",
    async ({page}) => {
  const errors = await collectPageErrors(page);
  await gotoApp(page);

  const lossBefore = await page.locator("#loss-train").textContent();
  await page.locator("#next-step-button").click();
  await expectEpochs(page, 1);
  await page.locator("#next-step-button").click();
  await expectEpochs(page, 2);

  const lossAfter = await page.locator("#loss-train").textContent();
  expect(lossAfter).not.toBe(lossBefore);
  await expect(page.locator("#loss-train")).not.toHaveText("–");
  expect(errors).toEqual([]);
});

test("play/pause loop advances many epochs", async ({page}) => {
  const errors = await collectPageErrors(page);
  await gotoApp(page);

  await page.locator("#play-pause-button").click();
  await page.waitForFunction(
    () => parseInt(
      document.getElementById("iter-number").textContent.replace(/,/g, ""),
      10) >= 5,
    null, {timeout: 30_000});
  await page.locator("#play-pause-button").click();

  const epochs = await epochNumber(page);
  expect(epochs).toBeGreaterThanOrEqual(5);
  expect(errors).toEqual([]);
});

test("optimizer switch rebuilds the network (epoch counter resets)",
    async ({page}) => {
  await gotoApp(page);

  await page.locator("#next-step-button").click();
  await expectEpochs(page, 1);

  await page.locator("#optimizer").selectOption("adam");
  await expectEpochs(page, 0);

  await page.locator("#optimizer").selectOption("momentum");
  await expectEpochs(page, 0);
});

test("clicking a dataset thumbnail switches datasets", async ({page}) => {
  await gotoApp(page);

  await page.locator(".dataset[title='Exclusive or']").click();
  await expectEpochs(page, 0);

  await page.locator(".dataset[title='Circle']").click();
  await expectEpochs(page, 0);
});

test("CSV upload loads data, reports samples and clears again",
    async ({page}) => {
  const errors = await collectPageErrors(page);
  await gotoApp(page);

  await page.locator("#csv-file").setInputFiles("../test.csv");
  await page.locator("#load-csv-button").click();
  await expect(page.locator("#csv-status")).toContainText("Loaded 8 samples");

  await page.locator("#clear-csv-button").click();
  await expect(page.locator("#csv-status")).toContainText(
    "CSV data cleared");

  expect(errors).toEqual([]);
});

test("regression CSV colors points across the label range",
    async ({page}) => {
  await gotoApp(page);

  // Spread regression labels: the heatmap must NOT clamp them all to
  // one color (the color domain follows the label range).
  const csv = ["x,y,price"];
  for (let i = 0; i < 30; i++) {
    csv.push([i % 6 - 3, Math.floor(i / 6) - 2, i * 3.5].join(","));
  }
  const buffer = Buffer.from(csv.join("\n"));
  await page.locator("#csv-file").setInputFiles({
    name: "reg.csv",
    mimeType: "text/csv",
    buffer
  });
  await page.locator("#load-csv-button").click();
  await page.locator("#problem").selectOption("regression");

  // Discretize is meaningless for regression outputs; it must be off.
  await expect(page.locator("#discretize")).toBeDisabled();
  await expect(page.locator("#discretize")).not.toBeChecked();

  const distinct = await page.evaluate(() => {
    const fills = Array.from(
      document.querySelectorAll("#heatmap g.train circle"))
      .map(c => getComputedStyle(c).fill);
    return new Set(fills).size;
  });
  expect(distinct).toBeGreaterThan(3);
});

test("CSV upload flags outliers in the status line", async ({page}) => {
  await gotoApp(page);

  // income column with a planted 100000 outlier (row 5).
  const csv = [
    "hours,income,label",
    "40,50,1",
    "35,48,0",
    "42,53,1",
    "38,100000,0",
    "41,51,1"
  ].join("\n");
  const buffer = Buffer.from(csv);
  await page.locator("#csv-file").setInputFiles({
    name: "outliers.csv",
    mimeType: "text/csv",
    buffer
  });
  await page.locator("#load-csv-button").click();
  await expect(page.locator("#csv-status")).toContainText(
    "1 outlier flagged");
});

test("compute loss landscape renders 2D grid, stats and 3D canvas",
    async ({page}) => {
  const errors = await collectPageErrors(page);
  await gotoApp(page);

  // Train a bit so the trajectory has a few points.
  for (let i = 0; i < 10; i++) {
    await page.locator("#next-step-button").click();
  }

  await page.locator("#compute-landscape-button").click();
  await expect(page.locator("#landscape-status")).toContainText(
    "Done. Grid: 40x40", {timeout: 60_000});

  // 2D canvas must contain actual pixels (the loss grid).
  const pixels = await page.evaluate(() => {
    const canvas = document.getElementById("landscape-2d-canvas");
    const ctx = canvas.getContext("2d");
    const img = ctx.getImageData(0, 0, canvas.width, canvas.height).data;
    let sum = 0;
    for (let i = 0; i < img.length; i += 4) {
      sum += img[i] + img[i + 1] + img[i + 2];
    }
    return sum;
  });
  expect(pixels).toBeGreaterThan(0);

  // Stats panel lists the metrics.
  for (const label of [
    "Center loss", "Flat basin %", "Curvature u", "Curvature v",
    "Grad norm", "Train loss", "Test loss", "Generalization gap",
    "Hessian λmax", "Hessian λmin", "Hessian λmean"
  ]) {
    await expect(page.locator("#landscape-stats")).toContainText(label);
  }

  // Verdict badge and plain-language insight appear automatically.
  await expect(page.locator("#landscape-verdict")).toBeVisible();
  await expect(page.locator("#landscape-verdict")).not.toHaveText("");
  await expect(page.locator("#landscape-insight")).not.toHaveText("");

  // 3D canvas exists and three.js created a WebGL context (r128 prefers
  // WebGL2 when available).
  const hasWebGL = await page.evaluate(() => {
    const canvas = document.getElementById("landscape-3d-canvas");
    return canvas.getContext("webgl2") != null ||
        canvas.getContext("webgl") != null ||
        canvas.getContext("experimental-webgl") != null;
  });
  expect(hasWebGL).toBe(true);

  expect(errors).toEqual([]);
});

test("auto-tune runs the grid search and applies the best config",
    async ({page}) => {
  await gotoApp(page);

  await page.locator("#auto-tune-button").click();
  await expect(page.locator("#tune-status")).toContainText(
    "Best:", {timeout: 120_000});
  await expect(page.locator("#tune-status")).toContainText("test loss");

  // The applied batch size / lr must match one of the searched values.
  const batch = await page.locator("#batchSize").inputValue();
  expect(["5", "10", "20"]).toContain(batch);
  const lr = await page.locator("#learningRate").inputValue();
  expect(["0.003", "0.01", "0.03"]).toContain(lr);
});

test("geometry-generalization analysis reports a Pearson r", async ({page}) => {
  await gotoApp(page);

  await page.locator("#correlate-button").click();
  await expect(page.locator("#correlate-status")).toContainText(
    "Pearson r", {timeout: 180_000});
  // Either a numeric r or the low-variance explanation must appear.
  await expect(page.locator("#correlate-status")).not.toHaveText("");
});

test("CSV upload warns about constant columns and class imbalance",
    async ({page}) => {
  await gotoApp(page);

  // A constant feature column plus an imbalanced label column.
  const csv = [
    "hours,constant,label",
    "40,7,1",
    "35,7,0",
    "42,7,1",
    "38,7,1",
    "41,7,1"
  ].join("\n");
  const buffer = Buffer.from(csv);
  await page.locator("#csv-file").setInputFiles({
    name: "warnings.csv",
    mimeType: "text/csv",
    buffer
  });
  await page.locator("#load-csv-button").click();
  await expect(page.locator("#csv-status")).toContainText(
    "Warnings:", {timeout: 30_000});
  await expect(page.locator("#csv-status")).toContainText("constant");
  await expect(page.locator("#csv-status")).toContainText("Imbalanced");
});

test("loss landscape is invalidated on reset", async ({page}) => {
  await gotoApp(page);

  await page.locator("#compute-landscape-button").click();
  await expect(page.locator("#landscape-status")).toContainText(
    "Done. Grid: 40x40", {timeout: 60_000});

  await page.locator("#reset-button").click();
  await expect(page.locator("#landscape-stats")).toContainText(
    "No loss landscape computed");
});

test("3D surface renders via the software fallback when WebGL is disabled",
    async ({browser}) => {
  // Launch a dedicated browser without WebGL to force the fallback path.
  const softBrowser = await browser.browserType().launch({
    headless: true,
    args: ["--disable-webgl", "--disable-gpu"]
  });
  try {
    const page = await softBrowser.newPage();
    await page.goto("/");
    await expect(page.locator("#svg")).toBeVisible();

    for (let i = 0; i < 10; i++) {
      await page.locator("#next-step-button").click();
    }
    await page.locator("#compute-landscape-button").click();
    await expect(page.locator("#landscape-status")).toContainText(
      "Done. Grid: 40x40", {timeout: 60_000});

    // Software renderer must have drawn real pixels onto the 3D canvas.
    const pixels = await page.evaluate(() => {
      const canvas = document.getElementById("landscape-3d-canvas");
      const ctx = canvas.getContext("2d");
      if (!ctx) {
        return -1;
      }
      const img = ctx.getImageData(0, 0, canvas.width, canvas.height).data;
      let nonzero = 0;
      for (let i = 0; i < img.length; i += 4) {
        if (img[i] + img[i + 1] + img[i + 2] > 0) {
          nonzero++;
        }
      }
      return nonzero;
    });
    expect(pixels).toBeGreaterThan(1000);

    // Drag rotation must re-render without crashing.
    const box = await page.locator("#landscape-3d-canvas").boundingBox();
    await page.mouse.move(box.x + box.width / 2, box.y + box.height / 2);
    await page.mouse.down();
    await page.mouse.move(box.x + box.width / 2 + 60,
      box.y + box.height / 2 + 30);
    await page.mouse.up();
    const afterDrag = await page.evaluate(() => {
      const canvas = document.getElementById("landscape-3d-canvas");
      const img = canvas.getContext("2d").getImageData(0, 0, 400, 400).data;
      let sum = 0;
      for (let i = 0; i < img.length; i += 4) {
        sum += img[i] + img[i + 1] + img[i + 2];
      }
      return sum;
    });
    expect(afterDrag).toBeGreaterThan(0);
  } finally {
    await softBrowser.close();
  }
});
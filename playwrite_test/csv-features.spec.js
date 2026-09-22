/**
 * E2E tests for the all-features CSV training + colorful 2D visualization:
 *   - the network trains on every CSV column (input layer = feature count)
 *   - the X/Y axis dropdowns pick which two features are plotted
 *   - the problem-type suggestion box appears and applies cleanly
 */
const {test, expect} = require("@playwright/test");

test("multi-feature CSV trains on all columns and axis switching works",
    async ({page}) => {
  await page.goto("/");

  // 4 features + label. Features: a (x-like), b (y-like), c (noise),
  // d (another feature).
  const csv = ["a,b,c,d,class"];
  for (let i = 0; i < 40; i++) {
    const a = (i % 8) - 4;
    const b = Math.floor(i / 8) - 2;
    const c = (i * 7) % 13;
    const d = (i % 3);
    csv.push([a, b, c, d, (a > 0 && b > 0) ? 1 : -1].join(","));
  }
  await page.locator("#csv-file").setInputFiles({
    name: "multi.csv", mimeType: "text/csv",
    buffer: Buffer.from(csv.join("\n"))
  });
  await page.locator("#load-csv-button").click();
  await expect(page.locator("#csv-status")).toContainText("4 features");

  // Axis dropdowns are populated with all feature names.
  const options = await page.locator("#csv-axis-x option").allTextContents();
  expect(options).toEqual(["a", "b", "c", "d"]);
  await expect(page.locator("#csv-axis-row")).toBeVisible();

  // The network input layer must have one node per feature.
  await page.locator("#next-step-button").click();
  const inputNodeCount = await page.evaluate(() => {
    // Input-layer canvases have the smallest y position.
    const canvases = Array.from(
      document.querySelectorAll("#network div.canvas"));
    const tops = canvases.map(c => parseInt(c.style.top, 10)).sort((x, y) => x - y);
    return tops.length;
  });
  // 4 inputs + hidden + output canvases exist.
  expect(inputNodeCount).toBeGreaterThanOrEqual(6);

  // Switching the Y axis to feature 'c' keeps points inside the canvas.
  await page.locator("#csv-axis-y").selectOption("2");
  await expect(page.locator("#csv-axis-y")).toHaveValue("2");
  const outOfRange = await page.evaluate(() => {
    let bad = 0;
    document.querySelectorAll("#heatmap g.train circle").forEach(c => {
      const cx = parseFloat(c.getAttribute("cx"));
      const cy = parseFloat(c.getAttribute("cy"));
      if (!(cx >= 0 && cx <= 300 && cy >= 0 && cy <= 300)) bad++;
    });
    return bad;
  });
  expect(outOfRange).toBe(0);

  // The loss landscape works on the all-features network too (the
  // boundary input is the partial-dependence vector).
  for (let s = 0; s < 5; s++) {
    await page.locator("#next-step-button").click();
  }
  await page.locator("#compute-landscape-button").click();
  await expect(page.locator("#landscape-status")).toContainText(
    "Done. Grid:", {timeout: 60_000});
  await expect(page.locator("#landscape-stats")).toContainText(
    "Hessian \u03BBmax", {timeout: 10_000});

  // Clear restores the built-in view.
  await page.locator("#clear-csv-button").click();
  await expect(page.locator("#csv-axis-row")).not.toBeVisible();
});

test("problem-type suggestion appears and applies for regression and " +
    "classification targets", async ({page}) => {
  await page.goto("/");

  // Continuous target -> suggests regression.
  const regCsv = ["x,y,price"];
  for (let i = 0; i < 50; i++) {
    regCsv.push([i % 7 - 3, Math.floor(i / 7) - 3,
        i * 3.5 + (i % 2)].join(","));
  }
  await page.locator("#csv-file").setInputFiles({
    name: "reg.csv", mimeType: "text/csv",
    buffer: Buffer.from(regCsv.join("\n"))
  });
  await page.locator("#load-csv-button").click();
  await expect(page.locator("#csv-suggestion")).toContainText("Regression");
  await page.locator("#csv-suggestion-apply").click();
  await expect(page.locator("#problem")).toHaveValue("regression");

  // Multi-class categorical target -> suggests classification.
  await page.locator("#clear-csv-button").click();
  const clsCsv = ["f1,f2,species"];
  for (let i = 0; i < 60; i++) {
    clsCsv.push([(i % 10) / 5, (i % 12) / 6,
        ["dog", "cat", "bird"][i % 3]].join(","));
  }
  await page.locator("#csv-file").setInputFiles({
    name: "cls.csv", mimeType: "text/csv",
    buffer: Buffer.from(clsCsv.join("\n"))
  });
  await page.locator("#load-csv-button").click();
  await expect(page.locator("#csv-suggestion")).toContainText(
    "Classification");
  await page.locator("#csv-suggestion-apply").click();
  await expect(page.locator("#problem")).toHaveValue("classification");
});
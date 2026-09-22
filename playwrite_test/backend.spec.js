/**
 * End-to-end tests for the dedicated training backend panel.
 *
 * The panel (index.html #server-training-panel) talks to the Node.js
 * backend (server/server.js) on port 3001. The playwright config serves
 * dist/ on 8123, so this spec spawns the backend itself in beforeAll
 * (or reuses one already running on 3001).
 *
 * Requires: `npm run build` + `npm run build:server-nn` in the
 * playground root, then `npm test` here.
 */
const {test, expect} = require("@playwright/test");
const {spawn} = require("child_process");
const http = require("http");

const BACKEND_PORT = 3001;
const BACKEND_URL = "http://127.0.0.1:" + BACKEND_PORT;

let backendProcess = null;

function healthCheck() {
  return new Promise((resolve) => {
    const req = http.get(BACKEND_URL + "/api/health", (res) => {
      let data = "";
      res.on("data", (c) => (data += c));
      res.on("end", () => {
        try {
          resolve(JSON.parse(data).ok === true);
        } catch (e) {
          resolve(false);
        }
      });
    });
    req.on("error", () => resolve(false));
    req.setTimeout(2000, () => {
      req.destroy();
      resolve(false);
    });
  });
}

async function waitForBackend(timeoutMs) {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    if (await healthCheck()) {
      return true;
    }
    await new Promise((r) => setTimeout(r, 500));
  }
  return false;
}

test.beforeAll(async () => {
  if (await healthCheck()) {
    return; // Reuse an already-running backend.
  }
  backendProcess = spawn("node", ["../server/server.js"], {
    cwd: __dirname,
    stdio: "ignore",
    detached: false
  });
  expect(await waitForBackend(15_000)).toBe(true);
});

test.afterAll(async () => {
  if (backendProcess != null) {
    backendProcess.kill();
    backendProcess = null;
  }
});

async function loadCsv(page, name, csvText) {
  await page.locator("#server-csv-file").setInputFiles({
    name,
    mimeType: "text/csv",
    buffer: Buffer.from(csvText)
  });
  await page.locator("#server-load-csv").click();
  await expect(page.locator("#server-config")).toBeVisible();
}

test("backend panel trains a small classification CSV and shows metrics",
    async ({page}) => {
  await page.goto("/");
  await expect(page.locator("#server-training-panel")).toBeVisible();

  await loadCsv(page, "test.csv", [
    "x,y,label",
    "1,1,1",
    "2,2,1",
    "3,3,1",
    "-1,-1,-1",
    "-2,-2,-1",
    "-3,-3,-1",
    "1,-1,-1",
    "-1,1,-1"
  ].join("\n"));

  await expect(page.locator("#server-csv-status")).toContainText("8 rows");

  // Target column dropdown is populated; last column selected by default.
  const options = await page.locator("#server-target-column option")
      .allTextContents();
  expect(options).toEqual(["x", "y", "label"]);
  await expect(page.locator("#server-target-column")).toHaveValue("label");

  // Train on the server.
  await page.locator("#server-train-button").click();
  await expect(page.locator("#server-status")).toContainText(
    "Training finished", {timeout: 60_000});

  // Metrics chips include accuracy and final loss.
  await expect(page.locator(".server-metric-name").first()).toBeVisible();
  const metricNames = await page.locator(".server-metric-name")
      .allTextContents();
  expect(metricNames.join(" ")).toContain("accuracy");

  // Loss curve + predictions table rendered.
  await expect(page.locator(".server-curve svg")).toBeVisible();
  await expect(page.locator(".server-predictions table tbody tr"))
      .toHaveCount(2); // 80% of 8 rows = 1-2 test samples.
});

test("backend panel trains housing regression (all 9 features)",
    async ({page}) => {
  await page.goto("/");
  await loadCsv(page, "housing.csv",
    require("fs").readFileSync("../Test_Data/housing.csv", "utf8"));

  await expect(page.locator("#server-csv-status")).toContainText("20,640");

  // Target column defaults to the last column; pick median_house_value.
  await page.locator("#server-target-column").selectOption(
    "median_house_value");

  // The suggested problem flips to regression for a numeric target
  // (the panel re-analyzes the CSV when the target column changes).
  await expect(page.locator("#server-problem")).toHaveValue("regression");

  // Speed up the run for the test.
  await page.locator("#server-layers").fill("6,3");
  await page.locator("#server-epochs").fill("40");

  await page.locator("#server-train-button").click();
  await expect(page.locator("#server-status")).toContainText(
    "Training finished", {timeout: 120_000});

  const metricNames = await page.locator(".server-metric-name")
      .allTextContents();
  expect(metricNames.join(" ")).toContain("r2");
  await expect(page.locator(".server-predictions table tbody tr").first())
      .toBeVisible();
});
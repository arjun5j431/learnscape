/**
 * Playwright config for the Deep Playground loss-landscape explorer.
 *
 * Serves the built app from ../dist on http://127.0.0.1:8123.
 * Run `npm run build` (includes `build:server-nn` → server/nn.js) in the
 * playground root BEFORE `npm test` here, or the webServer will serve a
 * stale/absent dist/ and the backend spec will fail.
 *
 * backend.spec.js spawns server/server.js on port 3001 (or reuses one
 * already running there).
 */
const {defineConfig} = require("@playwright/test");

module.exports = defineConfig({
  testDir: ".",
  testMatch: ["e2e.spec.js", "backend.spec.js", "csv-features.spec.js"],
  timeout: 120_000,
  expect: {timeout: 30_000},
  fullyParallel: false,
  workers: 1,
  reporter: [["list"]],
  use: {
    baseURL: "http://127.0.0.1:8123",
    headless: true,
    viewport: {width: 1440, height: 1000},
    actionTimeout: 30_000,
    trace: "retain-on-failure"
  },
  webServer: {
    command: "python3 -m http.server 8123 --bind 127.0.0.1",
    cwd: "../dist",
    url: "http://127.0.0.1:8123",
    reuseExistingServer: true,
    timeout: 30_000
  }
});
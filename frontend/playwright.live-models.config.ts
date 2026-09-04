import { defineConfig, devices } from "@playwright/test";

if (process.env.MATH_READER_RUN_LIVE_MODEL_E2E !== "1") {
  throw new Error(
    "Refusing to load the live-model Playwright lane without " +
      "MATH_READER_RUN_LIVE_MODEL_E2E=1. Ordinary test requests do not authorize provider calls.",
  );
}
if (process.env.CI || process.env.GITHUB_ACTIONS) {
  throw new Error(
    "Refusing to load the live-model Playwright lane in CI or GitHub Actions.",
  );
}

const APP_ORIGIN = process.env.PLAYWRIGHT_BASE_URL ?? "http://127.0.0.1:3102";
const API_ORIGIN = process.env.PLAYWRIGHT_API_ORIGIN ?? "http://127.0.0.1:8102";
process.env.PLAYWRIGHT_API_ORIGIN = new URL(API_ORIGIN).origin;

export default defineConfig({
  testDir: "./tests",
  testMatch: /live-model-tools\.spec\.ts/,
  fullyParallel: false,
  forbidOnly: true,
  retries: 0,
  workers: 1,
  timeout: 15 * 60 * 1_000,
  expect: { timeout: 30_000 },
  outputDir: "test-results-live-models",
  reporter: [
    ["list"],
    ["html", { open: "never", outputFolder: "playwright-report-live-models" }],
  ],
  use: {
    baseURL: APP_ORIGIN,
    screenshot: "only-on-failure",
    trace: "retain-on-failure",
  },
  projects: [
    {
      name: "chromium",
      use: { ...devices["Desktop Chrome"] },
    },
  ],
});

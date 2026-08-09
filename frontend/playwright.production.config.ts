import { defineConfig, devices } from "@playwright/test";

const APP_ORIGIN = process.env.PLAYWRIGHT_BASE_URL ?? "http://127.0.0.1:3101";
const API_ORIGIN = process.env.PLAYWRIGHT_API_ORIGIN ?? "http://127.0.0.1:8100";
process.env.PLAYWRIGHT_API_ORIGIN = API_ORIGIN;
const APP_URL = new URL(APP_ORIGIN);
const API_URL = new URL(API_ORIGIN);

export default defineConfig({
  testDir: "./tests",
  testMatch: /production-full-stack\.spec\.ts/,
  fullyParallel: false,
  forbidOnly: true,
  retries: process.env.CI ? 1 : 0,
  workers: 1,
  outputDir: "test-results-production",
  reporter: process.env.CI
    ? [
        ["dot"],
        [
          "html",
          { open: "never", outputFolder: "playwright-report-production" },
        ],
      ]
    : [
        ["list"],
        [
          "html",
          { open: "never", outputFolder: "playwright-report-production" },
        ],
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
  webServer: [
    {
      name: "real-backend",
      command: `bash scripts/run-playwright-full-stack-server.sh ${API_URL.port} ${APP_URL.port}`,
      cwd: "../backend",
      url: `${API_ORIGIN}/health`,
      reuseExistingServer: false,
      timeout: 120_000,
    },
    {
      name: "production-frontend",
      command: `bash scripts/run-production-e2e-server.sh ${APP_URL.hostname} ${APP_URL.port} ${API_ORIGIN}`,
      url: APP_ORIGIN,
      reuseExistingServer: false,
      timeout: 240_000,
    },
  ],
});

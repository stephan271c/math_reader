import { defineConfig, devices } from "@playwright/test";

const APP_ORIGIN = process.env.PLAYWRIGHT_BASE_URL ?? "http://127.0.0.1:3100";
const API_ORIGIN = new URL(
  process.env.PLAYWRIGHT_API_ORIGIN ?? "http://localhost:8000",
).origin;
process.env.PLAYWRIGHT_API_ORIGIN = API_ORIGIN;
const APP_URL = new URL(APP_ORIGIN);
const APP_PORT = APP_URL.port || (APP_URL.protocol === "https:" ? "443" : "80");
const ARTIFACT_SUFFIX = process.env.PLAYWRIGHT_ARTIFACT_SUFFIX
  ? `-${process.env.PLAYWRIGHT_ARTIFACT_SUFFIX}`
  : "";

/**
 * Read environment variables from file.
 * https://github.com/motdotla/dotenv
 */
// import dotenv from 'dotenv';
// import path from 'path';
// dotenv.config({ path: path.resolve(__dirname, '.env') });

/**
 * See https://playwright.dev/docs/test-configuration.
 */
export default defineConfig({
  testDir: "./tests",
  testIgnore: /(production-full-stack|live-model-tools)\.spec\.ts/,
  outputDir: `test-results${ARTIFACT_SUFFIX}`,
  /* Run tests in files in parallel */
  fullyParallel: true,
  /* Fail the build on CI if you accidentally left test.only in the source code. */
  forbidOnly: !!process.env.CI,
  /* Retry on CI only */
  retries: process.env.CI ? 2 : 0,
  /* Opt out of parallel tests on CI. */
  workers: process.env.CI ? 1 : undefined,
  /* Reporter to use. See https://playwright.dev/docs/test-reporters */
  reporter: process.env.CI
    ? [
        ["dot"],
        [
          "html",
          {
            open: "never",
            outputFolder: `playwright-report${ARTIFACT_SUFFIX}`,
          },
        ],
      ]
    : [
        ["list"],
        [
          "html",
          {
            open: "never",
            outputFolder: `playwright-report${ARTIFACT_SUFFIX}`,
          },
        ],
      ],
  /* Shared settings for all the projects below. See https://playwright.dev/docs/api/class-testoptions. */
  use: {
    /* Base URL to use in actions like `await page.goto('')`. */
    baseURL: APP_ORIGIN,

    /* Retain actionable artifacts without recording successful journeys. */
    screenshot: "only-on-failure",
    trace: "retain-on-failure",
  },

  /* Configure projects for major browsers */
  projects: [
    {
      name: "chromium",
      use: { ...devices["Desktop Chrome"] },
    },

    {
      name: "firefox",
      use: { ...devices["Desktop Firefox"] },
    },

    {
      name: "webkit",
      use: { ...devices["Desktop Safari"] },
    },

    /* Test against branded browsers. */
    // {
    //   name: 'Microsoft Edge',
    //   use: { ...devices['Desktop Edge'], channel: 'msedge' },
    // },
    // {
    //   name: 'Google Chrome',
    //   use: { ...devices['Desktop Chrome'], channel: 'chrome' },
    // },
  ],

  /* Run your local dev server before starting the tests */
  webServer: {
    command: `NEXT_PUBLIC_E2E=1 NEXT_PUBLIC_API_URL=${API_ORIGIN} MATH_READER_INTERNAL_API_URL=${API_ORIGIN} pnpm exec next dev --webpack --hostname ${APP_URL.hostname} --port ${APP_PORT}`,
    url: APP_ORIGIN,
    reuseExistingServer: process.env.PLAYWRIGHT_REUSE_SERVER === "1",
    timeout: 120 * 1000,
  },
});

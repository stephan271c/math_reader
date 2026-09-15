import { expect, test as base, type ConsoleMessage } from "@playwright/test";

import {
  installBrowserContractState,
  reportBrowserContractViolation,
  removeBrowserContractState,
} from "./browser-contract";
import { API_ORIGIN } from "./api-core";

export type ExpectedBrowserError =
  | string
  | Readonly<{
      browserName?: "chromium" | "firefox" | "webkit";
      message: string;
      optional?: boolean;
      repeatable?: boolean;
      urlPath?: string;
    }>;

type BrowserContractOptions = {
  expectedBrowserErrors: Readonly<{ entries: ExpectedBrowserError[] }>;
};

function errorText(message: ConsoleMessage): string {
  const sourceUrl = message.location().url;
  return `console.${message.type()}${sourceUrl ? ` [${sourceUrl}]` : ""}: ${message.text()}`;
}

function matchesExpectedBrowserError(
  expected: ExpectedBrowserError,
  detail: string,
  browserName: "chromium" | "firefox" | "webkit",
  sourceUrl?: string,
): boolean {
  if (typeof expected === "string") return detail.includes(expected);
  if (
    !detail.includes(expected.message) ||
    (expected.browserName !== undefined && expected.browserName !== browserName)
  ) {
    return false;
  }
  if (expected.urlPath === undefined) return true;
  if (!sourceUrl) return false;
  try {
    return new URL(sourceUrl).pathname === expected.urlPath;
  } catch {
    return false;
  }
}

export const test = base.extend<BrowserContractOptions>({
  expectedBrowserErrors: [{ entries: [] }, { option: true }],
  page: async ({ baseURL, browserName, expectedBrowserErrors, page }, use) => {
    if (!baseURL) throw new Error("Playwright baseURL is required.");
    const allowedOrigins = [new URL(baseURL).origin, API_ORIGIN];
    const state = installBrowserContractState(page, allowedOrigins);
    const remainingExpectedErrors = [...expectedBrowserErrors.entries];
    const captureBrowserError = (detail: string, sourceUrl?: string) => {
      const expectedIndex = remainingExpectedErrors.findIndex((expected) =>
        matchesExpectedBrowserError(expected, detail, browserName, sourceUrl),
      );
      if (expectedIndex >= 0) {
        const expected = remainingExpectedErrors[expectedIndex]!;
        if (typeof expected === "string" || expected.repeatable !== true) {
          remainingExpectedErrors.splice(expectedIndex, 1);
        }
      } else {
        state.violations.push(detail);
      }
    };
    const onConsole = (message: ConsoleMessage) => {
      if (message.type() !== "error") return;
      captureBrowserError(errorText(message), message.location().url);
    };
    const onPageError = (error: Error) => {
      captureBrowserError(`pageerror: ${error.message}`);
    };
    page.on("console", onConsole);
    page.on("pageerror", onPageError);
    await page.route("**/*", async (route) => {
      const url = new URL(route.request().url());
      if (
        url.protocol === "blob:" ||
        url.protocol === "data:" ||
        state.allowedOrigins.has(url.origin)
      ) {
        await route.continue();
        return;
      }
      // Contract violations flow through the same exact-match recorder as
      // unhandled mock routes so fixture self-tests can prove fail-closed
      // behavior without weakening ordinary journeys.
      reportBrowserContractViolation(
        page,
        `forbidden external request: ${route.request().method()} ${url.href}`,
      );
      await route.abort("blockedbyclient");
    });

    try {
      // Playwright names its fixture continuation `use`; this is not a React hook.
      // eslint-disable-next-line react-hooks/rules-of-hooks
      await use(page);
    } finally {
      page.off("console", onConsole);
      page.off("pageerror", onPageError);
      await page.unroute("**/*");
      removeBrowserContractState(page);
      state.violations.push(
        ...remainingExpectedErrors
          .filter(
            (expected) =>
              typeof expected === "string" || expected.optional !== true,
          )
          .map(
            (expected) =>
              `expected browser error was not observed: ${JSON.stringify(expected)}`,
          ),
        ...state.expectedViolations.map(
          (detail) =>
            `expected browser contract violation was not observed: ${detail}`,
        ),
      );
      expect(state.violations, "browser contract violations").toEqual([]);
    }
  },
});

export { expect };
export type { Locator, Page } from "@playwright/test";

import {
  expect,
  test as base,
  type ConsoleMessage,
  type Page,
} from "@playwright/test";

import { API_ORIGIN } from "./api-core";
import {
  installBrowserContractState,
  removeBrowserContractState,
} from "./browser-contract";

type BrowserContractOptions = {
  expectedBrowserErrors: string[];
};

function errorText(message: ConsoleMessage): string {
  return `console.${message.type()}: ${message.text()}`;
}

export const test = base.extend<BrowserContractOptions>({
  expectedBrowserErrors: [[], { option: true }],
  page: async ({ baseURL, expectedBrowserErrors, page }, use) => {
    if (!baseURL) throw new Error("Playwright baseURL is required.");
    const state = installBrowserContractState(page, [
      new URL(baseURL).origin,
      API_ORIGIN,
    ]);
    const remainingExpectedErrors = [...expectedBrowserErrors];
    const captureBrowserError = (detail: string) => {
      const expectedIndex = remainingExpectedErrors.findIndex((fragment) =>
        detail.includes(fragment),
      );
      if (expectedIndex >= 0) {
        remainingExpectedErrors.splice(expectedIndex, 1);
      } else {
        state.violations.push(detail);
      }
    };
    const onConsole = (message: ConsoleMessage) => {
      if (message.type() !== "error") return;
      captureBrowserError(errorText(message));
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
      state.violations.push(
        `forbidden external request: ${route.request().method()} ${url.href}`,
      );
      await route.abort("blockedbyclient");
    });

    try {
      await use(page);
    } finally {
      page.off("console", onConsole);
      page.off("pageerror", onPageError);
      await page.unroute("**/*");
      removeBrowserContractState(page);
      state.violations.push(
        ...remainingExpectedErrors.map(
          (fragment) => `expected browser error was not observed: ${fragment}`,
        ),
      );
      expect(state.violations, "browser contract violations").toEqual([]);
    }
  },
});

export { expect };
export type { Locator, Page } from "@playwright/test";

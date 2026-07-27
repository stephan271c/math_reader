import type { Page } from "@playwright/test";

type BrowserContractState = {
  allowedOrigins: Set<string>;
  violations: string[];
};

const states = new WeakMap<Page, BrowserContractState>();

export function installBrowserContractState(
  page: Page,
  allowedOrigins: Iterable<string>,
): BrowserContractState {
  const state = {
    allowedOrigins: new Set(allowedOrigins),
    violations: [],
  };
  states.set(page, state);
  return state;
}

export function allowBrowserOrigin(page: Page, origin: string): void {
  const state = states.get(page);
  if (!state) {
    throw new Error("Browser contract state was not installed for this page.");
  }
  state.allowedOrigins.add(new URL(origin).origin);
}

export function reportBrowserContractViolation(
  page: Page,
  detail: string,
): void {
  const state = states.get(page);
  if (!state) {
    throw new Error(
      `Browser contract violation before fixture setup: ${detail}`,
    );
  }
  state.violations.push(detail);
}

export function removeBrowserContractState(page: Page): void {
  states.delete(page);
}

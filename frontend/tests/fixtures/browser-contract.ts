import type { Page } from "@playwright/test";

type BrowserContractState = {
  allowedOrigins: Set<string>;
  expectedViolations: string[];
  violations: string[];
};

const states = new WeakMap<Page, BrowserContractState>();

export function installBrowserContractState(
  page: Page,
  allowedOrigins: Iterable<string>,
): BrowserContractState {
  const state = {
    allowedOrigins: new Set(allowedOrigins),
    expectedViolations: [],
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
  const expectedIndex = state.expectedViolations.indexOf(detail);
  if (expectedIndex >= 0) {
    state.expectedViolations.splice(expectedIndex, 1);
    return;
  }
  state.violations.push(detail);
}

export function expectBrowserContractViolation(
  page: Page,
  detail: string,
): void {
  const state = states.get(page);
  if (!state) {
    throw new Error("Browser contract state was not installed for this page.");
  }
  state.expectedViolations.push(detail);
}

export function removeBrowserContractState(page: Page): void {
  states.delete(page);
}

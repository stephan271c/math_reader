import { expect, type Page } from "@playwright/test";

const SETTINGS_STORAGE_KEY = "lg:chat:settings";

export const EXTRACTION_SETTINGS = {
  extractionApiKey: "frontend-extraction-key",
  extractionBaseUrl: "https://example.test/v1",
  extractionChunkLimit: 30000,
  extractionModel: "openai/test-extraction",
  extractionProvider: "openai",
  extractionReasoningEffort: "",
};

declare global {
  interface Window {
    __mathReaderCopiedText?: string;
  }
}

export async function installClipboardProbe(page: Page) {
  await page.addInitScript(() => {
    Object.defineProperty(navigator, "clipboard", {
      configurable: true,
      value: {
        readText: async () => window.__mathReaderCopiedText ?? "",
        writeText: async (text: string) => {
          window.__mathReaderCopiedText = text;
        },
      },
    });
  });
}

export async function seedExtractionSettings(page: Page) {
  await page.addInitScript(
    ({ key, state }) => {
      window.localStorage.setItem(key, JSON.stringify({ state, version: 3 }));
    },
    { key: SETTINGS_STORAGE_KEY, state: EXTRACTION_SETTINGS },
  );
}

export async function clickEmbedPdfShadowButton(page: Page, ariaLabel: string) {
  const clicked = await page.evaluate((label) => {
    const button = Array.from(document.querySelectorAll<HTMLElement>("*"))
      .flatMap((element) =>
        element.shadowRoot
          ? Array.from(
              element.shadowRoot.querySelectorAll<HTMLButtonElement>("button"),
            )
          : [],
      )
      .find((element) => element.getAttribute("aria-label") === label);

    button?.click();
    return !!button;
  }, ariaLabel);

  expect(clicked).toBe(true);
}

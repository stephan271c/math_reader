import { expect, type Locator, type Page } from "./test";

import { isPdfDocumentReady } from "./pdf-selection-interaction";

function escapeRegExp(value: string): string {
  return value.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

export function projectDocumentCard(page: Page, title: string): Locator {
  return page.getByRole("group", {
    exact: true,
    name: `Document: ${title}`,
  });
}

export function projectDocumentCardAction(card: Locator, title: string) {
  return card.getByRole("button", {
    name: new RegExp(`^(?:Open|Activate) ${escapeRegExp(title)}$`),
  });
}

export async function expectProjectDocumentActive(
  page: Page,
  documentId: string,
  title: string,
): Promise<void> {
  await expect(page.getByTestId("workspace-probe")).toHaveAttribute(
    "data-active-document-id",
    documentId,
    { timeout: 15_000 },
  );
  await expect(
    projectDocumentCard(page, title).getByRole("button", {
      exact: true,
      name: `Activate ${title}`,
    }),
  ).toHaveAttribute("aria-current", "true");
  await expect(page.locator("embedpdf-container")).toBeVisible();
  await expect
    .poll(() => isPdfDocumentReady(page, documentId), { timeout: 10_000 })
    .toBe(true);
}

export async function openOrActivateProjectDocument(
  page: Page,
  documentId: string,
  title: string,
): Promise<void> {
  const card = projectDocumentCard(page, title);
  await projectDocumentCardAction(card, title).click();
  await expectProjectDocumentActive(page, documentId, title);
}

export async function closeProjectDocument(page: Page, title: string) {
  const card = projectDocumentCard(page, title);
  await card
    .getByRole("button", { exact: true, name: `Document actions for ${title}` })
    .click();
  await page.getByRole("menuitem", { exact: true, name: "Close" }).click();
}

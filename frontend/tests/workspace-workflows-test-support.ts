import { expect, type Page } from "./fixtures/test";

import { readProbeState } from "./fixtures/workspace-persistence/pdf-workspace";
import {
  DOC_ALPHA_FIRST_ID,
  DOC_ALPHA_SECOND_ID,
  PROJECT_ALPHA_ID,
} from "./fixtures/workspace-persistence/projects-documents";

function projectDocumentCard(page: Page, title: string) {
  return page
    .getByText(title, { exact: true })
    .locator(
      "xpath=ancestor::div[.//button[normalize-space(.)='Open' or normalize-space(.)='Active' or normalize-space(.)='Activate']][1]",
    );
}

function projectRoute(projectId: string, documentIds: string[] = []) {
  const params = new URLSearchParams({ projectId });
  if (documentIds.length > 0) {
    params.set("documentIds", documentIds.join(","));
  }
  return `/?${params.toString()}`;
}

async function gotoAlphaProjectWithOpenDocuments(
  page: Page,
  documentIds: string[] = [DOC_ALPHA_FIRST_ID, DOC_ALPHA_SECOND_ID],
) {
  await page.goto(projectRoute(PROJECT_ALPHA_ID, documentIds));
  await expect
    .poll(() => readProbeState(page), { timeout: 20000 })
    .toMatchObject({
      projectId: PROJECT_ALPHA_ID,
      openDocumentIds: documentIds,
      activeDocumentId: documentIds[documentIds.length - 1] ?? null,
    });
}

async function expectOpenDocumentSet(page: Page, documentIds: string[]) {
  const expected = [...documentIds].sort();
  await expect
    .poll(
      async () => [...(await readProbeState(page)).openDocumentIds].sort(),
      { timeout: 20000 },
    )
    .toEqual(expected);
}

async function advanceActiveDocumentToPageTwo(page: Page, documentId: string) {
  await page.getByRole("button", { name: "Next Page" }).click();
  await expect
    .poll(async () => (await readProbeState(page)).currentPages[documentId], {
      timeout: 10000,
    })
    .toBe(2);
}

export {
  advanceActiveDocumentToPageTwo,
  expectOpenDocumentSet,
  gotoAlphaProjectWithOpenDocuments,
  projectDocumentCard,
  projectRoute,
};

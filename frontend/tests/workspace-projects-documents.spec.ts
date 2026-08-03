import { expect, test } from "./fixtures/test";

import { API_ORIGIN, corsHeaders } from "./fixtures/api-core";
import { twoPagePdfBuffer } from "./fixtures/api-factories";

import { selectThreadViaProject } from "./fixtures/workspace-persistence/chat";
import { readProbeState } from "./fixtures/workspace-persistence/pdf-workspace";
import {
  now,
  seedWorkspaceState,
} from "./fixtures/workspace-persistence/persistence";
import {
  DOC_ALPHA_FIRST_ID,
  DOC_ALPHA_SECOND_ID,
  DOC_ALPHA_THIRD_ID,
  DOC_BETA_ONLY_ID,
  DOC_MISSING_ID,
  openProjectDocumentsView,
  openSelectedProjectDetail,
  PROJECT_ALPHA_ID,
  PROJECT_BETA_ID,
  setupWorkspacePersistenceMocks,
} from "./fixtures/workspace-persistence/projects-documents";
import {
  expectOpenDocumentSet,
  gotoAlphaProjectWithOpenDocuments,
  projectDocumentCard,
} from "./workspace-workflows-test-support";

test("project replacement removes prior PDFs and fences stale open completion", async ({
  page,
}) => {
  const log = await setupWorkspacePersistenceMocks(page);
  await seedWorkspaceState(page, {
    activeProjectId: PROJECT_ALPHA_ID,
    projects: {
      [PROJECT_ALPHA_ID]: {
        activeDocumentId: DOC_ALPHA_SECOND_ID,
        openDocumentIds: [DOC_ALPHA_FIRST_ID, DOC_ALPHA_SECOND_ID],
        pageByDocumentId: {},
        updatedAt: now,
      },
      [PROJECT_BETA_ID]: {
        activeDocumentId: DOC_BETA_ONLY_ID,
        openDocumentIds: [DOC_BETA_ONLY_ID],
        pageByDocumentId: { [DOC_BETA_ONLY_ID]: 2 },
        updatedAt: now,
      },
    },
  });

  let markDelayedOpenStarted!: () => void;
  const delayedOpenStarted = new Promise<void>((resolve) => {
    markDelayedOpenStarted = resolve;
  });
  let releaseDelayedOpen!: () => void;
  const delayedOpenGate = new Promise<void>((resolve) => {
    releaseDelayedOpen = resolve;
  });
  let markDelayedOpenSettled!: () => void;
  const delayedOpenSettled = new Promise<void>((resolve) => {
    markDelayedOpenSettled = resolve;
  });
  await page.route(
    `${API_ORIGIN}/api/v1/documents/${DOC_ALPHA_THIRD_ID}/pdf`,
    async (route) => {
      markDelayedOpenStarted();
      await delayedOpenGate;
      try {
        await route.fulfill({
          body: twoPagePdfBuffer(),
          headers: {
            ...corsHeaders,
            "content-type": "application/pdf",
          },
          status: 200,
        });
      } finally {
        markDelayedOpenSettled();
      }
    },
  );

  try {
    await gotoAlphaProjectWithOpenDocuments(page);
    await openSelectedProjectDetail(page, "Alpha Persisted Project");
    await openProjectDocumentsView(page, "Alpha Persisted Project");
    const thirdCard = projectDocumentCard(page, "Alpha Third Paper");
    await thirdCard
      .getByRole("button", {
        exact: true,
        name: "Open Alpha Third Paper",
      })
      .click();
    await delayedOpenStarted;

    await openSelectedProjectDetail(page, "Beta Newest Project");
    await expectOpenDocumentSet(page, [DOC_BETA_ONLY_ID]);
    await expect
      .poll(() => readProbeState(page), { timeout: 20000 })
      .toMatchObject({
        projectId: PROJECT_BETA_ID,
        activeDocumentId: DOC_BETA_ONLY_ID,
        currentPages: { [DOC_BETA_ONLY_ID]: 2 },
      });

    releaseDelayedOpen();
    await delayedOpenSettled;
    // The route settlement is the obsolete operation's completion event; the
    // public probe below observes any resulting publication.
    await expectOpenDocumentSet(page, [DOC_BETA_ONLY_ID]);
    await expect
      .poll(() => readProbeState(page), { timeout: 20000 })
      .toMatchObject({
        projectId: PROJECT_BETA_ID,
        activeDocumentId: DOC_BETA_ONLY_ID,
        currentPages: { [DOC_BETA_ONLY_ID]: 2 },
      });
    expect(log.unhandledRequests).toEqual([]);
  } finally {
    releaseDelayedOpen();
  }
});

test("thread workspace metadata that references removed documents is omitted", async ({
  page,
}) => {
  const log = await setupWorkspacePersistenceMocks(page);

  await page.goto(`/?projectId=${PROJECT_ALPHA_ID}`);
  await selectThreadViaProject(
    page,
    "Alpha Persisted Project",
    "Stale Alpha Workspace",
  );

  await expect
    .poll(() => readProbeState(page), { timeout: 20000 })
    .toMatchObject({
      projectId: PROJECT_ALPHA_ID,
      openDocumentIds: [DOC_ALPHA_FIRST_ID],
      activeDocumentId: DOC_ALPHA_FIRST_ID,
      currentPages: { [DOC_ALPHA_FIRST_ID]: 2 },
    });
  expect(log.documentPdfRequests).not.toContain(DOC_MISSING_ID);
});

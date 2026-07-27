import { expect, test } from "./fixtures/test";

import {
  expectRestoredProjectAWorkspace,
  readProbeState,
} from "./fixtures/workspace-persistence/pdf-workspace";
import {
  now,
  persistedProjectAWorkspace,
  readWorkspaceState,
  seedWorkspaceState,
  writeWorkspaceState,
} from "./fixtures/workspace-persistence/persistence";
import {
  DOC_ALPHA_FIRST_ID,
  DOC_ALPHA_SECOND_ID,
  DOC_BETA_ONLY_ID,
  DOC_MISSING_ID,
  LOCAL_ONLY_DOCUMENT_ID,
  PROJECT_ALPHA_ID,
  PROJECT_BETA_ID,
  PROJECT_MISSING_ID,
  setupWorkspacePersistenceMocks,
} from "./fixtures/workspace-persistence/projects-documents";
import {
  advanceActiveDocumentToPageTwo,
  gotoAlphaProjectWithOpenDocuments,
  projectRoute,
} from "./workspace-workflows-test-support";

test("root load restores persisted workspace instead of the first API project", async ({
  page,
}) => {
  await setupWorkspacePersistenceMocks(page);
  await seedWorkspaceState(page, persistedProjectAWorkspace());

  await page.goto("/");
  await expectRestoredProjectAWorkspace(page);
});

test("user-created workspace snapshot persists and restores on root navigation", async ({
  page,
}) => {
  await setupWorkspacePersistenceMocks(page);

  await page.goto("/");
  await expect(page.getByRole("heading", { name: "Projects" })).toBeVisible();

  await expect(
    page.getByRole("button", { name: "Beta Newest Project", exact: true }),
  ).toBeVisible();
  await gotoAlphaProjectWithOpenDocuments(page);
  await expect
    .poll(() => readProbeState(page), { timeout: 20000 })
    .toMatchObject({ currentPages: { [DOC_ALPHA_SECOND_ID]: 1 } });
  await advanceActiveDocumentToPageTwo(page, DOC_ALPHA_SECOND_ID);

  await expect
    .poll(
      () =>
        readWorkspaceState(page).then((state) => ({
          activeDocumentId:
            state?.projects[PROJECT_ALPHA_ID]?.activeDocumentId ?? null,
          activeProjectId: state?.activeProjectId ?? null,
          secondPage:
            state?.projects[PROJECT_ALPHA_ID]?.pageByDocumentId[
              DOC_ALPHA_SECOND_ID
            ] ?? null,
        })),
      { timeout: 20000 },
    )
    .toEqual({
      activeDocumentId: DOC_ALPHA_SECOND_ID,
      activeProjectId: PROJECT_ALPHA_ID,
      secondPage: 2,
    });

  await page.goto("/");
  await expect
    .poll(() => readProbeState(page), { timeout: 20000 })
    .toMatchObject({
      projectId: PROJECT_ALPHA_ID,
      openDocumentIds: [DOC_ALPHA_FIRST_ID, DOC_ALPHA_SECOND_ID],
      activeDocumentId: DOC_ALPHA_SECOND_ID,
      currentPages: { [DOC_ALPHA_SECOND_ID]: 2 },
    });
});

test("explicit URL project and document query parameters override persistence", async ({
  page,
}) => {
  await setupWorkspacePersistenceMocks(page);
  await seedWorkspaceState(page, persistedProjectAWorkspace());

  await page.goto(projectRoute(PROJECT_BETA_ID));

  await expect
    .poll(() => readProbeState(page))
    .toMatchObject({ projectId: PROJECT_BETA_ID, openDocumentIds: [] });

  await writeWorkspaceState(page, persistedProjectAWorkspace());
  await page.goto(projectRoute(PROJECT_BETA_ID, [DOC_BETA_ONLY_ID]));

  await expect
    .poll(() => readProbeState(page), { timeout: 20000 })
    .toMatchObject({
      projectId: PROJECT_BETA_ID,
      openDocumentIds: [DOC_BETA_ONLY_ID],
      activeDocumentId: DOC_BETA_ONLY_ID,
    });
});

test("stale persisted project and document IDs are ignored without error toasts", async ({
  page,
}) => {
  await setupWorkspacePersistenceMocks(page);
  await seedWorkspaceState(page, {
    activeProjectId: PROJECT_MISSING_ID,
    projects: {
      [PROJECT_MISSING_ID]: {
        openDocumentIds: [DOC_MISSING_ID],
        activeDocumentId: DOC_MISSING_ID,
        pageByDocumentId: { [DOC_MISSING_ID]: 3 },
        updatedAt: now,
      },
      [PROJECT_ALPHA_ID]: {
        openDocumentIds: [
          DOC_ALPHA_FIRST_ID,
          DOC_MISSING_ID,
          DOC_ALPHA_SECOND_ID,
        ],
        activeDocumentId: DOC_MISSING_ID,
        pageByDocumentId: {
          [DOC_ALPHA_FIRST_ID]: 2,
          [DOC_MISSING_ID]: 5,
        },
        updatedAt: now,
      },
    },
  });

  await page.goto("/");
  await expect
    .poll(() => readProbeState(page))
    .toMatchObject({ projectId: PROJECT_BETA_ID, openDocumentIds: [] });
  await expect(
    page.getByText(/Failed to open PDF|Failed to load PDF|Could not/),
  ).toHaveCount(0);

  await page.goto(projectRoute(PROJECT_ALPHA_ID));
  await expect
    .poll(() => readProbeState(page), { timeout: 20000 })
    .toMatchObject({
      projectId: PROJECT_ALPHA_ID,
      openDocumentIds: [DOC_ALPHA_FIRST_ID, DOC_ALPHA_SECOND_ID],
      activeDocumentId: DOC_ALPHA_SECOND_ID,
    });
});

test("local-only and invalid document IDs are not restored or fetched as PDFs", async ({
  page,
}) => {
  const log = await setupWorkspacePersistenceMocks(page);
  await seedWorkspaceState(page, {
    activeProjectId: PROJECT_ALPHA_ID,
    projects: {
      [PROJECT_ALPHA_ID]: {
        openDocumentIds: [LOCAL_ONLY_DOCUMENT_ID, DOC_ALPHA_FIRST_ID],
        activeDocumentId: LOCAL_ONLY_DOCUMENT_ID,
        pageByDocumentId: {
          [LOCAL_ONLY_DOCUMENT_ID]: 9,
          [DOC_ALPHA_FIRST_ID]: 2,
        },
        updatedAt: now,
      },
    },
  });

  await page.goto("/");

  await expect
    .poll(() => readProbeState(page), { timeout: 20000 })
    .toMatchObject({
      projectId: PROJECT_ALPHA_ID,
      openDocumentIds: [DOC_ALPHA_FIRST_ID],
      activeDocumentId: DOC_ALPHA_FIRST_ID,
    });
  expect(log.documentPdfRequests).not.toContain(LOCAL_ONLY_DOCUMENT_ID);
});

import { expect, test } from "@playwright/test";

import {
  DOC_ALPHA_FIRST_ID,
  DOC_ALPHA_SECOND_ID,
  DOC_BETA_ONLY_ID,
  DOC_MISSING_ID,
  expectRestoredProjectAWorkspace,
  LOCAL_ONLY_DOCUMENT_ID,
  now,
  openDocumentFromProjects,
  openProjectsView,
  persistedProjectAWorkspace,
  PROJECT_ALPHA_ID,
  PROJECT_BETA_ID,
  PROJECT_MISSING_ID,
  readProbeState,
  readWorkspaceState,
  reportDocumentPage,
  selectThreadFromHistory,
  seedWorkspaceState,
  setupWorkspacePersistenceMocks,
  writeWorkspaceState,
} from "./fixtures/workspace-persistence";

test("root load restores persisted workspace instead of the first API project", async ({
  page,
}) => {
  await setupWorkspacePersistenceMocks(page);
  await seedWorkspaceState(page, persistedProjectAWorkspace());

  await page.goto("/");
  await openProjectsView(page);

  await expect(
    page.getByRole("button", {
      name: "Rename project Alpha Persisted Project",
    }),
  ).toBeVisible();
  await expect(
    page.getByText("Alpha First Paper", { exact: true }),
  ).toBeVisible();
  await expect(
    page.getByText("Alpha Second Paper", { exact: true }),
  ).toBeVisible();

  await expectRestoredProjectAWorkspace(page);
});

test("user-created workspace snapshot persists and restores on root navigation", async ({
  page,
}) => {
  await setupWorkspacePersistenceMocks(page);

  await page.goto("/");
  await openProjectsView(page);

  await expect(
    page.getByRole("button", { name: "Rename project Beta Newest Project" }),
  ).toBeVisible();
  await page.getByLabel("Switch project").selectOption(PROJECT_ALPHA_ID);
  await expect(
    page.getByRole("button", {
      name: "Rename project Alpha Persisted Project",
    }),
  ).toBeVisible();

  await openDocumentFromProjects(page, "Alpha First Paper");
  await openDocumentFromProjects(page, "Alpha Second Paper");
  await reportDocumentPage(page, DOC_ALPHA_FIRST_ID, 2);

  await expect
    .poll(
      () =>
        readWorkspaceState(page).then(
          (state) => state?.activeProjectId ?? null,
        ),
      { timeout: 20000 },
    )
    .toBe(PROJECT_ALPHA_ID);

  await page.goto("/");
  await openProjectsView(page);
  await expectRestoredProjectAWorkspace(page);

  await page.waitForTimeout(1100);
  await reportDocumentPage(page, DOC_ALPHA_FIRST_ID, 1);
  await expect
    .poll(() => readProbeState(page), { timeout: 10000 })
    .toMatchObject({
      currentPages: { [DOC_ALPHA_FIRST_ID]: 1 },
    });
});

test("explicit URL project and document query parameters override persistence", async ({
  page,
}) => {
  await setupWorkspacePersistenceMocks(page);
  await seedWorkspaceState(page, persistedProjectAWorkspace());

  await page.goto(`/?projectId=${PROJECT_BETA_ID}`);
  await openProjectsView(page);

  await expect(
    page.getByRole("button", { name: "Rename project Beta Newest Project" }),
  ).toBeVisible();
  await expect
    .poll(() => readProbeState(page))
    .toMatchObject({ projectId: PROJECT_BETA_ID, openDocumentIds: [] });

  await writeWorkspaceState(page, persistedProjectAWorkspace());
  await page.goto(
    `/?projectId=${PROJECT_BETA_ID}&documentIds=${encodeURIComponent(
      DOC_BETA_ONLY_ID,
    )}`,
  );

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
  await openProjectsView(page);

  await expect(
    page.getByRole("button", { name: "Rename project Beta Newest Project" }),
  ).toBeVisible();
  await expect
    .poll(() => readProbeState(page))
    .toMatchObject({ projectId: PROJECT_BETA_ID, openDocumentIds: [] });
  await expect(
    page.getByText(/Failed to open PDF|Failed to load PDF|Could not/),
  ).toHaveCount(0);

  await page.getByLabel("Switch project").selectOption(PROJECT_ALPHA_ID);
  await expect
    .poll(() => readProbeState(page), { timeout: 20000 })
    .toMatchObject({
      projectId: PROJECT_ALPHA_ID,
      openDocumentIds: [DOC_ALPHA_FIRST_ID, DOC_ALPHA_SECOND_ID],
      activeDocumentId: DOC_ALPHA_FIRST_ID,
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
  await openProjectsView(page);

  await expect
    .poll(() => readProbeState(page), { timeout: 20000 })
    .toMatchObject({
      projectId: PROJECT_ALPHA_ID,
      openDocumentIds: [DOC_ALPHA_FIRST_ID],
      activeDocumentId: DOC_ALPHA_FIRST_ID,
    });
  expect(log.documentPdfRequests).not.toContain(LOCAL_ONLY_DOCUMENT_ID);
});

test("saved thread workspace restores and switching threads reconciles open PDFs", async ({
  page,
}) => {
  await setupWorkspacePersistenceMocks(page);

  await page.goto(`/?projectId=${PROJECT_ALPHA_ID}`);
  await selectThreadFromHistory(page, "Saved Alpha Workspace");

  await expect
    .poll(() => readProbeState(page), { timeout: 20000 })
    .toMatchObject({
      projectId: PROJECT_ALPHA_ID,
      openDocumentIds: [DOC_ALPHA_FIRST_ID, DOC_ALPHA_SECOND_ID],
      activeDocumentId: DOC_ALPHA_SECOND_ID,
      currentPages: { [DOC_ALPHA_FIRST_ID]: 2 },
    });

  await selectThreadFromHistory(page, "Empty Alpha Workspace");

  await expect
    .poll(() => readProbeState(page), { timeout: 20000 })
    .toMatchObject({
      projectId: PROJECT_ALPHA_ID,
      openDocumentIds: [],
      activeDocumentId: null,
    });
});

import { expect, test, type Page } from "@playwright/test";

import { API_ORIGIN, corsHeaders, errorResponse } from "./fixtures/api-core";

import {
  DOC_ALPHA_FIRST_ID,
  DOC_ALPHA_SECOND_ID,
  DOC_BETA_ONLY_ID,
  DOC_MISSING_ID,
  expectRestoredProjectAWorkspace,
  LOCAL_ONLY_DOCUMENT_ID,
  now,
  openProjectDocumentsView,
  openSelectedProjectDetail,
  persistedProjectAWorkspace,
  PROJECT_ALPHA_ID,
  PROJECT_BETA_ID,
  PROJECT_MISSING_ID,
  readProbeState,
  readWorkspaceState,
  reportDocumentPage,
  selectThreadViaProject,
  seedWorkspaceState,
  setupWorkspacePersistenceMocks,
  writeWorkspaceState,
} from "./fixtures/workspace-persistence";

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

test("PDF hydration failure stays above and isolates the embedded viewer", async ({
  page,
}) => {
  await setupWorkspacePersistenceMocks(page);
  let pdfAttempts = 0;
  await page.route(
    `${API_ORIGIN}/api/v1/documents/${DOC_ALPHA_FIRST_ID}/pdf`,
    async (route) => {
      pdfAttempts += 1;
      await route.fulfill({
        body: JSON.stringify(
          errorResponse("pdf_unavailable", "PDF temporarily unavailable."),
        ),
        headers: {
          ...corsHeaders,
          "content-type": "application/json",
        },
        status: 503,
      });
    },
  );

  await page.goto(projectRoute(PROJECT_ALPHA_ID, [DOC_ALPHA_FIRST_ID]));

  const alert = page.getByRole("alert", {
    name: "Failed to load PDF workspace",
  });
  const retry = page.getByRole("button", { name: "Retry" });
  const viewerLayer = page.getByTestId("pdf-viewer-interaction-layer");
  const recoverySurface = alert.locator("xpath=../..");

  await expect(alert).toBeVisible();
  await expect(retry).toBeFocused();
  await expect(viewerLayer).toHaveAttribute("inert", "");
  await expect(viewerLayer).toHaveAttribute("aria-hidden", "true");
  await expect(page.getByText("Open a paper to start reading")).toHaveCount(0);
  expect(
    await viewerLayer.evaluate((element) => (element as HTMLElement).inert),
  ).toBe(true);
  expect(
    await viewerLayer.evaluate(
      (element) => getComputedStyle(element).pointerEvents,
    ),
  ).toBe("none");
  expect(
    await recoverySurface.evaluate((surface) => {
      const rect = surface.getBoundingClientRect();
      const paintedElement = document.elementFromPoint(
        rect.left + rect.width / 2,
        rect.top + rect.height / 2,
      );
      return paintedElement !== null && surface.contains(paintedElement);
    }),
  ).toBe(true);

  const viewerFocusable = viewerLayer.locator("button, [tabindex]").first();
  await expect(viewerFocusable).toBeAttached();
  expect(
    await viewerFocusable.evaluate((element) => {
      (element as HTMLElement).focus();
      const root = element.getRootNode();
      return (
        document.activeElement === element ||
        (root instanceof ShadowRoot && root.activeElement === element)
      );
    }),
  ).toBe(false);

  await retry.evaluate((button) => {
    (button as HTMLElement).click();
    (button as HTMLElement).click();
  });
  await expect.poll(() => pdfAttempts).toBe(2);
  await expect(alert).toBeVisible();
  await expect(
    page.getByRole("alert", { name: "Failed to load PDF workspace" }),
  ).toHaveCount(1);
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

test("saved thread workspace restores and switching threads reconciles open PDFs", async ({
  page,
}) => {
  await setupWorkspacePersistenceMocks(page);

  await page.goto(`/?projectId=${PROJECT_ALPHA_ID}`);
  await selectThreadViaProject(
    page,
    "Alpha Persisted Project",
    "Saved Alpha Workspace",
  );

  await expect
    .poll(() => readProbeState(page), { timeout: 20000 })
    .toMatchObject({
      projectId: PROJECT_ALPHA_ID,
      openDocumentIds: [DOC_ALPHA_FIRST_ID, DOC_ALPHA_SECOND_ID],
      activeDocumentId: DOC_ALPHA_SECOND_ID,
      currentPages: { [DOC_ALPHA_FIRST_ID]: 2 },
    });

  await selectThreadViaProject(
    page,
    "Alpha Persisted Project",
    "Empty Alpha Workspace",
  );

  await expect
    .poll(() => readProbeState(page), { timeout: 20000 })
    .toMatchObject({
      projectId: PROJECT_ALPHA_ID,
      openDocumentIds: [],
      activeDocumentId: null,
    });
});

test("selected-thread PDF changes persist only to the project workspace", async ({
  page,
}) => {
  await setupWorkspacePersistenceMocks(page);
  const standaloneWorkspaceRequests: string[] = [];
  page.on("request", (request) => {
    const url = new URL(request.url());
    if (url.pathname.endsWith("/workspace-state")) {
      standaloneWorkspaceRequests.push(`${request.method()} ${url.pathname}`);
    }
  });

  await page.goto(`/?projectId=${PROJECT_ALPHA_ID}`);
  await selectThreadViaProject(
    page,
    "Alpha Persisted Project",
    "Saved Alpha Workspace",
  );

  await expectRestoredProjectAWorkspace(page);
  await openProjectDocumentsView(page, "Alpha Persisted Project");

  const navigationPanel = page.locator("aside").first();
  await navigationPanel.getByLabel("Close Alpha Second Paper").click();
  await expect
    .poll(() => readProbeState(page), { timeout: 20000 })
    .toMatchObject({
      projectId: PROJECT_ALPHA_ID,
      openDocumentIds: [DOC_ALPHA_FIRST_ID],
      activeDocumentId: DOC_ALPHA_FIRST_ID,
    });
  await reportDocumentPage(page, DOC_ALPHA_FIRST_ID, 2);
  await expect
    .poll(() => readProbeState(page), { timeout: 20000 })
    .toMatchObject({
      currentPages: { [DOC_ALPHA_FIRST_ID]: 2 },
    });
  await expect
    .poll(() => readWorkspaceState(page), { timeout: 20000 })
    .toMatchObject({
      projects: {
        [PROJECT_ALPHA_ID]: {
          activeDocumentId: DOC_ALPHA_FIRST_ID,
          openDocumentIds: [DOC_ALPHA_FIRST_ID],
          pageByDocumentId: { [DOC_ALPHA_FIRST_ID]: 2 },
        },
      },
    });

  const secondCard = projectDocumentCard(page, "Alpha Second Paper");
  await secondCard.getByRole("button", { name: "Open" }).click();
  await expect(secondCard.getByRole("button", { name: "Active" })).toBeVisible({
    timeout: 15000,
  });
  await expect
    .poll(() => readProbeState(page), { timeout: 20000 })
    .toMatchObject({
      projectId: PROJECT_ALPHA_ID,
      openDocumentIds: [DOC_ALPHA_FIRST_ID, DOC_ALPHA_SECOND_ID],
      activeDocumentId: DOC_ALPHA_SECOND_ID,
      currentPages: {
        [DOC_ALPHA_FIRST_ID]: 2,
        [DOC_ALPHA_SECOND_ID]: 1,
      },
    });
  await expect
    .poll(() => readWorkspaceState(page), { timeout: 20000 })
    .toMatchObject({
      projects: {
        [PROJECT_ALPHA_ID]: {
          activeDocumentId: DOC_ALPHA_SECOND_ID,
          openDocumentIds: [DOC_ALPHA_FIRST_ID, DOC_ALPHA_SECOND_ID],
          pageByDocumentId: {
            [DOC_ALPHA_FIRST_ID]: 2,
            [DOC_ALPHA_SECOND_ID]: 1,
          },
        },
      },
    });
  expect(standaloneWorkspaceRequests).toEqual([]);
});

test("rejected chat admission leaves selected-thread PDFs open without a workspace-removal toast", async ({
  page,
}) => {
  await setupWorkspacePersistenceMocks(page);
  await page.route(
    `${API_ORIGIN}/api/v1/chat/threads/*/runs`,
    async (route) => {
      await route.fulfill({
        body: JSON.stringify(
          errorResponse(
            "chat_workspace_state_invalid",
            "Workspace command rejected.",
          ),
        ),
        headers: {
          ...corsHeaders,
          "content-type": "application/json",
        },
        status: 422,
      });
    },
  );

  await page.goto(`/?projectId=${PROJECT_ALPHA_ID}`);
  await selectThreadViaProject(
    page,
    "Alpha Persisted Project",
    "Saved Alpha Workspace",
  );
  await expectRestoredProjectAWorkspace(page);

  const composer = page.getByPlaceholder("Ask about the open PDFs...");
  await composer.fill("Reject this workspace command");
  await page.keyboard.press("Enter");
  await expect(composer).toHaveValue("Reject this workspace command");

  await expect
    .poll(() => readProbeState(page), { timeout: 20000 })
    .toMatchObject({
      projectId: PROJECT_ALPHA_ID,
      openDocumentIds: [DOC_ALPHA_FIRST_ID, DOC_ALPHA_SECOND_ID],
      activeDocumentId: DOC_ALPHA_SECOND_ID,
      currentPages: { [DOC_ALPHA_FIRST_ID]: 2 },
    });
  await expect(
    page.getByText("Some PDFs were removed from this thread workspace."),
  ).toHaveCount(0);
});

test("project workspace updates do not patch thread workspace without a selected thread", async ({
  page,
}) => {
  await setupWorkspacePersistenceMocks(page);

  await gotoAlphaProjectWithOpenDocuments(page, [DOC_ALPHA_FIRST_ID]);
  await expect(page).not.toHaveURL(/threadId=/);
  await openSelectedProjectDetail(page, "Alpha Persisted Project");
  await openProjectDocumentsView(page, "Alpha Persisted Project");

  await expect
    .poll(() => readWorkspaceState(page), { timeout: 20000 })
    .toMatchObject({
      activeProjectId: PROJECT_ALPHA_ID,
      projects: {
        [PROJECT_ALPHA_ID]: {
          activeDocumentId: DOC_ALPHA_FIRST_ID,
          openDocumentIds: [DOC_ALPHA_FIRST_ID],
          pageByDocumentId: { [DOC_ALPHA_FIRST_ID]: 1 },
        },
      },
    });

  const navigationPanel = page.locator("aside").first();
  await navigationPanel.getByLabel("Close Alpha First Paper").click();
  await expect
    .poll(() => readProbeState(page), { timeout: 20000 })
    .toMatchObject({
      projectId: PROJECT_ALPHA_ID,
      openDocumentIds: [],
      activeDocumentId: null,
    });

  const secondCard = projectDocumentCard(page, "Alpha Second Paper");
  await secondCard.getByRole("button", { name: "Open" }).click();
  await expect(secondCard.getByRole("button", { name: "Active" })).toBeVisible({
    timeout: 15000,
  });
  await expect
    .poll(() => readProbeState(page), { timeout: 20000 })
    .toMatchObject({
      projectId: PROJECT_ALPHA_ID,
      openDocumentIds: [DOC_ALPHA_SECOND_ID],
      activeDocumentId: DOC_ALPHA_SECOND_ID,
      currentPages: { [DOC_ALPHA_SECOND_ID]: 1 },
    });
  await expect(page).not.toHaveURL(/threadId=/);
});

test("project plus keeps currently opened PDFs for a new-thread entry", async ({
  page,
}) => {
  await setupWorkspacePersistenceMocks(page);

  await gotoAlphaProjectWithOpenDocuments(page);
  await reportDocumentPage(page, DOC_ALPHA_FIRST_ID, 2);

  await expectRestoredProjectAWorkspace(page);
  await expect(page.getByRole("heading", { name: "Projects" })).toBeVisible();
  await page
    .getByRole("button", { name: "Alpha Persisted Project", exact: true })
    .hover();
  const newThreadButton = page.getByLabel(
    "New thread in Alpha Persisted Project",
  );
  await expect(newThreadButton).toBeEnabled();
  await newThreadButton.click();

  await expect(
    page.getByRole("heading", { name: "Alpha Persisted Project" }),
  ).toBeVisible();
  await expectRestoredProjectAWorkspace(page);
});

test("new-thread submit creates an empty thread with the open PDF workspace", async ({
  page,
}) => {
  const log = await setupWorkspacePersistenceMocks(page);

  await gotoAlphaProjectWithOpenDocuments(page);
  await reportDocumentPage(page, DOC_ALPHA_FIRST_ID, 2);
  await expectRestoredProjectAWorkspace(page);

  await page
    .getByPlaceholder("Ask about the open PDFs...")
    .fill("Persist this workspace");
  await page.keyboard.press("Enter");

  await expect.poll(() => log.threadCreateBodies.length).toBe(1);
  const createdThreadId = log.threadCreateBodies[0].threadId;
  await expect(page).toHaveURL(new RegExp(`threadId=${createdThreadId}`));
  expect(log.threadCreateBodies[0]).toMatchObject({
    projectId: PROJECT_ALPHA_ID,
    threadId: expect.any(String),
    body: {
      title: "Persist this workspace",
      workspaceState: {
        activeDocumentId: DOC_ALPHA_SECOND_ID,
        openDocumentIds: [DOC_ALPHA_FIRST_ID, DOC_ALPHA_SECOND_ID],
        pageByDocumentId: {
          [DOC_ALPHA_FIRST_ID]: 2,
          [DOC_ALPHA_SECOND_ID]: 1,
        },
      },
    },
  });
  await expect.poll(() => log.startBodies.length).toBe(1);
  expect(log.startBodies[0]).toMatchObject({
    message: "Persist this workspace",
    message_id: expect.any(String),
  });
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

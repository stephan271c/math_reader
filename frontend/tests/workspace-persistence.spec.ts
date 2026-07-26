import { expect, test, type Page } from "@playwright/test";

import { API_ORIGIN, corsHeaders, errorResponse } from "./fixtures/api-core";
import { twoPagePdfBuffer } from "./fixtures/api-factories";

import {
  DOC_ALPHA_FIRST_ID,
  DOC_ALPHA_SECOND_ID,
  DOC_ALPHA_THIRD_ID,
  DOC_BETA_ONLY_ID,
  DOC_MISSING_ID,
  EARLY_ASSISTANT_MESSAGE,
  EARLY_ASSISTANT_MESSAGE_ID,
  EARLY_HUMAN_MESSAGE,
  expectRestoredProjectAWorkspace,
  LATE_ASSISTANT_MESSAGE,
  LATE_HUMAN_MESSAGE,
  LOCAL_ONLY_DOCUMENT_ID,
  now,
  openProjectDocumentsView,
  openSelectedProjectDetail,
  persistedProjectAWorkspace,
  PROJECT_ALPHA_ID,
  PROJECT_BETA_ID,
  PROJECT_MISSING_ID,
  readCanonicalThread,
  readCanonicalThreadMessages,
  readProbeState,
  readWorkspaceState,
  reportDocumentPage,
  selectThreadViaProject,
  seedWorkspaceState,
  setupWorkspacePersistenceMocks,
  THREAD_ALPHA_FORK_ID,
  THREAD_ALPHA_SAVED_ID,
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

  await page.waitForTimeout(1100);
  await page.getByRole("button", { name: "Previous Page" }).click();
  await expect
    .poll(() => readProbeState(page), { timeout: 10000 })
    .toMatchObject({
      currentPages: { [DOC_ALPHA_SECOND_ID]: 1 },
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

test("saved thread resume unions same-project PDFs and restores saved focus", async ({
  page,
}) => {
  const log = await setupWorkspacePersistenceMocks(page);

  await gotoAlphaProjectWithOpenDocuments(page, [DOC_ALPHA_FIRST_ID]);
  await selectThreadViaProject(
    page,
    "Alpha Persisted Project",
    "Saved Alpha Workspace",
  );

  await expectOpenDocumentSet(page, [
    DOC_ALPHA_FIRST_ID,
    DOC_ALPHA_SECOND_ID,
    DOC_ALPHA_THIRD_ID,
  ]);
  await expect
    .poll(() => readProbeState(page), { timeout: 20000 })
    .toMatchObject({
      projectId: PROJECT_ALPHA_ID,
      activeDocumentId: DOC_ALPHA_THIRD_ID,
      currentPages: { [DOC_ALPHA_THIRD_ID]: 2 },
    });
  expect(log.unhandledRequests).toEqual([]);
});

test("empty thread resume preserves focus and permits later PDF opens", async ({
  page,
}) => {
  const log = await setupWorkspacePersistenceMocks(page);

  await gotoAlphaProjectWithOpenDocuments(page, [DOC_ALPHA_FIRST_ID]);
  await advanceActiveDocumentToPageTwo(page, DOC_ALPHA_FIRST_ID);

  await selectThreadViaProject(
    page,
    "Alpha Persisted Project",
    "Empty Alpha Workspace",
  );

  await expect
    .poll(() => readProbeState(page), { timeout: 20000 })
    .toMatchObject({
      projectId: PROJECT_ALPHA_ID,
      openDocumentIds: [DOC_ALPHA_FIRST_ID],
      activeDocumentId: DOC_ALPHA_FIRST_ID,
      currentPages: { [DOC_ALPHA_FIRST_ID]: 2 },
    });

  await openProjectDocumentsView(page, "Alpha Persisted Project");
  const secondCard = projectDocumentCard(page, "Alpha Second Paper");
  await secondCard.getByRole("button", { name: "Open" }).click();
  await expect(secondCard.getByRole("button", { name: "Active" })).toBeVisible({
    timeout: 15000,
  });
  await expectOpenDocumentSet(page, [DOC_ALPHA_FIRST_ID, DOC_ALPHA_SECOND_ID]);

  // This is the former delayed-synchronization window: the negative assertion
  // proves no obsolete delayed work can remove the user-opened document.
  await page.waitForTimeout(800);
  await expect
    .poll(() => readProbeState(page), { timeout: 20000 })
    .toMatchObject({
      projectId: PROJECT_ALPHA_ID,
      activeDocumentId: DOC_ALPHA_SECOND_ID,
      currentPages: {
        [DOC_ALPHA_FIRST_ID]: 2,
        [DOC_ALPHA_SECOND_ID]: 1,
      },
    });
  await expectOpenDocumentSet(page, [DOC_ALPHA_FIRST_ID, DOC_ALPHA_SECOND_ID]);
  expect(log.unhandledRequests).toEqual([]);
});

test("existing-thread workspace changes persist only at the next human turn", async ({
  page,
}) => {
  const log = await setupWorkspacePersistenceMocks(page);
  await page.goto(`/?projectId=${PROJECT_ALPHA_ID}`);
  await selectThreadViaProject(
    page,
    "Alpha Persisted Project",
    "Saved Alpha Workspace",
  );

  await expectOpenDocumentSet(page, [DOC_ALPHA_SECOND_ID, DOC_ALPHA_THIRD_ID]);
  await expect
    .poll(() => readProbeState(page), { timeout: 20000 })
    .toMatchObject({
      activeDocumentId: DOC_ALPHA_THIRD_ID,
      currentPages: { [DOC_ALPHA_THIRD_ID]: 2 },
    });

  const originalThread = await readCanonicalThread(page, THREAD_ALPHA_SAVED_ID);
  await openProjectDocumentsView(page, "Alpha Persisted Project");

  const firstCard = projectDocumentCard(page, "Alpha First Paper");
  await firstCard.getByRole("button", { name: "Open" }).click();
  await expect(firstCard.getByRole("button", { name: "Active" })).toBeVisible({
    timeout: 15000,
  });
  const navigationPanel = page.locator("aside").first();
  await navigationPanel.getByLabel("Close Alpha Second Paper").click();
  await advanceActiveDocumentToPageTwo(page, DOC_ALPHA_FIRST_ID);
  await expectOpenDocumentSet(page, [DOC_ALPHA_FIRST_ID, DOC_ALPHA_THIRD_ID]);
  await expect
    .poll(() => readProbeState(page), { timeout: 20000 })
    .toMatchObject({
      projectId: PROJECT_ALPHA_ID,
      activeDocumentId: DOC_ALPHA_FIRST_ID,
      currentPages: {
        [DOC_ALPHA_FIRST_ID]: 2,
        [DOC_ALPHA_THIRD_ID]: 2,
      },
    });

  expect(await readCanonicalThread(page, THREAD_ALPHA_SAVED_ID)).toEqual(
    originalThread,
  );
  expect(log.startBodies).toEqual([]);

  const message = "Capture this reader state";
  const composer = page.getByPlaceholder("Ask about the open PDFs...");
  await composer.fill(message);
  await page.keyboard.press("Enter");

  await expect.poll(() => log.startBodies.length).toBe(1);
  const admittedWorkspace = log.startBodies[0]!.workspaceState!;
  expect([...admittedWorkspace.openDocumentIds].sort()).toEqual(
    [DOC_ALPHA_FIRST_ID, DOC_ALPHA_THIRD_ID].sort(),
  );
  expect(admittedWorkspace).toMatchObject({
    activeDocumentId: DOC_ALPHA_FIRST_ID,
    pageByDocumentId: {
      [DOC_ALPHA_FIRST_ID]: 2,
      [DOC_ALPHA_THIRD_ID]: 2,
    },
  });
  await expect
    .poll(
      async () =>
        (await readCanonicalThread(page, THREAD_ALPHA_SAVED_ID)).workspaceState,
      { timeout: 20000 },
    )
    .toEqual({ ...admittedWorkspace, schemaVersion: 1 });

  const workspaceBeforeRegeneration = (
    await readCanonicalThread(page, THREAD_ALPHA_SAVED_ID)
  ).workspaceState;
  const answer = page.getByText(`Persisted answer for ${message}`, {
    exact: true,
  });
  await expect(answer).toBeVisible({ timeout: 20000 });
  await answer.hover();
  await page.getByRole("button", { name: "Regenerate response" }).click();
  await expect.poll(() => log.regenerateBodies.length).toBe(1);
  expect(log.regenerateBodies[0]).not.toHaveProperty("workspaceState");
  expect(
    (await readCanonicalThread(page, THREAD_ALPHA_SAVED_ID)).workspaceState,
  ).toEqual(workspaceBeforeRegeneration);
  expect(log.unhandledRequests).toEqual([]);
});

test("rejected chat admission leaves selected-thread PDFs open without a workspace-removal toast", async ({
  page,
}) => {
  await setupWorkspacePersistenceMocks(page);
  await page.route(
    `${API_ORIGIN}/api/v1/chat/threads/*/stream`,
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
  await expectOpenDocumentSet(page, [DOC_ALPHA_SECOND_ID, DOC_ALPHA_THIRD_ID]);

  const composer = page.getByPlaceholder("Ask about the open PDFs...");
  await composer.fill("Reject this workspace command");
  await page.keyboard.press("Enter");
  await expect(composer).toHaveValue("");

  await expect
    .poll(() => readProbeState(page), { timeout: 20000 })
    .toMatchObject({
      projectId: PROJECT_ALPHA_ID,
      activeDocumentId: DOC_ALPHA_THIRD_ID,
      currentPages: { [DOC_ALPHA_THIRD_ID]: 2 },
    });
  await expect(
    page.getByText("Some PDFs were removed from this thread workspace."),
  ).toHaveCount(0);
});

test("new-chat viewer changes remain in the project reader session", async ({
  page,
}) => {
  const log = await setupWorkspacePersistenceMocks(page);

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
  expect(log.unhandledRequests).toEqual([]);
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

test("new-thread create and start use one captured reader snapshot", async ({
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
    id: expect.any(String),
    trigger: "submit-message",
    message: {
      id: expect.any(String),
      role: "user",
      parts: [{ type: "text", text: "Persist this workspace" }],
    },
  });
  expect(log.startBodies[0].workspaceState).toEqual(
    log.threadCreateBodies[0].body.workspaceState,
  );
  expect(log.unhandledRequests).toEqual([]);
});

test("forking an earlier assistant captures live reader state and resumes additively", async ({
  page,
}) => {
  const log = await setupWorkspacePersistenceMocks(page);
  let markForkStarted!: () => void;
  const forkStarted = new Promise<void>((resolve) => {
    markForkStarted = resolve;
  });
  let releaseForkResponse!: () => void;
  const forkResponseGate = new Promise<void>((resolve) => {
    releaseForkResponse = resolve;
  });
  await page.route(
    `${API_ORIGIN}/api/v1/chat/threads/${THREAD_ALPHA_SAVED_ID}/messages/${EARLY_ASSISTANT_MESSAGE_ID}/fork`,
    async (route) => {
      markForkStarted();
      await forkResponseGate;
      await route.fallback();
    },
  );

  try {
    await gotoAlphaProjectWithOpenDocuments(page, [DOC_ALPHA_FIRST_ID]);
    await selectThreadViaProject(
      page,
      "Alpha Persisted Project",
      "Saved Alpha Workspace",
    );
    await expectOpenDocumentSet(page, [
      DOC_ALPHA_FIRST_ID,
      DOC_ALPHA_SECOND_ID,
      DOC_ALPHA_THIRD_ID,
    ]);
    await expect
      .poll(() => readProbeState(page), { timeout: 20000 })
      .toMatchObject({
        activeDocumentId: DOC_ALPHA_THIRD_ID,
        currentPages: { [DOC_ALPHA_THIRD_ID]: 2 },
      });
    const sourceThreadBeforeFork = await readCanonicalThread(
      page,
      THREAD_ALPHA_SAVED_ID,
    );

    await openProjectDocumentsView(page, "Alpha Persisted Project");
    const navigationPanel = page.locator("aside").first();
    await navigationPanel.getByLabel("Close Alpha Second Paper").click();
    const firstCard = projectDocumentCard(page, "Alpha First Paper");
    await firstCard.getByRole("button", { name: "Activate" }).click();
    await expect(firstCard.getByRole("button", { name: "Active" })).toBeVisible(
      { timeout: 15000 },
    );
    await advanceActiveDocumentToPageTwo(page, DOC_ALPHA_FIRST_ID);
    await expectOpenDocumentSet(page, [DOC_ALPHA_FIRST_ID, DOC_ALPHA_THIRD_ID]);

    const earlierAnswer = page.getByText(EARLY_ASSISTANT_MESSAGE, {
      exact: true,
    });
    await expect(earlierAnswer).toBeVisible({ timeout: 15000 });
    const earlierAssistantRow = earlierAnswer.locator(
      "xpath=ancestor::div[contains(concat(' ', normalize-space(@class), ' '), ' group ')][1]",
    );
    await earlierAssistantRow.hover();
    await earlierAssistantRow
      .getByRole("button", { name: "Fork conversation" })
      .click();
    await forkStarted;

    const secondCard = projectDocumentCard(page, "Alpha Second Paper");
    await secondCard.getByRole("button", { name: "Open" }).click();
    await expect(
      secondCard.getByRole("button", { name: "Active" }),
    ).toBeVisible({ timeout: 15000 });
    releaseForkResponse();

    await expect(page).toHaveURL(
      new RegExp(`threadId=${THREAD_ALPHA_FORK_ID}`),
      { timeout: 20000 },
    );
    await expectOpenDocumentSet(page, [
      DOC_ALPHA_FIRST_ID,
      DOC_ALPHA_SECOND_ID,
      DOC_ALPHA_THIRD_ID,
    ]);
    await expect
      .poll(() => readProbeState(page), { timeout: 20000 })
      .toMatchObject({
        projectId: PROJECT_ALPHA_ID,
        activeDocumentId: DOC_ALPHA_FIRST_ID,
        currentPages: {
          [DOC_ALPHA_FIRST_ID]: 2,
          [DOC_ALPHA_THIRD_ID]: 2,
        },
      });

    expect(log.forkBodies).toHaveLength(1);
    expect(log.forkBodies[0]).toMatchObject({
      assistantMessageId: EARLY_ASSISTANT_MESSAGE_ID,
      forkedThreadId: THREAD_ALPHA_FORK_ID,
      sourceThreadId: THREAD_ALPHA_SAVED_ID,
      body: {
        workspaceState: {
          activeDocumentId: DOC_ALPHA_FIRST_ID,
          pageByDocumentId: {
            [DOC_ALPHA_FIRST_ID]: 2,
            [DOC_ALPHA_THIRD_ID]: 2,
          },
        },
      },
    });
    expect(
      [...log.forkBodies[0].body.workspaceState.openDocumentIds].sort(),
    ).toEqual([DOC_ALPHA_FIRST_ID, DOC_ALPHA_THIRD_ID].sort());

    expect(await readCanonicalThread(page, THREAD_ALPHA_SAVED_ID)).toEqual(
      sourceThreadBeforeFork,
    );
    const forkedThread = await readCanonicalThread(page, THREAD_ALPHA_FORK_ID);
    expect(forkedThread.workspaceState).toEqual({
      ...log.forkBodies[0].body.workspaceState,
      schemaVersion: 1,
    });
    const forkedMessages = await readCanonicalThreadMessages(
      page,
      THREAD_ALPHA_FORK_ID,
    );
    expect(
      forkedMessages.map(({ content, role }) => ({ content, role })),
    ).toEqual([
      { content: EARLY_HUMAN_MESSAGE, role: "human" },
      { content: EARLY_ASSISTANT_MESSAGE, role: "ai" },
    ]);
    expect(
      forkedMessages.every((message) => message.metadata_json === null),
    ).toBe(true);
    expect(forkedMessages.map((message) => message.content)).not.toContain(
      LATE_HUMAN_MESSAGE,
    );
    expect(forkedMessages.map((message) => message.content)).not.toContain(
      LATE_ASSISTANT_MESSAGE,
    );
    expect(log.unhandledRequests).toEqual([]);
  } finally {
    releaseForkResponse();
  }
});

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
    await thirdCard.getByRole("button", { name: "Open" }).click();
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
    // Allow the released obsolete promise to publish if its scope fence is
    // broken; final assertions remain exclusively on the public probe.
    await page.waitForTimeout(300);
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

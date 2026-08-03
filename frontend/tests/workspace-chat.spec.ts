import { expect, test } from "./fixtures/test";

import {
  API_ORIGIN,
  corsHeaders,
  errorResponse,
  installIdleChatObservationMock,
} from "./fixtures/api-core";
import { expectProjectDocumentActive } from "./fixtures/project-document-navigation";

import {
  EARLY_ASSISTANT_MESSAGE,
  EARLY_ASSISTANT_MESSAGE_ID,
  EARLY_HUMAN_MESSAGE,
  LATE_ASSISTANT_MESSAGE,
  LATE_HUMAN_MESSAGE,
  readCanonicalThread,
  readCanonicalThreadMessages,
  selectThreadViaProject,
  THREAD_ALPHA_FORK_ID,
  THREAD_ALPHA_SAVED_ID,
} from "./fixtures/workspace-persistence/chat";
import {
  expectRestoredProjectAWorkspace,
  readProbeState,
  reportDocumentPage,
} from "./fixtures/workspace-persistence/pdf-workspace";
import { readWorkspaceState } from "./fixtures/workspace-persistence/persistence";
import {
  DOC_ALPHA_FIRST_ID,
  DOC_ALPHA_SECOND_ID,
  DOC_ALPHA_THIRD_ID,
  openProjectDocumentsView,
  openSelectedProjectDetail,
  PROJECT_ALPHA_ID,
  setupWorkspacePersistenceMocks,
} from "./fixtures/workspace-persistence/projects-documents";
import {
  advanceActiveDocumentToPageTwo,
  expectOpenDocumentSet,
  gotoAlphaProjectWithOpenDocuments,
  projectDocumentCard,
  projectRoute,
} from "./workspace-workflows-test-support";

test("new chat waits for reader readiness without clearing the draft", async ({
  page,
}) => {
  await installIdleChatObservationMock(page);
  const log = await setupWorkspacePersistenceMocks(page);
  let releaseDocuments!: () => void;
  const documentsGate = new Promise<void>((resolve) => {
    releaseDocuments = resolve;
  });
  await page.route(
    `${API_ORIGIN}/api/v1/projects/${PROJECT_ALPHA_ID}/documents`,
    async (route) => {
      await documentsGate;
      await route.fallback();
    },
    { times: 1 },
  );

  await page.goto(`/?projectId=${PROJECT_ALPHA_ID}`);
  const composer = page.getByPlaceholder("Ask about the open PDFs...");
  const message = "Wait for the exact reader workspace";
  await composer.fill(message);

  await expect(page.getByText("Preparing reader...")).toBeVisible();
  await expect(page.getByRole("button", { name: "Send" })).toBeDisabled();
  await composer.press("Enter");
  await expect(composer).toHaveValue(`\n${message}`);
  expect(log.threadCreateBodies).toEqual([]);
  expect(log.startBodies).toEqual([]);

  releaseDocuments();
  await expect(page.getByText("Preparing reader...")).toHaveCount(0, {
    timeout: 20000,
  });
  await expect(page.getByRole("button", { name: "Send" })).toBeEnabled();
  await page.getByRole("button", { name: "Send" }).click();

  await expect.poll(() => log.threadCreateBodies.length).toBe(1);
  await expect.poll(() => log.startBodies.length).toBe(1);
  expect(log.threadCreateBodies[0]?.body.workspaceState).toEqual(
    log.startBodies[0]?.workspaceState,
  );
  expect(log.unhandledRequests).toEqual([]);
});

test.describe("reader hydration timeout recovery", () => {
  test.use({
    expectedBrowserErrors: {
      entries: ["Failed to hydrate PDF workspace"],
    },
  });

  test("preserves the draft and enables Send after Retry without a reload", async ({
    page,
  }) => {
    await installIdleChatObservationMock(page);
    const log = await setupWorkspacePersistenceMocks(page);
    let releaseTimedOutRequest!: () => void;
    const timedOutRequest = new Promise<void>((resolve) => {
      releaseTimedOutRequest = resolve;
    });
    await page.route(
      `${API_ORIGIN}/api/v1/documents/${DOC_ALPHA_FIRST_ID}/pdf`,
      async (route) => {
        await timedOutRequest;
        try {
          await route.fallback();
        } catch {
          // The client deadline intentionally aborted this obsolete request.
        }
      },
      { times: 1 },
    );

    await page.goto(
      `${projectRoute(PROJECT_ALPHA_ID, [DOC_ALPHA_FIRST_ID])}&pdfHydrationTimeoutMs=2000`,
    );
    const composer = page.getByPlaceholder("Ask about the open PDFs...");
    const message = "Retry this exact reader workspace";
    await composer.fill(message);

    const alert = page.getByRole("alert", {
      name: "Failed to load PDF workspace",
    });
    await expect(alert).toBeVisible({ timeout: 10000 });
    await expect(composer).toHaveValue(message);
    await expect(page.getByRole("button", { name: "Send" })).toBeDisabled();

    releaseTimedOutRequest();
    await page.getByRole("button", { name: "Retry" }).click();
    await expect(alert).toHaveCount(0, { timeout: 20000 });
    await expect(page.getByRole("button", { name: "Send" })).toBeEnabled({
      timeout: 20000,
    });
    await expect(composer).toHaveValue(message);

    await page.getByRole("button", { name: "Send" }).click();
    await expect.poll(() => log.threadCreateBodies.length).toBe(1);
    await expect.poll(() => log.startBodies.length).toBe(1);
    expect(log.threadCreateBodies[0]?.body.workspaceState).toEqual(
      log.startBodies[0]?.workspaceState,
    );
    expect(log.unhandledRequests).toEqual([]);
  });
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
  await firstCard
    .getByRole("button", {
      exact: true,
      name: "Open Alpha First Paper",
    })
    .click();
  await expectProjectDocumentActive(
    page,
    DOC_ALPHA_FIRST_ID,
    "Alpha First Paper",
  );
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

test.describe("rejected chat admission", () => {
  test.use({
    expectedBrowserErrors: {
      entries: [
        "Failed to load resource: the server responded with a status of 422",
      ],
    },
  });

  test("leaves selected-thread PDFs open without a workspace-removal toast", async ({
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
    await expectOpenDocumentSet(page, [
      DOC_ALPHA_SECOND_ID,
      DOC_ALPHA_THIRD_ID,
    ]);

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
  await secondCard
    .getByRole("button", {
      exact: true,
      name: "Open Alpha Second Paper",
    })
    .click();
  await expectProjectDocumentActive(
    page,
    DOC_ALPHA_SECOND_ID,
    "Alpha Second Paper",
  );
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
    await firstCard
      .getByRole("button", {
        exact: true,
        name: "Activate Alpha First Paper",
      })
      .click();
    await expectProjectDocumentActive(
      page,
      DOC_ALPHA_FIRST_ID,
      "Alpha First Paper",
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
    await secondCard
      .getByRole("button", {
        exact: true,
        name: "Open Alpha Second Paper",
      })
      .click();
    await expectProjectDocumentActive(
      page,
      DOC_ALPHA_SECOND_ID,
      "Alpha Second Paper",
    );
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

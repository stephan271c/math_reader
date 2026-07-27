import { expect, test, type Page } from "@playwright/test";

import {
  clickEmbedPdfShadowButton,
  installClipboardProbe,
  seedExtractionSettings,
} from "./fixtures/browser-support";
import {
  DOC_INDEXED_ID,
  PROJECT_ALPHA_ID,
  PROJECT_BETA_ID,
  samplePdfBase64,
  setupSidebarWorkflowMocks,
  THREAD_FIRST_ID,
} from "./fixtures/sidebar-workflow";

async function expectRightPanelIsChat(page: Page) {
  const chatPanel = page.locator("aside").last();
  await expect(chatPanel.getByText("Research Chat")).toBeVisible();
  await expect(
    chatPanel.getByPlaceholder("Ask about the open PDFs..."),
  ).toBeVisible();
}

async function effectiveOpacity(locator: ReturnType<Page["locator"]>) {
  return locator.evaluate((element) => {
    let opacity = 1;
    let current: Element | null = element;
    while (current) {
      opacity *= Number.parseFloat(getComputedStyle(current).opacity || "1");
      current = current.parentElement;
    }
    return opacity;
  });
}

test("sidebar composition workflows use the mocked backend correctly", async ({
  page,
}) => {
  const log = await setupSidebarWorkflowMocks(page);
  await seedExtractionSettings(page);

  await page.goto("/");

  await expect(page.getByRole("heading", { name: "Projects" })).toBeVisible();
  await page
    .getByRole("button", { name: "Alpha Project", exact: true })
    .click();
  await expect(page.getByText("First thread")).toBeVisible();

  await page.getByText("First thread").click();
  await expect(page).toHaveURL(new RegExp(`threadId=${THREAD_FIRST_ID}`));
  await expect(page.getByText("What does Lemma 1 say?")).toBeVisible();

  await page
    .getByRole("button", { name: "Delete thread First thread" })
    .click();
  await expect(page.getByRole("dialog")).toContainText(
    "This will permanently delete “First thread” and its messages.",
  );
  await page.getByRole("button", { name: "Delete" }).click();
  await expect(
    page.getByRole("button", { name: "Delete thread First thread" }),
  ).toBeHidden();
  await expect(page.getByRole("dialog")).toBeHidden();
  await expect(page).not.toHaveURL(new RegExp(`threadId=${THREAD_FIRST_ID}`));

  await page.getByRole("button", { name: "Documents" }).click();
  await expect(page.getByText("Indexed Paper", { exact: true })).toBeVisible();

  await page.getByLabel("Back to projects").click();
  await page.getByRole("button", { name: "New project" }).click();
  await page.getByPlaceholder("Project name").fill("Created Project");
  await page.getByRole("button", { name: "Create project" }).click();
  await expect(
    page.getByRole("button", { name: "Created Project", exact: true }),
  ).toBeVisible();

  await page
    .getByRole("button", { name: "Created Project", exact: true })
    .hover();
  await page.getByLabel("New thread in Created Project").click();
  await page.getByRole("button", { name: "Documents" }).click();
  await expect(
    page.getByText("No documents are linked to this project yet."),
  ).toBeVisible();

  const navigationPanel = page.locator("aside").first();
  const fileChooserPromise = page.waitForEvent("filechooser");
  await navigationPanel.getByRole("button", { name: "Upload PDF" }).click();
  const fileChooser = await fileChooserPromise;
  await fileChooser.setFiles({
    buffer: Buffer.from(samplePdfBase64, "base64"),
    mimeType: "application/pdf",
    name: "local-upload.pdf",
  });
  await expect.poll(() => log.uploadedFiles).toEqual(["local-upload.pdf"]);
  await expect(
    navigationPanel.getByText("local-upload.pdf", { exact: true }).first(),
  ).toBeVisible();
});

test("arXiv import uses the dedicated JSON flow and persisted document cache", async ({
  page,
}) => {
  const log = await setupSidebarWorkflowMocks(page);
  await seedExtractionSettings(page);
  await page.goto("/");

  const alphaProject = page.getByRole("button", {
    exact: true,
    name: "Alpha Project",
  });
  await alphaProject.hover();
  await page.getByLabel("New thread in Alpha Project").click();
  await page.getByRole("button", { name: "Documents" }).click();

  await page.getByRole("button", { name: "Add from arXiv" }).click();
  const input = page.getByLabel("arXiv ID or URL");
  await expect(input).toBeFocused();
  await input.fill("https://arxiv.org/pdf/2012.40013");
  await page.getByRole("button", { name: "Import paper" }).click();

  await expect(
    page.getByText("Imported arXiv Paper", { exact: true }),
  ).toBeVisible();
  await expect.poll(() => log.importedArxivDocuments).toHaveLength(1);
  expect(log.importedArxivDocuments[0]).toMatchObject({
    body: { arxiv_reference: "https://arxiv.org/pdf/2012.40013" },
    contentType: "application/json",
    projectId: PROJECT_ALPHA_ID,
  });
});

test("project folders expand, paginate, collapse, and reveal row actions on hover or focus", async ({
  page,
}) => {
  const log = await setupSidebarWorkflowMocks(page);
  await page.setViewportSize({ width: 1280, height: 760 });

  await page.goto("/");

  const alphaProject = page.getByRole("button", {
    exact: true,
    name: "Alpha Project",
  });
  const newThreadButton = page.getByLabel("New thread in Alpha Project");
  const projectActionsButton = page.getByLabel(
    "Project actions for Alpha Project",
  );

  await expect(page.getByRole("heading", { name: "Projects" })).toBeVisible();
  await expect(alphaProject).toHaveAttribute("aria-expanded", "false");
  await expect(newThreadButton).toBeEnabled();
  await expect(projectActionsButton).toBeEnabled();
  await page.mouse.move(1240, 720);
  await expect.poll(() => effectiveOpacity(newThreadButton)).toBeLessThan(0.05);
  await expect
    .poll(() => effectiveOpacity(projectActionsButton))
    .toBeLessThan(0.05);
  await expect(page.getByText("First thread")).toBeHidden();

  await alphaProject.hover();
  await expect
    .poll(() => effectiveOpacity(newThreadButton))
    .toBeGreaterThan(0.9);
  await expect
    .poll(() => effectiveOpacity(projectActionsButton))
    .toBeGreaterThan(0.9);

  await page.mouse.move(1240, 720);
  await alphaProject.focus();
  await expect
    .poll(() => effectiveOpacity(newThreadButton))
    .toBeGreaterThan(0.9);
  await page.keyboard.press("Tab");
  await expect(newThreadButton).toBeFocused();
  await page.keyboard.press("Tab");
  await expect(projectActionsButton).toBeFocused();

  await projectActionsButton.focus();
  await page.keyboard.press("ArrowDown");
  await expect(page.getByRole("menu")).toBeVisible();
  await expect(page.getByRole("menuitem", { name: "Rename" })).toBeVisible();
  await page.keyboard.press("Escape");
  await expect(page.getByRole("menu")).toBeHidden();

  await newThreadButton.focus();
  await expect(newThreadButton).toBeFocused();

  await alphaProject.click();
  await expect(alphaProject).toHaveAttribute("aria-expanded", "true");
  await expect(page.getByText("First thread")).toBeVisible();
  await expect(page.getByText("Second thread")).toBeVisible();
  await expect(page.getByText("Alpha extra thread 5")).toBeVisible();
  await expect(page.getByText("Alpha extra thread 6")).toBeHidden();
  await expect
    .poll(() =>
      log.threadListRequests.filter(
        (request) => request.projectId === PROJECT_ALPHA_ID,
      ),
    )
    .toContainEqual({ limit: 6, offset: 0, projectId: PROJECT_ALPHA_ID });

  await page.getByRole("button", { name: "Show more" }).click();
  await expect(page.getByText("Alpha extra thread 15")).toBeVisible();
  await expect(page.getByText("Alpha extra thread 16")).toBeHidden();
  await expect
    .poll(() =>
      log.threadListRequests.filter(
        (request) => request.projectId === PROJECT_ALPHA_ID,
      ),
    )
    .toContainEqual({ limit: 11, offset: 5, projectId: PROJECT_ALPHA_ID });

  await alphaProject.click();
  await expect(alphaProject).toHaveAttribute("aria-expanded", "false");
  await expect(page.getByText("First thread")).toBeHidden();
});

test("selected project history loads fifty rows and appends ten on scroll", async ({
  page,
}) => {
  const log = await setupSidebarWorkflowMocks(page);
  await page.setViewportSize({ width: 1280, height: 760 });

  await page.goto("/");

  const alphaProject = page.getByRole("button", {
    exact: true,
    name: "Alpha Project",
  });
  await expect(page.getByRole("heading", { name: "Projects" })).toBeVisible();
  await alphaProject.hover();
  await page.getByLabel("New thread in Alpha Project").click();

  await expect(
    page.getByRole("heading", { name: "Alpha Project" }),
  ).toBeVisible();
  await expect(page.getByText("Alpha extra thread 50")).toBeVisible();
  await expect(page.getByText("Alpha extra thread 51")).toBeHidden();
  await expect
    .poll(() =>
      log.threadListRequests.filter(
        (request) => request.projectId === PROJECT_ALPHA_ID,
      ),
    )
    .toContainEqual({ limit: 51, offset: 0, projectId: PROJECT_ALPHA_ID });

  const historyScroller = page.getByTestId("selected-project-thread-history");
  await historyScroller.evaluate((element) => {
    element.scrollTop = element.scrollHeight;
  });

  await expect(page.getByText("Alpha extra thread 60")).toBeVisible();
  await expect(page.getByText("Alpha extra thread 61")).toBeHidden();
  await expect
    .poll(() =>
      log.threadListRequests.filter(
        (request) => request.projectId === PROJECT_ALPHA_ID,
      ),
    )
    .toContainEqual({ limit: 11, offset: 50, projectId: PROJECT_ALPHA_ID });
});

test("selected project detail keeps the right panel as chat across navigation actions", async ({
  page,
}) => {
  await setupSidebarWorkflowMocks(page);

  await page.goto("/");
  await expectRightPanelIsChat(page);

  await page
    .getByRole("button", { name: "Alpha Project", exact: true })
    .click();
  await expectRightPanelIsChat(page);

  await page
    .getByRole("button", { name: "Alpha Project", exact: true })
    .hover();
  const newThreadInAlpha = page.getByLabel("New thread in Alpha Project");
  await expect(newThreadInAlpha).toBeEnabled();
  await newThreadInAlpha.click();
  await expect(
    page.getByRole("heading", { name: "Alpha Project" }),
  ).toBeVisible();
  await expect(page.getByRole("button", { name: "Chats" })).toHaveAttribute(
    "aria-pressed",
    "false",
  );
  await expect(page.getByText("First thread")).toBeVisible();
  await expectRightPanelIsChat(page);

  await page.getByRole("button", { name: "Documents" }).click();
  await expect(page.getByRole("button", { name: "Documents" })).toHaveAttribute(
    "aria-pressed",
    "true",
  );
  await expect(page.getByRole("button", { name: "Upload PDF" })).toBeVisible();
  await expect(page.getByText("Indexed Paper", { exact: true })).toBeVisible();
  await expectRightPanelIsChat(page);

  await page.getByLabel("Back to projects").click();
  await expect(page.getByRole("heading", { name: "Projects" })).toBeVisible();
  await page
    .getByRole("button", { name: "Alpha Project", exact: true })
    .click();
  await page.getByText("First thread").click();
  await expect(page).toHaveURL(new RegExp(`threadId=${THREAD_FIRST_ID}`));
  await expect(
    page.getByRole("heading", { name: "Alpha Project" }),
  ).toBeVisible();
  await expect(page.getByRole("button", { name: "Chats" })).toHaveAttribute(
    "aria-pressed",
    "true",
  );
  await expect(
    page.getByRole("button", { name: /^First thread/ }),
  ).toHaveAttribute("aria-current", "page");
  await expectRightPanelIsChat(page);

  await page.getByRole("button", { name: "Documents" }).click();
  await expect(page.getByRole("button", { name: "Documents" })).toHaveAttribute(
    "aria-pressed",
    "true",
  );
  await expectRightPanelIsChat(page);
});

test("project row actions rename and delete inactive projects without changing the active route", async ({
  page,
}) => {
  await setupSidebarWorkflowMocks(page);

  await page.goto(
    `/?projectId=${PROJECT_ALPHA_ID}&threadId=${THREAD_FIRST_ID}`,
  );
  await expect(page.getByRole("heading", { name: "Projects" })).toBeVisible();

  await page.getByLabel("Project actions for Beta Project").click();
  await page.getByRole("menuitem", { name: "Rename" }).click();
  const renameInput = page.getByLabel("Rename project Beta Project");
  await renameInput.fill("Beta Project Renamed");
  await renameInput.press("Enter");

  await expect(
    page.getByRole("button", { name: "Beta Project Renamed", exact: true }),
  ).toBeVisible();
  await expect(page).toHaveURL(new RegExp(`projectId=${PROJECT_ALPHA_ID}`));
  await expect(page).toHaveURL(new RegExp(`threadId=${THREAD_FIRST_ID}`));

  await page.getByLabel("Project actions for Beta Project Renamed").click();
  await page.getByRole("menuitem", { name: "Delete" }).click();
  await expect(
    page.getByRole("dialog", { name: "Delete project?" }),
  ).toBeVisible();
  await page.getByRole("button", { name: "Delete" }).click();

  await expect(
    page.getByRole("button", { name: "Beta Project Renamed", exact: true }),
  ).toBeHidden();
  await expect(page).toHaveURL(new RegExp(`projectId=${PROJECT_ALPHA_ID}`));
  await expect(page).toHaveURL(new RegExp(`threadId=${THREAD_FIRST_ID}`));
});

test("project row actions delete the active project and fall back to the remaining project", async ({
  page,
}) => {
  await setupSidebarWorkflowMocks(page);

  await page.goto(
    `/?projectId=${PROJECT_ALPHA_ID}&threadId=${THREAD_FIRST_ID}&documentIds=${DOC_INDEXED_ID}`,
  );
  await expect(page.getByRole("heading", { name: "Projects" })).toBeVisible();

  await page.getByLabel("Project actions for Alpha Project").click();
  await page.getByRole("menuitem", { name: "Delete" }).click();
  await expect(
    page.getByRole("dialog", { name: "Delete project?" }),
  ).toBeVisible();
  await page.getByRole("button", { name: "Delete" }).click();

  await expect(
    page.getByRole("button", { name: "Alpha Project", exact: true }),
  ).toBeHidden();
  await expect(
    page.getByRole("button", { name: "Beta Project", exact: true }),
  ).toBeVisible();
  await expect(page).toHaveURL(new RegExp(`projectId=${PROJECT_BETA_ID}`));
  await expect(page).not.toHaveURL(/threadId=/);
  await expect(page).not.toHaveURL(/documentIds=/);
});

test("selected project detail keeps chat active when project plus starts a new thread", async ({
  page,
}) => {
  const log = await setupSidebarWorkflowMocks(page);

  await page.goto("/");

  await expect(page.getByRole("heading", { name: "Projects" })).toBeVisible();
  await page.getByRole("button", { name: "Beta Project", exact: true }).hover();
  await page.getByLabel("New thread in Beta Project").click();
  await expect(
    page.getByRole("heading", { name: "Beta Project" }),
  ).toBeVisible();
  await expect(page.getByRole("button", { name: "Chats" })).toHaveAttribute(
    "aria-pressed",
    "false",
  );
  await expect(
    page.getByRole("heading", { name: "Open a paper to start reading" }),
  ).toBeVisible();
  const viewerLayer = page.getByTestId("pdf-viewer-interaction-layer");
  await expect(viewerLayer).toHaveAttribute("inert", "");
  await expect(viewerLayer).toHaveAttribute("aria-hidden", "true");
  await expect(viewerLayer).toHaveCSS("opacity", "0");
  await expect(page.getByTestId("embedpdf-viewer-host")).toHaveCount(0);

  await page
    .getByPlaceholder("Ask about the open PDFs...")
    .fill("Beta detail question");
  await page.keyboard.press("Enter");

  await expect.poll(() => log.threadCreateBodies.length).toBe(1);
  const createdThreadId = log.threadCreateBodies[0].threadId;
  await expect(page).toHaveURL(new RegExp(`threadId=${createdThreadId}`));
  const chatPanel = page.locator("aside").last();
  await expect(
    chatPanel.getByText("Beta detail question", { exact: true }),
  ).toBeVisible();
  await expect(
    page.getByText("Streamed answer for Beta detail question"),
  ).toBeVisible();

  const navigationPanel = page.locator("aside").first();
  await expect(
    navigationPanel.getByRole("button", {
      name: "Delete thread Beta detail question",
    }),
  ).toBeVisible();
  expect(log.threadCreateBodies[0]).toMatchObject({
    projectId: PROJECT_BETA_ID,
    threadId: expect.any(String),
    body: {
      title: "Beta detail question",
    },
  });
  await expect.poll(() => log.startBodies.length).toBe(1);
  expect(log.startBodies[0]).toMatchObject({
    id: createdThreadId,
    trigger: "submit-message",
    message: {
      id: expect.any(String),
      role: "user",
      parts: [{ type: "text", text: "Beta detail question" }],
    },
  });
});

test("chat composition workflows preserve commands, edit, regeneration, toggles, and citation clicks", async ({
  page,
}) => {
  let releaseSlowResponse!: () => void;
  const slowResponseGate = new Promise<void>((resolve) => {
    releaseSlowResponse = resolve;
  });
  const log = await setupSidebarWorkflowMocks(page, {
    includeThreadRead: true,
    delayedSubmit: { text: "Slow question", until: slowResponseGate },
  });

  await page.goto(
    `/?projectId=${PROJECT_ALPHA_ID}&threadId=${THREAD_FIRST_ID}`,
  );

  await expect(page.getByText("What does Lemma 1 say?")).toBeVisible();
  await expect(page.getByText("Existing answer cites")).toBeVisible();

  await page.getByLabel("Hide Steps").click();
  await expect(page).toHaveURL(/hideToolCalls=true/);
  await page.getByLabel("Show Reasoning").click();
  await expect(page).toHaveURL(/showReasoning=true/);

  await page
    .getByRole("button", { name: "Alpha Project", exact: true })
    .click();
  await page.getByText("First thread").click();
  await page.getByRole("button", { name: "Documents" }).click();
  const openSelectionDocumentCard = page
    .getByText("Indexed Paper", { exact: true })
    .locator("xpath=ancestor::div[contains(@class, 'rounded-2xl')][1]");
  await openSelectionDocumentCard.getByRole("button", { name: "Open" }).click();
  await expect(
    openSelectionDocumentCard.getByRole("button", { name: "Active" }),
  ).toBeVisible({ timeout: 15000 });

  const statementCitationButton = page
    .getByRole("button", { name: "Indexed Paper: Lemma 1" })
    .last();
  await statementCitationButton.click();
  await expect(statementCitationButton).toHaveClass(/bg-amber-500/);
  await page.waitForFunction(
    (documentId) =>
      window.__mathReaderLastHighlight?.documentId === documentId &&
      window.__mathReaderLastHighlight.refCount > 0,
    DOC_INDEXED_ID,
  );

  await page.getByText("What does Lemma 1 say?").hover();
  await page.getByRole("button", { name: "Edit" }).click();
  const unchangedEditForm = page
    .getByRole("button", { name: "Submit edit" })
    .locator("xpath=ancestor::form");
  await unchangedEditForm.getByRole("button", { name: "Submit edit" }).click();
  await expect(unchangedEditForm).toHaveCount(0);
  expect(log.editBodies).toHaveLength(0);

  await page.getByText("What does Lemma 1 say?").hover();
  await page.getByRole("button", { name: "Edit" }).click();
  const editForm = page
    .getByRole("button", { name: "Submit edit" })
    .locator("xpath=ancestor::form");
  await editForm.getByRole("textbox").fill("Edited browser question");
  await page.getByRole("button", { name: "Submit edit" }).click();
  await expect(page.getByText("Edited browser question")).toBeVisible();
  await expect.poll(() => log.editBodies.length).toBe(1);
  expect(log.editBodies[0]).not.toHaveProperty("selections");

  await page.getByText("Edited answer").hover();
  await page.getByRole("button", { name: "Regenerate response" }).click();
  await expect(page.getByText("Regenerated answer")).toBeVisible();
  await expect.poll(() => log.regenerateBodies.length).toBe(1);
  expect(log.regenerateBodies[0]).toMatchObject({
    messageId: expect.any(String),
  });

  await page
    .getByPlaceholder("Ask about the open PDFs...")
    .fill("Browser question");
  await page.keyboard.press("Enter");
  await expect(
    page.getByText("Browser question", { exact: true }),
  ).toBeVisible();
  await expect(
    page.getByText("Streamed answer for Browser question"),
  ).toBeVisible();
  await expect.poll(() => log.startBodies.length).toBe(1);

  await page
    .getByPlaceholder("Ask about the open PDFs...")
    .fill("Slow question");
  await page.keyboard.press("Enter");
  try {
    await expect(page.getByRole("button", { name: "Stop" })).toBeVisible();
    await page.getByText("Browser question", { exact: true }).hover();
    for (const edit of await page.getByRole("button", { name: "Edit" }).all()) {
      await expect(edit).toBeDisabled();
    }
    await expect(
      page.getByRole("button", { name: "Regenerate response" }),
    ).toHaveCount(0);
    await expect(
      page.getByRole("button", { name: "Retry response" }),
    ).toHaveCount(0);
    await page.getByRole("button", { name: "Stop" }).click();
  } finally {
    releaseSlowResponse();
  }
  await expect(page.getByRole("button", { name: "Send" })).toBeVisible();
});

test("a failed first response hydrates its canonical human tail and Retry regenerates it", async ({
  page,
}) => {
  const failedQuestion = "Retry this unanswered question";
  const log = await setupSidebarWorkflowMocks(page, {
    failFirstSubmitText: failedQuestion,
  });

  await page.goto(`/?projectId=${PROJECT_ALPHA_ID}`);
  const composer = page.getByPlaceholder("Ask about the open PDFs...");
  await composer.fill(failedQuestion);
  await page.getByRole("button", { name: "Send" }).click();

  await expect.poll(() => log.startBodies.length).toBe(1);
  const createdThreadId = log.threadCreateBodies[0]!.threadId;
  await expect(page).toHaveURL(new RegExp(`threadId=${createdThreadId}`));
  const humanTail = page
    .locator("aside")
    .last()
    .getByText(failedQuestion, { exact: true });
  await expect(humanTail).toBeVisible();
  await expect(
    page.getByText(`Streamed answer for ${failedQuestion}`),
  ).toHaveCount(0);

  await expect(
    page.getByText("Generation failed.", { exact: true }),
  ).toBeVisible();
  await page.getByLabel("Back to projects").click();
  await page.getByTitle("Settings").click();
  await page.locator("#agentModel").fill("model-selected-before-retry");
  await page.keyboard.press("Escape");
  await page
    .getByRole("button", { name: "Alpha Project", exact: true })
    .click();
  await page
    .locator("aside")
    .first()
    .getByText(failedQuestion, { exact: true })
    .click();
  await expect(page).toHaveURL(new RegExp(`threadId=${createdThreadId}`));
  await page.getByRole("button", { name: /^Retry(?: response)?$/ }).click();

  await expect.poll(() => log.regenerateBodies.length).toBe(1);
  const failedMessageId = (log.startBodies[0] as { message: { id: string } })
    .message.id;
  expect(log.regenerateBodies[0]).toMatchObject({
    agentModel: "model-selected-before-retry",
    id: createdThreadId,
    trigger: "regenerate-message",
    messageId: failedMessageId,
  });
  await expect(
    page.getByText("Regenerated answer", { exact: true }),
  ).toBeVisible();
});

test("only the canonical latest assistant exposes Reload in a multi-turn transcript", async ({
  page,
}) => {
  const log = await setupSidebarWorkflowMocks(page);
  await page.goto(
    `/?projectId=${PROJECT_ALPHA_ID}&threadId=${THREAD_FIRST_ID}`,
  );
  const composer = page.getByPlaceholder("Ask about the open PDFs...");
  await expect(page.getByText("What does Lemma 1 say?")).toBeVisible();

  await composer.fill("First later turn");
  await composer.press("Enter");
  await expect(
    page.getByText("Streamed answer for First later turn"),
  ).toBeVisible();
  await composer.fill("Second later turn");
  await composer.press("Enter");
  const latestAnswer = page.getByText("Streamed answer for Second later turn");
  await expect(latestAnswer).toBeVisible();

  await expect(
    page.getByRole("button", { name: "Regenerate response" }),
  ).toHaveCount(1);
  await latestAnswer.hover();
  await page.getByRole("button", { name: "Regenerate response" }).click();

  await expect.poll(() => log.regenerateBodies.length).toBe(1);
  expect(log.regenerateBodies[0]).toMatchObject({
    id: THREAD_FIRST_ID,
    trigger: "regenerate-message",
    messageId: expect.any(String),
  });
  await expect(
    page.getByText("Regenerated answer", { exact: true }),
  ).toBeVisible();
});

test("a lost create response retries the same idempotency operation", async ({
  page,
}) => {
  const log = await setupSidebarWorkflowMocks(page, {
    loseFirstCreateResponse: true,
  });
  await page.goto(`/?projectId=${PROJECT_BETA_ID}`);
  const composer = page.getByPlaceholder("Ask about the open PDFs...");

  await composer.fill("Initialize once");
  await page.getByRole("button", { name: "Send" }).click();
  await expect.poll(() => log.threadCreateBodies.length).toBe(1);
  await expect(page.getByRole("button", { name: "Send" })).toBeVisible();

  await composer.fill("Retry initialization");
  await page.getByRole("button", { name: "Send" }).click();
  await expect.poll(() => log.threadCreateBodies.length).toBe(2);

  const createdIds = log.threadCreateBodies.map(({ threadId }) => threadId);
  const creationKeys = log.threadCreateBodies.map(
    ({ idempotencyKey }) => idempotencyKey,
  );
  expect(new Set(createdIds).size).toBe(1);
  expect(createdIds[1]).toBe(createdIds[0]);
  expect(new Set(creationKeys).size).toBe(1);
  await expect(page).toHaveURL(new RegExp(`threadId=${createdIds[0]}`));
  await expect.poll(() => log.startBodies.length).toBe(1);
});

test("markdown rendering lazy-loads highlighted code while preserving math and copy actions", async ({
  page,
}) => {
  await installClipboardProbe(page);
  await setupSidebarWorkflowMocks(page, { includeThreadRead: true });

  await page.goto(
    `/?projectId=${PROJECT_ALPHA_ID}&threadId=${THREAD_FIRST_ID}`,
  );
  await expect(page.getByText("What does Lemma 1 say?")).toBeVisible();
  const composer = page.getByPlaceholder("Ask about the open PDFs...");
  await expect(composer).toBeVisible();
  await composer.fill("Markdown verification");
  await expect(composer).toHaveValue("Markdown verification");
  await page.getByRole("button", { name: "Send" }).click();

  await expect(page.getByText("Markdown browser verification")).toBeVisible();

  const inlineCode = page.locator("code").filter({ hasText: "inline_var" });
  await expect(inlineCode).toBeVisible();
  await expect
    .poll(() =>
      inlineCode.first().evaluate((element) => !!element.closest("pre")),
    )
    .toBe(false);

  await expect(page.locator(".katex").first()).toBeVisible();

  const tsCodeBlock = page.locator("pre.language-tsx").filter({
    hasText: "const value: number = 1;",
  });
  await expect(tsCodeBlock).toBeVisible();
  await expect(tsCodeBlock.locator("span").first()).toBeVisible({
    timeout: 15000,
  });

  const pythonCodeBlock = page.locator("pre.language-python").filter({
    hasText: 'print("ok")',
  });
  await expect(pythonCodeBlock).toBeVisible();
  await expect(pythonCodeBlock.locator("span").first()).toBeVisible({
    timeout: 15000,
  });

  const tsCodeHeader = page
    .getByText("tsx", { exact: true })
    .locator("xpath=ancestor::div[contains(@class, 'rounded-t-lg')][1]");
  await tsCodeHeader.getByRole("button", { name: "Copy" }).click();
  await expect
    .poll(() => page.evaluate(() => window.__mathReaderCopiedText))
    .toBe("const value: number = 1;");

  await page.getByText("Markdown browser verification").hover();
  await page.getByRole("button", { name: "Copy content" }).last().click();
  await expect
    .poll(() => page.evaluate(() => window.__mathReaderCopiedText ?? ""))
    .toContain("Markdown browser verification");
});

test("pdf chat anchors render, select their thread, and move with PDF zoom", async ({
  page,
}) => {
  await setupSidebarWorkflowMocks(page);

  await page.goto("/");
  await page
    .getByRole("button", { name: "Alpha Project", exact: true })
    .click();
  await page.getByText("First thread").click();
  await page.getByRole("button", { name: "Documents" }).click();

  const indexedCard = page
    .getByText("Indexed Paper", { exact: true })
    .locator("xpath=ancestor::div[contains(@class, 'rounded-2xl')][1]");
  await indexedCard.getByRole("button", { name: "Open" }).click();
  await expect(indexedCard.getByRole("button", { name: "Active" })).toBeVisible(
    {
      timeout: 15000,
    },
  );

  const anchor = page.getByRole("button", { name: "Anchor theorem text" });
  await expect(anchor).toBeVisible({ timeout: 20000 });
  const beforeZoom = await anchor.boundingBox();
  expect(beforeZoom).not.toBeNull();
  if (!beforeZoom) {
    throw new Error("Expected PDF chat anchor to have a bounding box.");
  }

  await anchor.click();
  await expect(page).toHaveURL(new RegExp(`threadId=${THREAD_FIRST_ID}`));

  await clickEmbedPdfShadowButton(page, "Zoom Menu");
  await clickEmbedPdfShadowButton(page, "Zoom In");
  await expect
    .poll(async () => {
      const box = await anchor.boundingBox();
      return box
        ? Math.abs(box.x - beforeZoom.x) + Math.abs(box.y - beforeZoom.y)
        : 0;
    })
    .toBeGreaterThan(8);
});

test("empty project switcher exits auto-create mode after creating the first project", async ({
  page,
}) => {
  await setupSidebarWorkflowMocks(page, { emptyProjects: true });
  await seedExtractionSettings(page);

  await page.goto("/");

  await expect(page.getByPlaceholder("Project name")).toBeVisible();

  await page.getByPlaceholder("Project name").fill("First Project");
  await page.getByRole("button", { name: "Create project" }).click();

  await expect(
    page.getByRole("button", { name: "First Project", exact: true }),
  ).toBeVisible();
  await expect(page.getByPlaceholder("Project name")).toBeHidden();
});

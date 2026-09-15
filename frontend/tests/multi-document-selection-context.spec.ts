import { expect, test, type Locator, type Page } from "./fixtures/test";

import type {
  ChatStreamSubmitRequest,
  ResolvedSelectionResponse,
  SelectionResolveRequest,
} from "../src/lib/api-client/types.gen";
import {
  selectionPdfBuffer,
  type SelectionPdfLine,
} from "./fixtures/api-factories";
import {
  API_ORIGIN,
  corsHeaders,
  errorResponse,
  fulfillJson,
} from "./fixtures/api-core";
import { apiRoutes, buildApiPath } from "./fixtures/api-routes";
import {
  dragPdfTextSelection,
  isPdfPageReady,
  readPdfSelectionProbe,
  readTransientHighlightCount,
  readTransientHighlightLocations,
} from "./fixtures/pdf-selection-interaction";
import { openOrActivateProjectDocument } from "./fixtures/project-document-navigation";
import {
  DOC_INDEXED_ID,
  DOC_SECOND_ID,
  PROJECT_ALPHA_ID,
  setupSidebarWorkflowMocks,
  THREAD_FIRST_ID,
  THREAD_SECOND_ID,
  type SidebarWorkflowRequestLog,
} from "./fixtures/sidebar-workflow";

const ALPHA_FIRST = "ALPHA FIRST CONTEXT PHRASE";
const ALPHA_SECOND = "ALPHA SECOND CONTEXT PHRASE";
const BETA = "BETA CONTEXT PHRASE";
const ALPHA_LINES = [
  { text: ALPHA_FIRST, x: 72, y: 640 },
  { text: ALPHA_SECOND, x: 72, y: 560 },
] satisfies readonly SelectionPdfLine[];
const BETA_LINES = [
  { text: BETA, x: 72, y: 640 },
] satisfies readonly SelectionPdfLine[];
const SECOND_THREAD_HIGHLIGHT = {
  page_index: 0,
  rect: { x0: 310, x1: 500, y0: 500, y1: 524 },
} as const;

type SelectionFixture = {
  log: SidebarWorkflowRequestLog;
  resolveBodies: Array<{
    body: SelectionResolveRequest;
    documentId: string;
  }>;
};

async function setupSelectionFixture(page: Page): Promise<SelectionFixture> {
  const log = await setupSidebarWorkflowMocks(page, {
    includeThreadRead: true,
    olderSecondThreadSelection: {
      documentId: DOC_INDEXED_ID,
      highlight: SECOND_THREAD_HIGHLIGHT,
      text: "Older second-thread selection",
    },
    withoutInitialAnchors: true,
  });
  const resolveBodies: SelectionFixture["resolveBodies"] = [];
  const pdfs = new Map([
    [DOC_INDEXED_ID, selectionPdfBuffer(ALPHA_LINES)],
    [DOC_SECOND_ID, selectionPdfBuffer(BETA_LINES)],
  ]);

  for (const [documentId, pdf] of pdfs) {
    await page.route(
      `${API_ORIGIN}/api/v1/documents/${documentId}/pdf`,
      async (route) => {
        const method = route.request().method();
        if (method === "OPTIONS") {
          await route.fallback();
          return;
        }
        if (method !== "GET") {
          await fulfillJson(
            route,
            errorResponse(
              "method_not_allowed",
              `Expected GET for the PDF fixture, received ${method}.`,
            ),
            405,
          );
          return;
        }
        await route.fulfill({
          body: pdf,
          headers: { ...corsHeaders, "content-type": "application/pdf" },
          status: 200,
        });
      },
    );
    await page.route(
      `${API_ORIGIN}/api/v1/documents/${documentId}/selection/resolve`,
      async (route) => {
        const method = route.request().method();
        if (method === "OPTIONS") {
          await route.fallback();
          return;
        }
        if (method !== "POST") {
          await fulfillJson(
            route,
            errorResponse(
              "method_not_allowed",
              `Expected POST for the selection fixture, received ${method}.`,
            ),
            405,
          );
          return;
        }
        const body = route.request().postDataJSON() as SelectionResolveRequest;
        if (
          Object.keys(body).sort().join(",") !== "pages,text" ||
          !Array.isArray(body.pages) ||
          body.pages.length === 0 ||
          typeof body.text !== "string" ||
          body.text.length === 0
        ) {
          throw new Error(
            "Selection resolution must use the public request shape.",
          );
        }
        resolveBodies.push({ body, documentId });
        const response: ResolvedSelectionResponse = {
          document_id: documentId,
          pages: body.pages,
          text: body.text,
        };
        await fulfillJson(route, response);
      },
    );
  }

  return { log, resolveBodies };
}

async function showDocuments(page: Page): Promise<void> {
  await page.getByRole("button", { name: "Documents" }).click();
}

async function enterFirstThread(page: Page): Promise<void> {
  await page
    .getByRole("button", { exact: true, name: "Alpha Project" })
    .click();
  await page.getByText("First thread", { exact: true }).click();
  await expect(page).toHaveURL(new RegExp(`threadId=${THREAD_FIRST_ID}`));
}

async function openOrActivateDocument(
  page: Page,
  documentId: string,
  title: string,
): Promise<void> {
  await openOrActivateProjectDocument(page, documentId, title);
}

function selectionReview(page: Page): Locator {
  return page.getByRole("dialog", { name: /^\d+ selections? review$/ });
}

function selectionRow(page: Page, text: string): Locator {
  return selectionReview(page)
    .getByRole("listitem")
    .filter({
      has: page.getByText(text, { exact: true }),
    });
}

async function showSelectionReview(page: Page): Promise<void> {
  await page.getByRole("button", { name: /^\d+ selections?$/ }).click();
  await expect(selectionReview(page)).toBeVisible();
}

async function pendingSelectionTexts(page: Page): Promise<string[]> {
  await showSelectionReview(page);
  return selectionReview(page)
    .getByRole("listitem")
    .evaluateAll((elements) =>
      elements.map((element) => element.textContent ?? ""),
    );
}

async function selectText(
  page: Page,
  {
    endY,
    expected,
    startY,
  }: { endY: number; expected: string; startY: number },
) {
  await expect(async () => {
    await dragPdfTextSelection(page, {
      end: { x: 420, y: endY },
      start: { x: 68, y: startY },
    });
    expect((await readPdfSelectionProbe(page))?.text ?? "").toContain(expected);
  }).toPass({ timeout: 10_000 });
  const probe = await readPdfSelectionProbe(page);
  if (!probe) throw new Error("The real PDF drag did not create a selection.");
  return probe;
}

async function addSelection(
  page: Page,
  expected: string,
  location: "middle" | "lower" = expected === ALPHA_SECOND ? "lower" : "middle",
): Promise<string> {
  const probe = await selectText(page, {
    endY: location === "lower" ? 238 : 158,
    expected,
    startY: location === "lower" ? 212 : 132,
  });
  const overlay = page.getByTestId("add-to-context-overlay");
  await expect(overlay).toHaveAttribute(
    "data-draft-viewer-document-id",
    probe.activeViewerDocumentId,
  );
  await expect(overlay).toHaveAttribute(
    "data-active-viewer-document-id",
    probe.activeViewerDocumentId,
  );
  const addButton = page.getByRole("button", { name: "Add to context" });
  const nativeHighlight = page.getByRole("button", {
    exact: true,
    name: "Highlight",
  });
  await expect(addButton).toBeVisible();
  await expect(nativeHighlight).toBeVisible();
  const [addBox, nativeBox] = await Promise.all([
    addButton.boundingBox(),
    nativeHighlight.boundingBox(),
  ]);
  if (!addBox || !nativeBox) {
    throw new Error("Selection controls must expose browser geometry.");
  }
  expect(addBox.y + addBox.height).toBeLessThanOrEqual(probe.box.y + 3);
  expect(nativeBox.y).toBeGreaterThanOrEqual(
    probe.box.y + probe.box.height - 3,
  );
  expect(
    Math.abs(addBox.x + addBox.width / 2 - (probe.box.x + probe.box.width / 2)),
  ).toBeLessThanOrEqual(30);

  await addButton.click();
  await expect(addButton).toBeHidden();
  await expect(nativeHighlight).toBeHidden();
  await expect.poll(() => readPdfSelectionProbe(page)).toBeNull();
  await expect(page.getByPlaceholder("Add optional comment")).toBeFocused();
  await page.keyboard.press("Escape");
  await showSelectionReview(page);
  await expect(selectionRow(page, probe.text)).toContainText("Selected text");
  return probe.text;
}

function submittedSelections(log: SidebarWorkflowRequestLog) {
  return log.submittedAnchors.map((anchor) => ({
    documentId: anchor.document_id,
    messageId: anchor.message_id,
    selectionIndex: anchor.selection_index,
    text: anchor.selected_text,
    threadId: anchor.thread_id,
  }));
}

test.describe("rejected PDF selection submission", () => {
  const streamPath = buildApiPath(apiRoutes.streamChatResponse, {
    thread_id: THREAD_FIRST_ID,
  });

  test.use({
    expectedBrowserErrors: {
      entries: [
        {
          message:
            "Failed to load resource: the server responded with a status of 422",
          optional: true,
          urlPath: streamPath,
        },
      ],
    },
  });

  test("releases its quotation and comment for one explicit retry after backend rejection", async ({
    page,
  }) => {
    test.setTimeout(60_000);
    const { log } = await setupSelectionFixture(page);
    const rejectedBodies: ChatStreamSubmitRequest[] = [];
    await page.route(`${API_ORIGIN}${streamPath}`, async (route) => {
      if (route.request().method() !== "POST" || rejectedBodies.length) {
        await route.fallback();
        return;
      }
      // This boundary runs after the real composer captured and dispatched its
      // pending selections, but before the normal fixture admits the request.
      rejectedBodies.push(
        route.request().postDataJSON() as ChatStreamSubmitRequest,
      );
      await fulfillJson(
        route,
        errorResponse(
          "chat_workspace_state_invalid",
          "Selection submission rejected before admission.",
        ),
        422,
      );
    });
    await page.goto(
      `/?projectId=${PROJECT_ALPHA_ID}&threadId=${THREAD_FIRST_ID}`,
    );
    await enterFirstThread(page);
    await showDocuments(page);
    await openOrActivateDocument(page, DOC_INDEXED_ID, "Indexed Paper");
    const selected = await addSelection(page, ALPHA_FIRST);
    const editComment = selectionRow(page, selected).getByRole("button", {
      name: "Edit selection 1 comment",
      exact: true,
    });
    await editComment.click();
    const editor = page.getByPlaceholder("Add optional comment");
    const comment = "Keep this comment with its original quotation";
    await editor.fill(comment);
    await page
      .getByRole("button", { name: "Save comment", exact: true })
      .click();
    const composer = page.getByPlaceholder("Ask about the open PDFs...");
    const prompt = "Explain the quotation after an explicit retry";
    await composer.fill(prompt);
    const rejectedResponse = page.waitForResponse(
      (response) =>
        response.request().method() === "POST" &&
        response.url() === `${API_ORIGIN}${streamPath}`,
    );
    await composer.press("Enter");
    expect((await rejectedResponse).status()).toBe(422);
    expect(rejectedBodies).toHaveLength(1);
    expect(rejectedBodies[0]).toMatchObject({
      command: "submit",
      text: prompt,
      selections: [
        {
          document_id: DOC_INDEXED_ID,
          selected_text: selected,
          text: selected,
          comment,
        },
      ],
    });
    expect(rejectedBodies[0]!.selections).toHaveLength(1);
    expect(log.startBodies).toHaveLength(0);
    expect(log.submittedAnchors).toHaveLength(0);
    await expect(composer).toHaveValue(prompt);
    await page
      .locator("[data-chat-composer]")
      .getByRole("button", { name: "1 selection", exact: true })
      .click();
    await expect(selectionReview(page)).toBeVisible();
    await expect(selectionRow(page, selected)).toContainText(comment);
    await expect(editComment).toBeEnabled();
    await expect(
      selectionRow(page, selected).getByRole("button", {
        name: "Delete selection 1",
        exact: true,
      }),
    ).toBeEnabled();
    await editComment.click();
    await expect(editor).toHaveValue(comment);
    await expect(editor).toBeFocused();
    await page
      .getByRole("button", { name: "Save comment", exact: true })
      .click();
    await expect(composer).toHaveValue(prompt);

    await page.getByRole("button", { name: "Send", exact: true }).click();
    await expect.poll(() => log.startBodies.length).toBe(1);
    await expect(page.getByText(`Streamed answer for ${prompt}`)).toBeVisible();
    const accepted = log.startBodies[0] as ChatStreamSubmitRequest;
    expect(accepted.text).toBe(prompt);
    expect(accepted.selections).toEqual(rejectedBodies[0]!.selections);
    expect(accepted.selections).toHaveLength(1);
    expect(log.submittedAnchors).toHaveLength(1);
    await expect(
      page
        .locator("[data-chat-composer]")
        .getByRole("button", { name: "1 selection", exact: true }),
    ).toHaveCount(0);
  });
});

test("PDF comment navigation reveals its pane and suspends unchecked edits across artifact tabs", async ({
  page,
}) => {
  await setupSelectionFixture(page);
  const artifact = {
    id: "aaaaaaaa-aaaa-4aaa-8aaa-000000000001",
    project_id: PROJECT_ALPHA_ID,
    filename: "notes.md",
    title: "Reading notes",
    created_at: "2026-09-11T12:00:00Z",
    updated_at: "2026-09-11T12:00:00Z",
    content:
      "# Reading notes\n\n" + "Keep this reading position.\n\n".repeat(80),
    citation_parts: [],
  };
  await page.route(
    `${API_ORIGIN}/api/v1/projects/${PROJECT_ALPHA_ID}/artifacts**`,
    async (route) => {
      await fulfillJson(
        route,
        new URL(route.request().url()).pathname.endsWith(`/${artifact.id}`)
          ? artifact
          : { items: [artifact], next_cursor: null },
      );
    },
  );
  await page.goto(
    `/?projectId=${PROJECT_ALPHA_ID}&threadId=${THREAD_FIRST_ID}`,
  );
  await enterFirstThread(page);
  await showDocuments(page);
  await openOrActivateDocument(page, DOC_INDEXED_ID, "Indexed Paper");
  const selected = await addSelection(page, ALPHA_FIRST);
  await selectionRow(page, selected)
    .getByRole("button", { name: "Edit selection 1 comment", exact: true })
    .click();
  const editor = page.getByPlaceholder("Add optional comment");
  await editor.fill("Saved PDF comment");
  await page.getByRole("button", { name: "Save comment", exact: true }).click();
  const host = await page.getByTestId("embedpdf-viewer-host").elementHandle();
  const tabs = page.getByRole("navigation", { name: "Open documents" });
  await page
    .getByRole("button", { name: "Open Reading notes", exact: true })
    .click();
  const artifactViewer = page.getByTestId("artifact-viewer");
  const scroller = artifactViewer.locator("[data-artifact-viewport]");
  await expect(artifactViewer.locator(".markdown-content")).toBeVisible();
  await scroller.evaluate((element) => {
    element.scrollTop = 300;
  });
  await showSelectionReview(page);
  await selectionRow(page, selected)
    .getByRole("button", { name: "Edit selection 1 comment", exact: true })
    .click();
  await expect(page.getByTestId("embedpdf-viewer-host")).toBeVisible();
  await expect(artifactViewer).toBeHidden();
  await expect(editor).toHaveValue("Saved PDF comment");
  await expect(editor).toBeFocused();
  await editor.fill("Unchecked PDF buffer");
  await tabs.getByRole("button", { name: "notes.md", exact: true }).click();
  await expect(artifactViewer).toBeVisible();
  await expect(editor).toHaveCount(0);
  expect(await scroller.evaluate((element) => element.scrollTop)).toBe(300);
  // Layout activity in the hidden PDF must not restore its portal.
  await page.setViewportSize({ width: 1250, height: 730 });
  await expect(editor).toHaveCount(0);
  await tabs
    .getByRole("button", { name: "Indexed Paper", exact: true })
    .click();
  await expect(editor).toHaveValue("Unchecked PDF buffer");
  await expect(editor).toBeFocused();
  expect(await host!.evaluate((element) => element.isConnected)).toBe(true);
  await page.getByRole("button", { name: "Save comment", exact: true }).click();
  await showSelectionReview(page);
  await expect(selectionRow(page, selected)).toContainText(
    "Unchecked PDF buffer",
  );
});

async function chooseThread(page: Page, title: string): Promise<void> {
  await page.getByRole("button", { name: "Chats" }).click();
  await page.getByText(title, { exact: true }).click();
}

test.describe("pending selection highlight restoration", () => {
  test.use({
    expectedBrowserErrors: {
      entries: [
        {
          browserName: "chromium",
          message:
            "Failed to load resource: the server responded with a status of 404",
          urlPath: `/api/v1/documents/${DOC_INDEXED_ID}/chat-threads/${THREAD_FIRST_ID}/selection-highlights`,
          optional: true,
        },
        {
          browserName: "webkit",
          message:
            "ResizeObserver loop completed with undelivered notifications.",
          optional: true,
          repeatable: true,
        },
      ],
    },
  });
  // A read racing deletion can receive 404 before the active route clears.
  test("pending PDF highlights survive reload and thread deletion @compat", async ({
    page,
  }) => {
    test.setTimeout(60_000);
    await setupSelectionFixture(page);
    await page.goto(
      `/?projectId=${PROJECT_ALPHA_ID}&threadId=${THREAD_FIRST_ID}`,
    );
    await enterFirstThread(page);
    await showDocuments(page);
    await openOrActivateDocument(page, DOC_INDEXED_ID, "Indexed Paper");
    await addSelection(page, ALPHA_FIRST);
    await page.keyboard.press("Escape");
    const marker = page
      .getByTestId("pending-pdf-comment-markers")
      .getByRole("button", {
        name: "Edit selection 1 comment",
        exact: true,
      });
    await expect(marker).toBeVisible();
    await expect.poll(() => readTransientHighlightCount(page)).toBe(1);
    const geometry = await readTransientHighlightLocations(page);

    await page.reload();
    await enterFirstThread(page);
    await showDocuments(page);
    await openOrActivateDocument(page, DOC_INDEXED_ID, "Indexed Paper");
    await expect(marker).toBeVisible();
    await expect
      .poll(() => readTransientHighlightLocations(page))
      .toEqual(geometry);

    await page.getByRole("button", { name: "Chats", exact: true }).click();
    await page
      .getByRole("button", { name: "Thread actions for First thread" })
      .click();
    await page.getByRole("menuitem", { name: "Delete", exact: true }).click();
    await page
      .getByRole("dialog", { name: "Delete thread?" })
      .getByRole("button", { name: "Delete", exact: true })
      .click();
    await expect(page).not.toHaveURL(/threadId=/);
    await expect(marker).toBeVisible();
    await expect
      .poll(() => readTransientHighlightLocations(page))
      .toEqual(geometry);

    await marker.click();
    await page
      .getByRole("button", { name: "Delete attachment", exact: true })
      .click();
    await expect(marker).toHaveCount(0);
    await expect.poll(() => readTransientHighlightCount(page)).toBe(0);
    await page.reload();
    await expect(page.locator("embedpdf-container")).toBeVisible();
    await expect.poll(() => isPdfPageReady(page)).toBe(true);
    await expect(marker).toHaveCount(0);
    await expect.poll(() => readTransientHighlightCount(page)).toBe(0);
  });
});

test("real A/B PDF selections remain ordered through clear, submit, anchors, and reload", async ({
  page,
}) => {
  test.setTimeout(60_000);
  const { log, resolveBodies } = await setupSelectionFixture(page);
  await page.goto(
    `/?projectId=${PROJECT_ALPHA_ID}&threadId=${THREAD_FIRST_ID}`,
  );
  await enterFirstThread(page);
  await showDocuments(page);

  await openOrActivateDocument(page, DOC_INDEXED_ID, "Indexed Paper");
  const alphaText = await addSelection(page, ALPHA_FIRST);
  await expect.poll(() => readTransientHighlightCount(page)).toBe(1);
  await expect(selectionRow(page, alphaText)).toContainText("Indexed Paper");

  await openOrActivateDocument(page, DOC_SECOND_ID, "Second Indexed Paper");
  await showSelectionReview(page);
  await expect(selectionRow(page, alphaText)).toBeVisible();
  await page.keyboard.press("Escape");
  await expect.poll(() => readTransientHighlightCount(page)).toBe(0);
  const betaText = await addSelection(page, BETA, "middle");
  await expect.poll(() => readTransientHighlightCount(page)).toBe(1);
  expect(await pendingSelectionTexts(page)).toEqual([
    expect.stringContaining(alphaText),
    expect.stringContaining(betaText),
  ]);

  await openOrActivateDocument(page, DOC_INDEXED_ID, "Indexed Paper");
  await expect.poll(() => readTransientHighlightCount(page)).toBe(1);
  await showSelectionReview(page);
  await selectionRow(page, alphaText)
    .getByRole("button", { name: "Delete selection 1" })
    .click();
  await expect(selectionRow(page, alphaText)).toBeHidden();
  await expect(selectionRow(page, betaText)).toBeVisible();
  await expect.poll(() => readTransientHighlightCount(page)).toBe(0);

  await openOrActivateDocument(page, DOC_SECOND_ID, "Second Indexed Paper");
  await expect.poll(() => readTransientHighlightCount(page)).toBe(1);
  await openOrActivateDocument(page, DOC_INDEXED_ID, "Indexed Paper");
  const readdedAlphaText = await addSelection(page, ALPHA_FIRST);
  expect(readdedAlphaText).toBe(alphaText);
  expect(await pendingSelectionTexts(page)).toEqual([
    expect.stringContaining(betaText),
    expect.stringContaining(alphaText),
  ]);
  expect(resolveBodies.map(({ documentId }) => documentId)).toEqual([
    DOC_INDEXED_ID,
    DOC_SECOND_ID,
    DOC_INDEXED_ID,
  ]);

  const composer = page.getByPlaceholder("Ask about the open PDFs...");
  await page.keyboard.press("Escape");
  await composer.fill("Compare the selected passages");
  await composer.press("Enter");
  await expect.poll(() => log.startBodies.length).toBe(1);
  await expect(
    page.getByText("Streamed answer for Compare the selected passages"),
  ).toBeVisible();
  await expect(
    page
      .locator("[data-chat-composer]")
      .getByRole("button", { name: /^\d+ selections?$/ }),
  ).toHaveCount(0);
  await expect.poll(() => readTransientHighlightCount(page)).toBe(1);
  const firstThreadHighlightLocations =
    await readTransientHighlightLocations(page);

  const startBody = log.startBodies[0] as ChatStreamSubmitRequest;
  expect(Object.keys(startBody).sort()).toEqual([
    "command",
    "modelRoute",
    "selections",
    "text",
    "workspaceState",
  ]);
  expect(startBody.text).toBe("Compare the selected passages");
  expect(
    (startBody.selections ?? []).map(({ document_id, text }) => ({
      document_id,
      text,
    })),
  ).toEqual([
    { document_id: DOC_SECOND_ID, text: betaText },
    { document_id: DOC_INDEXED_ID, text: alphaText },
  ]);
  expect(startBody.workspaceState).toMatchObject({
    activeDocumentId: DOC_INDEXED_ID,
    openDocumentIds: [DOC_INDEXED_ID, DOC_SECOND_ID],
  });

  const sentBadge = page.getByRole("button", {
    name: "2 selections",
    exact: true,
  });
  await expect(sentBadge).toHaveCount(1);
  await sentBadge.click();
  await expect(sentBadge).toHaveAttribute("aria-expanded", "true");
  await expect(selectionRow(page, alphaText)).toContainText(
    "Indexed Paper, page 1",
  );
  await expect(selectionRow(page, betaText)).toContainText(
    "Second Indexed Paper, page 1",
  );
  await expect(
    selectionReview(page).getByRole("button", {
      name: /^(Edit|Delete) selection/,
    }),
  ).toHaveCount(0);
  await page.keyboard.press("Escape");
  await expect(sentBadge).toHaveAttribute("aria-expanded", "false");

  const humanMessageId = submittedSelections(log)[0]?.messageId;
  expect(humanMessageId).toEqual(expect.any(String));
  expect(submittedSelections(log)).toEqual([
    {
      documentId: DOC_SECOND_ID,
      messageId: humanMessageId,
      selectionIndex: 0,
      text: betaText,
      threadId: THREAD_FIRST_ID,
    },
    {
      documentId: DOC_INDEXED_ID,
      messageId: humanMessageId,
      selectionIndex: 1,
      text: alphaText,
      threadId: THREAD_FIRST_ID,
    },
  ]);
  expect(log.stableAnchors).toEqual([
    expect.objectContaining({ preview: betaText, thread_id: THREAD_FIRST_ID }),
  ]);

  await chooseThread(page, "Second thread");
  await showDocuments(page);
  await openOrActivateDocument(page, DOC_INDEXED_ID, "Indexed Paper");
  await expect
    .poll(
      () =>
        log.selectionHighlightResponses
          .filter(
            ({ documentId, threadId }) =>
              documentId === DOC_INDEXED_ID && threadId === THREAD_SECOND_ID,
          )
          .at(-1)?.count,
    )
    .toBe(1);
  await expect.poll(() => readTransientHighlightCount(page)).toBe(1);
  await expect
    .poll(() => readTransientHighlightLocations(page))
    .not.toEqual(firstThreadHighlightLocations);
  expect(
    log.messageRequests.filter(({ threadId }) => threadId === THREAD_SECOND_ID),
  ).toEqual([{ before: null, threadId: THREAD_SECOND_ID }]);
  await expect(
    page.getByRole("button", { name: alphaText, exact: true }),
  ).toHaveCount(0);
  await openOrActivateDocument(page, DOC_SECOND_ID, "Second Indexed Paper");
  await expect.poll(() => readTransientHighlightCount(page)).toBe(0);
  await expect
    .poll(
      () =>
        log.chatAnchorResponses
          .filter(({ documentId }) => documentId === DOC_SECOND_ID)
          .at(-1)?.previews,
    )
    .toEqual([betaText]);
  const stableAnchor = page.getByRole("button", {
    name: betaText,
    exact: true,
  });
  await expect(stableAnchor).toHaveCount(1);
  await stableAnchor.click();
  await expect(page).toHaveURL(new RegExp(`threadId=${THREAD_FIRST_ID}`));

  await page.reload();
  await expect(sentBadge).toBeVisible();
  await expect(
    page
      .locator("[data-chat-composer]")
      .getByRole("button", { name: /^\d+ selections?$/ }),
  ).toHaveCount(0);
  await expect(page.getByTestId("workspace-probe")).toHaveAttribute(
    "data-open-document-ids",
    `${DOC_INDEXED_ID},${DOC_SECOND_ID}`,
  );
  await expect(
    page.getByRole("button", { name: "Add to context" }),
  ).toBeHidden();
  await expect(page.getByTestId("add-to-context-overlay")).toHaveAttribute(
    "data-draft-viewer-document-id",
    "",
  );
  await expect.poll(() => isPdfPageReady(page), { timeout: 10_000 }).toBe(true);
  await expect.poll(() => readPdfSelectionProbe(page)).toBeNull();
  await expect
    .poll(
      () =>
        log.selectionHighlightResponses
          .filter(
            ({ documentId, threadId }) =>
              documentId === DOC_INDEXED_ID && threadId === THREAD_FIRST_ID,
          )
          .at(-1)?.count,
    )
    .toBe(1);
  await expect.poll(() => readTransientHighlightCount(page)).toBe(1);
  await expect(
    page.getByRole("button", { name: alphaText, exact: true }),
  ).toHaveCount(0);
  await page
    .getByRole("button", { name: "Second Indexed Paper", exact: true })
    .click();
  await expect.poll(() => isPdfPageReady(page), { timeout: 10_000 }).toBe(true);
  await expect.poll(() => readTransientHighlightCount(page)).toBe(1);
  await expect(
    page.getByRole("button", { name: betaText, exact: true }),
  ).toHaveCount(1);
});

test("two locations in one PDF append highlights and clear independently", async ({
  page,
}) => {
  test.setTimeout(60_000);
  const { log } = await setupSelectionFixture(page);
  await page.goto(
    `/?projectId=${PROJECT_ALPHA_ID}&threadId=${THREAD_FIRST_ID}`,
  );
  await enterFirstThread(page);
  await showDocuments(page);
  await openOrActivateDocument(page, DOC_INDEXED_ID, "Indexed Paper");

  const firstText = await addSelection(page, ALPHA_FIRST);
  const firstHighlightLocations = await readTransientHighlightLocations(page);
  expect(firstHighlightLocations).toHaveLength(1);
  const firstHighlightLocation = firstHighlightLocations[0];
  if (!firstHighlightLocation) {
    throw new Error("The first selection must install an A1 highlight.");
  }
  const secondText = await addSelection(page, ALPHA_SECOND);
  expect(await pendingSelectionTexts(page)).toEqual([
    expect.stringContaining(firstText),
    expect.stringContaining(secondText),
  ]);
  await expect.poll(() => readTransientHighlightCount(page)).toBe(2);
  const appendedHighlightLocations =
    await readTransientHighlightLocations(page);
  expect(appendedHighlightLocations).toHaveLength(2);
  expect(appendedHighlightLocations).toContainEqual(firstHighlightLocation);
  const secondHighlightLocation = appendedHighlightLocations.find(
    (location) =>
      JSON.stringify(location) !== JSON.stringify(firstHighlightLocation),
  );
  if (!secondHighlightLocation) {
    throw new Error(
      "The second selection must install a distinct A2 highlight.",
    );
  }

  await selectionRow(page, firstText)
    .getByRole("button", { name: "Delete selection 1" })
    .click();
  await expect(selectionRow(page, firstText)).toBeHidden();
  await expect(selectionRow(page, secondText)).toBeVisible();
  await expect
    .poll(() => readTransientHighlightLocations(page))
    .toEqual([secondHighlightLocation]);
  const readdedFirstText = await addSelection(page, ALPHA_FIRST);
  expect(readdedFirstText).toBe(firstText);
  await expect
    .poll(() => readTransientHighlightLocations(page))
    .toEqual(appendedHighlightLocations);
  expect(await pendingSelectionTexts(page)).toEqual([
    expect.stringContaining(secondText),
    expect.stringContaining(firstText),
  ]);

  const composer = page.getByPlaceholder("Ask about the open PDFs...");
  await page.keyboard.press("Escape");
  await composer.fill("Compare two places in the same document");
  await composer.press("Enter");
  await expect.poll(() => log.startBodies.length).toBe(1);
  await expect(
    page.getByText(
      "Streamed answer for Compare two places in the same document",
    ),
  ).toBeVisible();
  const body = log.startBodies[0] as ChatStreamSubmitRequest;
  expect(
    (body.selections ?? []).map(({ document_id, text }) => ({
      document_id,
      text,
    })),
  ).toEqual([
    { document_id: DOC_INDEXED_ID, text: secondText },
    { document_id: DOC_INDEXED_ID, text: firstText },
  ]);
  const humanMessageId = submittedSelections(log)[0]?.messageId;
  expect(humanMessageId).toEqual(expect.any(String));
  expect(submittedSelections(log)).toEqual([
    {
      documentId: DOC_INDEXED_ID,
      messageId: humanMessageId,
      selectionIndex: 0,
      text: secondText,
      threadId: THREAD_FIRST_ID,
    },
    {
      documentId: DOC_INDEXED_ID,
      messageId: humanMessageId,
      selectionIndex: 1,
      text: firstText,
      threadId: THREAD_FIRST_ID,
    },
  ]);
  await expect(
    page.getByRole("button", { name: "2 selections", exact: true }),
  ).toHaveCount(1);
  await showSelectionReview(page);
  await expect(selectionRow(page, firstText)).toContainText(
    "Indexed Paper, page 1",
  );
  await expect(selectionRow(page, secondText)).toContainText(
    "Indexed Paper, page 1",
  );
  await expect(
    selectionReview(page).getByRole("button", {
      name: /^(Edit|Delete) selection/,
    }),
  ).toHaveCount(0);
  await expect
    .poll(async () => {
      const locations = await readTransientHighlightLocations(page);
      return locations.flatMap((location) => location.rects).length;
    })
    .toBe(2);
});

test("unchecked PDF comment stays reachable after scrolling and its pencil reveals the source", async ({
  page,
}) => {
  test.setTimeout(60_000);
  await page.setViewportSize({ width: 1280, height: 600 });
  const { log } = await setupSelectionFixture(page);
  await page.goto(
    `/?projectId=${PROJECT_ALPHA_ID}&threadId=${THREAD_FIRST_ID}`,
  );
  await enterFirstThread(page);
  await showDocuments(page);
  await openOrActivateDocument(page, DOC_INDEXED_ID, "Indexed Paper");
  const probe = await selectText(page, {
    startY: 132,
    endY: 158,
    expected: ALPHA_FIRST,
  });
  await page.getByRole("button", { name: "Add to context" }).click();
  const editor = page.getByRole("dialog", {
    name: "Optional attachment comment",
  });
  const field = page.getByPlaceholder("Add optional comment");
  const comment =
    "Keep this exact unchecked comment\nwith its original quotation";
  await field.fill(comment);
  const marker = page
    .getByTestId("pending-pdf-comment-markers")
    .getByRole("button", { name: "Edit selection 1 comment" });
  await expect(marker).toBeVisible();
  for (let step = 0; step < 4; step += 1) {
    await page.getByRole("button", { name: "Zoom Menu", exact: true }).click();
    await page.getByRole("menuitem", { name: "Zoom In", exact: true }).click();
  }
  const viewerBox = await page.locator("embedpdf-container").boundingBox();
  if (!viewerBox) throw new Error("PDF viewer must have browser geometry.");
  await page.mouse.move(
    viewerBox.x + viewerBox.width / 2,
    viewerBox.y + viewerBox.height - 40,
  );
  await expect
    .poll(async () => {
      await page.mouse.wheel(0, 1600);
      return marker.count();
    })
    .toBe(0);
  await page.getByRole("button", { name: "Send", exact: true }).click();
  await expect(editor).toBeVisible();
  await expect(editor).toBeInViewport({ ratio: 1 });
  await expect(field).toHaveValue(comment);
  await expect(field).toBeFocused();
  await expect(editor.getByRole("status")).toContainText("Click Save comment");
  expect(log.startBodies).toHaveLength(0);
  await showSelectionReview(page);
  await selectionRow(page, probe.text)
    .getByRole("button", { name: "Edit selection 1 comment", exact: true })
    .click();
  await expect(marker).toBeVisible();
  await expect(field).toBeFocused();
  await expect(field).toHaveValue(comment);
  await page.getByRole("button", { name: "Save comment", exact: true }).click();
  await page.getByRole("button", { name: "Send", exact: true }).click();
  await expect.poll(() => log.startBodies.length).toBe(1);
  expect(log.startBodies[0]).toMatchObject({
    text: "",
    selections: [
      {
        document_id: DOC_INDEXED_ID,
        selected_text: probe.text,
        text: probe.text,
        comment,
      },
    ],
  });
  await expect(marker).toHaveCount(0);
  await expect(
    page
      .locator("[data-chat-composer]")
      .getByRole("button", { name: "1 selection", exact: true }),
  ).toHaveCount(0);
});

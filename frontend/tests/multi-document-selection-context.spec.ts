import { expect, test, type Locator, type Page } from "@playwright/test";

import type {
  ActiveSelectionRequest,
  ChatRunRequest,
  ResolvedSelectionResponse,
  SelectionResolveRequest,
} from "../src/lib/api-client/types.gen";
import {
  selectionPdfBuffer,
  type SelectionPdfLine,
} from "./fixtures/api-factories";
import { corsHeaders, errorResponse, fulfillJson } from "./fixtures/api-core";
import {
  dragPdfTextSelection,
  isPdfPageReady,
  readPdfSelectionProbe,
  readTransientHighlightCount,
  readTransientHighlightLocations,
} from "./fixtures/pdf-selection-interaction";
import {
  DOC_INDEXED_ID,
  DOC_SECOND_ID,
  DOC_UPLOADED_ID,
  PROJECT_ALPHA_ID,
  PROJECT_BETA_ID,
  setupSidebarWorkflowMocks,
  THREAD_FIRST_ID,
  type SidebarWorkflowRequestLog,
} from "./fixtures/sidebar-workflow";

const ALPHA_FIRST = "ALPHA FIRST CONTEXT PHRASE";
const ALPHA_SECOND = "ALPHA SECOND CONTEXT PHRASE";
const BETA = "BETA CONTEXT PHRASE";
const MOCK_API_ORIGIN = "http://math-reader-selection-e2e.invalid";
const ALPHA_LINES = [
  { text: ALPHA_FIRST, x: 72, y: 640 },
  { text: ALPHA_SECOND, x: 72, y: 560 },
] satisfies readonly SelectionPdfLine[];
const BETA_LINES = [
  { text: BETA, x: 72, y: 640 },
] satisfies readonly SelectionPdfLine[];

type SelectionFixture = {
  log: SidebarWorkflowRequestLog;
  resolveBodies: Array<{
    body: SelectionResolveRequest;
    documentId: string;
  }>;
};

async function setupSelectionFixture(page: Page): Promise<SelectionFixture> {
  const log = await setupSidebarWorkflowMocks(page, {
    apiOrigin: MOCK_API_ORIGIN,
    includeThreadRead: true,
  });
  const resolveBodies: SelectionFixture["resolveBodies"] = [];
  const pdfs = new Map([
    [DOC_INDEXED_ID, selectionPdfBuffer(ALPHA_LINES)],
    [DOC_SECOND_ID, selectionPdfBuffer(BETA_LINES)],
  ]);

  for (const [documentId, pdf] of pdfs) {
    await page.route(
      `${MOCK_API_ORIGIN}/api/v1/documents/${documentId}/pdf`,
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
      `${MOCK_API_ORIGIN}/api/v1/documents/${documentId}/selection/resolve`,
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
          line_regions: [],
          matched_blocks_by_page: [],
          matched_page_indices: body.pages.map((item) => item.page_index),
          raw_pdf_text: body.text,
          resolution_method: "raw_pdf_text",
          resolved_pages: body.pages,
          selection_expansion: null,
          sentence_indices: [],
          source_offsets: { end: body.text.length, start: 0 },
          text: body.text,
          text_match_score: 1,
        };
        await fulfillJson(route, response);
      },
    );
  }

  return { log, resolveBodies };
}

function documentCard(page: Page, title: string): Locator {
  return page.getByRole("group", {
    exact: true,
    name: `Document: ${title}`,
  });
}

async function showDocuments(page: Page): Promise<void> {
  await page.getByRole("button", { name: "Documents" }).click();
}

async function enterFirstThread(page: Page): Promise<void> {
  await page
    .getByRole("button", { exact: true, name: "Alpha Project" })
    .click();
  await page.getByText("First thread preview", { exact: true }).click();
  await expect(page).toHaveURL(new RegExp(`threadId=${THREAD_FIRST_ID}`));
}

async function openOrActivateDocument(
  page: Page,
  title: string,
): Promise<void> {
  const card = documentCard(page, title);
  const active = card.getByRole("button", { name: "Active" });
  if (!(await active.isVisible())) {
    const open = card.getByRole("button", { name: "Open" });
    if (await open.isVisible()) {
      await open.click();
    } else {
      await card.getByRole("button", { name: "Activate" }).click();
    }
  }
  await expect(active).toBeVisible({ timeout: 15_000 });
  await expect(page.locator("embedpdf-container")).toBeVisible();
  await expect.poll(() => isPdfPageReady(page), { timeout: 10_000 }).toBe(true);
}

function pendingCard(page: Page, text: string): Locator {
  return page.getByRole("group", {
    exact: true,
    name: `Pending selection: ${text}`,
  });
}

async function pendingCardTexts(page: Page): Promise<string[]> {
  const cards = page.getByRole("group", { name: /^Pending selection: / });
  return cards.evaluateAll((elements) =>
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
  await expect(pendingCard(page, probe.text)).toContainText(
    "Pending selection",
  );
  return probe.text;
}

function sentSelectionButton(page: Page, documentTitle: string): Locator {
  return page.getByRole("button", {
    name: new RegExp(`^Selection sent ${documentTitle}, page 1`),
  });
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

async function chooseThread(page: Page, preview: string): Promise<void> {
  await page.getByRole("button", { name: "Chats" }).click();
  await page.getByText(preview, { exact: true }).click();
}

function canonicalChatRunRequest(documentId = DOC_INDEXED_ID): ChatRunRequest {
  return {
    currentPdfDocumentId: DOC_INDEXED_ID,
    currentPdfName: "Indexed Paper",
    currentPdfPage: {
      document_id: DOC_INDEXED_ID,
      page_index: 0,
      page_number: 1,
    },
    message: "Validate the fixture boundary",
    message_id: "77777777-7777-4777-8777-777777777777",
    selections: [
      {
        document_id: documentId,
        document_title: "Indexed Paper",
        pages: [
          {
            page_index: 0,
            rects: [{ x0: 1, x1: 2, y0: 3, y1: 4 }],
          },
        ],
        text: "Fixture selection",
      },
    ],
    workspaceState: {
      activeDocumentId: DOC_INDEXED_ID,
      openDocumentIds: [DOC_INDEXED_ID],
      pageByDocumentId: { [DOC_INDEXED_ID]: 1 },
    },
  };
}

async function browserFetchJson(
  page: Page,
  request: { body?: unknown; method: string; url: string },
): Promise<{ body: unknown; status: number }> {
  return page.evaluate(async ({ body, method, url }) => {
    const response = await fetch(url, {
      body: body === undefined ? undefined : JSON.stringify(body),
      headers:
        body === undefined ? undefined : { "content-type": "application/json" },
      method,
    });
    return { body: await response.json(), status: response.status };
  }, request);
}

async function uploadForeignProjectDocument(page: Page): Promise<number> {
  return page.evaluate(
    async ({ apiOrigin, projectId }) => {
      const form = new FormData();
      form.append("title", "Foreign project document");
      form.append(
        "file",
        new File(["fixture pdf"], "foreign.pdf", {
          type: "application/pdf",
        }),
      );
      const response = await fetch(
        `${apiOrigin}/api/v1/projects/${projectId}/documents/upload`,
        { body: form, method: "POST" },
      );
      return response.status;
    },
    { apiOrigin: MOCK_API_ORIGIN, projectId: PROJECT_BETA_ID },
  );
}

test("real A/B PDF selections remain ordered through clear, submit, anchors, and reload", async ({
  page,
}) => {
  test.setTimeout(60_000);
  const { log, resolveBodies } = await setupSelectionFixture(page);
  await page.goto(
    `/?projectId=${PROJECT_ALPHA_ID}&threadId=${THREAD_FIRST_ID}&apiUrl=${encodeURIComponent(MOCK_API_ORIGIN)}`,
  );
  await enterFirstThread(page);
  await showDocuments(page);

  await openOrActivateDocument(page, "Indexed Paper");
  const alphaText = await addSelection(page, ALPHA_FIRST);
  await expect.poll(() => readTransientHighlightCount(page)).toBe(1);
  await expect(pendingCard(page, alphaText)).toContainText("Indexed Paper");

  await openOrActivateDocument(page, "Second Indexed Paper");
  await expect(pendingCard(page, alphaText)).toBeVisible();
  await expect.poll(() => readTransientHighlightCount(page)).toBe(0);
  const betaText = await addSelection(page, BETA, "middle");
  await expect.poll(() => readTransientHighlightCount(page)).toBe(1);
  expect(await pendingCardTexts(page)).toEqual([
    expect.stringContaining(alphaText),
    expect.stringContaining(betaText),
  ]);

  await openOrActivateDocument(page, "Indexed Paper");
  await expect.poll(() => readTransientHighlightCount(page)).toBe(1);
  await pendingCard(page, alphaText)
    .getByRole("button", { name: "Clear" })
    .click();
  await expect(pendingCard(page, alphaText)).toBeHidden();
  await expect(pendingCard(page, betaText)).toBeVisible();
  await expect.poll(() => readTransientHighlightCount(page)).toBe(0);

  await openOrActivateDocument(page, "Second Indexed Paper");
  await expect.poll(() => readTransientHighlightCount(page)).toBe(1);
  await openOrActivateDocument(page, "Indexed Paper");
  const readdedAlphaText = await addSelection(page, ALPHA_FIRST);
  expect(readdedAlphaText).toBe(alphaText);
  expect(await pendingCardTexts(page)).toEqual([
    expect.stringContaining(betaText),
    expect.stringContaining(alphaText),
  ]);
  expect(resolveBodies.map(({ documentId }) => documentId)).toEqual([
    DOC_INDEXED_ID,
    DOC_SECOND_ID,
    DOC_INDEXED_ID,
  ]);

  const composer = page.getByPlaceholder("Ask about the open PDFs...");
  await composer.fill("Compare the selected passages");
  await composer.press("Enter");
  await expect.poll(() => log.startBodies.length).toBe(1);
  await expect(
    page.getByText("Streamed answer for Compare the selected passages"),
  ).toBeVisible();
  await expect(pendingCard(page, alphaText)).toBeHidden();
  await expect(pendingCard(page, betaText)).toBeHidden();
  await expect.poll(() => readTransientHighlightCount(page)).toBe(0);

  const startBody = log.startBodies[0] as {
    message: string;
    message_id: string;
    selections: ActiveSelectionRequest[];
    workspaceState: {
      activeDocumentId: string;
      openDocumentIds: string[];
      pageByDocumentId: Record<string, number>;
    };
  };
  expect(Object.keys(startBody).sort()).toEqual([
    "agentApiKey",
    "agentBaseUrl",
    "agentModel",
    "agentProvider",
    "agentReasoningEffort",
    "currentPdfDocumentId",
    "currentPdfName",
    "currentPdfPage",
    "message",
    "message_id",
    "selections",
    "workspaceState",
  ]);
  expect(
    startBody.selections.map(({ document_id, text }) => ({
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

  const sentAlpha = sentSelectionButton(page, "Indexed Paper");
  const sentBeta = sentSelectionButton(page, "Second Indexed Paper");
  await expect(sentAlpha).toHaveAttribute("aria-expanded", "false");
  await expect(sentBeta).toHaveAttribute("aria-expanded", "false");
  await sentAlpha.click();
  await expect(sentAlpha).toHaveAttribute("aria-expanded", "true");
  await expect(sentBeta).toHaveAttribute("aria-expanded", "false");
  await sentBeta.click();
  await expect(sentAlpha).toHaveAttribute("aria-expanded", "true");
  await expect(sentBeta).toHaveAttribute("aria-expanded", "true");
  await sentAlpha.click();
  await expect(sentAlpha).toHaveAttribute("aria-expanded", "false");
  await expect(sentBeta).toHaveAttribute("aria-expanded", "true");
  await expect(page.getByRole("button", { name: "Clear" })).toHaveCount(0);

  const humanMessageId = startBody.message_id;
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

  await chooseThread(page, "Second thread preview");
  await showDocuments(page);
  await openOrActivateDocument(page, "Indexed Paper");
  await page.getByRole("button", { name: alphaText, exact: true }).click();
  await expect(page).toHaveURL(new RegExp(`threadId=${THREAD_FIRST_ID}`));

  await chooseThread(page, "Second thread preview");
  await showDocuments(page);
  await openOrActivateDocument(page, "Second Indexed Paper");
  await page.getByRole("button", { name: betaText, exact: true }).click();
  await expect(page).toHaveURL(new RegExp(`threadId=${THREAD_FIRST_ID}`));

  await page.reload();
  await expect(sentAlpha).toBeVisible();
  await expect(sentBeta).toBeVisible();
  await expect(
    page.getByText("Pending selection", { exact: true }),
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
  await expect.poll(() => readTransientHighlightCount(page)).toBe(0);
  await expect(
    page.getByRole("button", { name: alphaText, exact: true }),
  ).toBeVisible();
  await page.getByRole("tab", { name: "Second Indexed Paper" }).click();
  await expect.poll(() => isPdfPageReady(page), { timeout: 10_000 }).toBe(true);
  await expect(
    page.getByRole("button", { name: betaText, exact: true }),
  ).toBeVisible();
});

test("two locations in one PDF append highlights and clear independently", async ({
  page,
}) => {
  test.setTimeout(60_000);
  const { log } = await setupSelectionFixture(page);
  await page.goto(
    `/?projectId=${PROJECT_ALPHA_ID}&threadId=${THREAD_FIRST_ID}&apiUrl=${encodeURIComponent(MOCK_API_ORIGIN)}`,
  );
  await enterFirstThread(page);
  await showDocuments(page);
  await openOrActivateDocument(page, "Indexed Paper");

  const firstText = await addSelection(page, ALPHA_FIRST);
  const firstHighlightLocations = await readTransientHighlightLocations(page);
  expect(firstHighlightLocations).toHaveLength(1);
  const firstHighlightLocation = firstHighlightLocations[0];
  if (!firstHighlightLocation) {
    throw new Error("The first selection must install an A1 highlight.");
  }
  const secondText = await addSelection(page, ALPHA_SECOND);
  expect(await pendingCardTexts(page)).toEqual([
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

  await pendingCard(page, firstText)
    .getByRole("button", { name: "Clear" })
    .click();
  await expect(pendingCard(page, firstText)).toBeHidden();
  await expect(pendingCard(page, secondText)).toBeVisible();
  await expect
    .poll(() => readTransientHighlightLocations(page))
    .toEqual([secondHighlightLocation]);
  const readdedFirstText = await addSelection(page, ALPHA_FIRST);
  expect(readdedFirstText).toBe(firstText);
  await expect
    .poll(() => readTransientHighlightLocations(page))
    .toEqual(appendedHighlightLocations);
  expect(await pendingCardTexts(page)).toEqual([
    expect.stringContaining(secondText),
    expect.stringContaining(firstText),
  ]);

  const composer = page.getByPlaceholder("Ask about the open PDFs...");
  await composer.fill("Compare two places in the same document");
  await composer.press("Enter");
  await expect.poll(() => log.startBodies.length).toBe(1);
  await expect(
    page.getByText(
      "Streamed answer for Compare two places in the same document",
    ),
  ).toBeVisible();
  const body = log.startBodies[0] as {
    message_id: string;
    selections: ActiveSelectionRequest[];
  };
  expect(
    body.selections.map(({ document_id, text }) => ({ document_id, text })),
  ).toEqual([
    { document_id: DOC_INDEXED_ID, text: secondText },
    { document_id: DOC_INDEXED_ID, text: firstText },
  ]);
  expect(submittedSelections(log)).toEqual([
    {
      documentId: DOC_INDEXED_ID,
      messageId: body.message_id,
      selectionIndex: 0,
      text: secondText,
      threadId: THREAD_FIRST_ID,
    },
    {
      documentId: DOC_INDEXED_ID,
      messageId: body.message_id,
      selectionIndex: 1,
      text: firstText,
      threadId: THREAD_FIRST_ID,
    },
  ]);
  await expect(sentSelectionButton(page, "Indexed Paper")).toHaveCount(2);
  await expect(page.getByRole("button", { name: "Clear" })).toHaveCount(0);
  await expect.poll(() => readTransientHighlightCount(page)).toBe(0);
});

test("selection fixtures reject malformed contracts, wrong methods, and cross-project documents", async ({
  page,
}) => {
  const { log } = await setupSelectionFixture(page);
  await page.goto(
    `/?projectId=${PROJECT_ALPHA_ID}&threadId=${THREAD_FIRST_ID}&apiUrl=${encodeURIComponent(MOCK_API_ORIGIN)}`,
  );

  const endpoint = `${MOCK_API_ORIGIN}/api/v1/chat/threads/${THREAD_FIRST_ID}/runs`;
  const canonical = canonicalChatRunRequest();
  const unknownTopLevel = await browserFetchJson(page, {
    body: { ...canonical, unexpected_fixture_field: true },
    method: "POST",
    url: endpoint,
  });
  expect(unknownTopLevel).toMatchObject({
    body: { error: { code: "invalid_chat_run_request" } },
    status: 422,
  });

  const selection = canonical.selections[0];
  const pageSelection = selection?.pages[0];
  if (!selection || !pageSelection) {
    throw new Error("The canonical fixture selection must be complete.");
  }
  const unknownNested = await browserFetchJson(page, {
    body: {
      ...canonical,
      selections: [
        {
          ...selection,
          pages: [{ ...pageSelection, unexpected: true }],
        },
      ],
    },
    method: "POST",
    url: endpoint,
  });
  expect(unknownNested).toMatchObject({
    body: { error: { code: "invalid_chat_run_request" } },
    status: 422,
  });

  const incompleteWorkspace = await browserFetchJson(page, {
    body: {
      ...canonical,
      workspaceState: {
        activeDocumentId: DOC_INDEXED_ID,
        openDocumentIds: [DOC_INDEXED_ID],
      },
    },
    method: "POST",
    url: endpoint,
  });
  expect(incompleteWorkspace).toMatchObject({
    body: { error: { code: "invalid_chat_run_request" } },
    status: 422,
  });

  const wrongPdfMethod = await browserFetchJson(page, {
    method: "PUT",
    url: `${MOCK_API_ORIGIN}/api/v1/documents/${DOC_INDEXED_ID}/pdf`,
  });
  expect(wrongPdfMethod).toMatchObject({
    body: { error: { code: "method_not_allowed" } },
    status: 405,
  });
  const wrongResolveMethod = await browserFetchJson(page, {
    method: "GET",
    url: `${MOCK_API_ORIGIN}/api/v1/documents/${DOC_INDEXED_ID}/selection/resolve`,
  });
  expect(wrongResolveMethod).toMatchObject({
    body: { error: { code: "method_not_allowed" } },
    status: 405,
  });

  expect(await uploadForeignProjectDocument(page)).toBe(201);
  const crossProjectSelection = await browserFetchJson(page, {
    body: canonicalChatRunRequest(DOC_UPLOADED_ID),
    method: "POST",
    url: endpoint,
  });
  expect(crossProjectSelection).toMatchObject({
    body: { error: { code: "selection_document_not_found" } },
    status: 422,
  });
  expect(log.startBodies).toHaveLength(0);
});

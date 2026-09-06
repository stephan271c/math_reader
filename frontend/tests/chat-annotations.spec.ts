import { expect, test, type Locator, type Page } from "./fixtures/test";

import type {
  ChatStreamSubmitRequest,
  SelectionResolveRequest,
} from "../src/lib/api-client/types.gen";
import { API_ORIGIN, corsHeaders, fulfillJson } from "./fixtures/api-core";
import { selectionPdfBuffer } from "./fixtures/api-factories";
import {
  dragPdfTextSelection,
  isPdfPageReady,
  readPdfSelectionProbe,
} from "./fixtures/pdf-selection-interaction";
import { openOrActivateProjectDocument } from "./fixtures/project-document-navigation";
import {
  DOC_INDEXED_ID,
  DOC_SECOND_ID,
  PROJECT_ALPHA_ID,
  setupSidebarWorkflowMocks,
  THREAD_FIRST_ID,
} from "./fixtures/sidebar-workflow";
import {
  CROSS_NODE_CHAT_QUOTE,
  OLD_CHAT_QUOTE,
  REPEATED_CHAT_QUOTE,
} from "./fixtures/sidebar-workflow/chat-annotations";
import { MESSAGE_ASSISTANT_ID } from "./fixtures/sidebar-workflow/state";

const THREAD_URL = `/?projectId=${PROJECT_ALPHA_ID}&threadId=${THREAD_FIRST_ID}`;
const SAVE_CUE =
  "Click Save comment to confirm your comment before continuing.";

function sourceBody(page: Page): Locator {
  return page.locator(
    `[data-chat-annotation-source][data-chat-message-id="${MESSAGE_ASSISTANT_ID}"][data-chat-body-index="0"]`,
  );
}

// Use the browser's real Selection/Range and measured text geometry. This does
// not invoke a feature callback or inject application state, and supports a
// quotation crossing Markdown text nodes as well as repeated occurrences.
async function selectText(
  page: Page,
  root: Locator,
  quote: string,
  occurrence = 0,
): Promise<{ x: number; y: number }> {
  const point = await root.evaluate(
    async (element, input) => {
      const walker = document.createTreeWalker(element, NodeFilter.SHOW_TEXT);
      const nodes: Text[] = [];
      let text = "";
      while (walker.nextNode()) {
        nodes.push(walker.currentNode as Text);
        text += walker.currentNode.textContent ?? "";
      }
      let start = -1;
      for (let index = 0; index <= input.occurrence; index += 1) {
        start = text.indexOf(input.quote, start + 1);
        if (start < 0)
          throw new Error(`Quotation occurrence missing: ${input.quote}`);
      }
      const boundary = (offset: number): [Text, number] => {
        for (const node of nodes) {
          if (offset < node.length) return [node, offset];
          offset -= node.length;
        }
        if (offset === 0 && nodes.length) {
          const last = nodes[nodes.length - 1]!;
          return [last, last.length];
        }
        throw new Error("Quotation boundary lies outside the source body");
      };
      const range = document.createRange();
      range.setStart(...boundary(start));
      range.setEnd(...boundary(start + input.quote.length));
      range.startContainer.parentElement!.scrollIntoView({ block: "center" });
      await new Promise<void>((resolve) =>
        requestAnimationFrame(() => resolve()),
      );
      const selection = window.getSelection()!;
      selection.removeAllRanges();
      selection.addRange(range);
      const rect = range.getClientRects()[0]!;
      return { x: rect.x + rect.width / 2, y: rect.y + rect.height / 2 };
    },
    { quote, occurrence },
  );
  await page.mouse.move(point.x, point.y);
  await page.mouse.up();
  await expect
    .poll(() => page.evaluate(() => window.getSelection()?.toString()))
    .toBe(quote);
  return point;
}

async function addAnnotation(
  page: Page,
  quote: string,
  occurrence = 0,
): Promise<void> {
  await expect(sourceBody(page).locator(".markdown-content")).toBeVisible();
  await selectText(page, sourceBody(page), quote, occurrence);
  await page
    .getByRole("button", { name: "Add to context", exact: true })
    .click();
  await expect(page.getByPlaceholder("Add optional comment")).toBeFocused();
}

async function saveComment(page: Page, comment: string): Promise<void> {
  await page.getByPlaceholder("Add optional comment").fill(comment);
  await page.getByRole("button", { name: "Save comment", exact: true }).click();
  await expect(page.getByPlaceholder("Add optional comment")).toHaveCount(0);
}

test("saved comments dismiss unchanged and only re-edits show the save cue", async ({
  page,
}) => {
  const log = await setupSidebarWorkflowMocks(page, {
    chatAnnotationHistory: true,
    includeThreadRead: true,
  });
  await page.goto(THREAD_URL);
  await addAnnotation(page, REPEATED_CHAT_QUOTE);
  await saveComment(page, "Saved comment");
  const marker = page.getByRole("button", {
    name: "Edit chat annotation 1",
    exact: true,
  });
  const editor = page.getByPlaceholder("Add optional comment");
  const composer = page.getByPlaceholder("Ask about the open PDFs...");
  await marker.click();
  await expect(editor).toHaveValue("Saved comment");
  await composer.click();
  await expect(editor).toHaveCount(0);
  // Closing clears the persisted buffer, so reload cannot reopen the editor.
  await page.reload();
  await expect(marker).toBeVisible();
  await expect(editor).toHaveCount(0);
  await marker.click();
  await editor.fill("Changed comment");
  await composer.click();
  await expect(
    page.getByRole("status").filter({ hasText: SAVE_CUE }),
  ).toBeVisible();
  await editor.fill("Saved comment");
  await page.keyboard.press("Escape");
  await expect(editor).toHaveCount(0);
  await marker.click();
  await page.getByRole("button", { name: "Send", exact: true }).click();
  await expect.poll(() => log.startBodies.length).toBe(1);
  expect(log.startBodies[0]).toMatchObject({
    chat_annotations: [{ comment: "Saved comment" }],
  });
});

test("bold text and math share continuous highlight strokes that follow wrapping", async ({
  page,
}, testInfo) => {
  await setupSidebarWorkflowMocks(page, {
    chatAnnotationHistory: true,
    includeThreadRead: true,
  });
  await page.goto(THREAD_URL);
  const source = sourceBody(page);
  const paragraph = source
    .locator("p")
    .filter({ hasText: "Theorem 11.7 says:" });
  await expect(paragraph.locator(".katex").first()).toBeVisible();
  await paragraph.scrollIntoViewIfNeeded();
  const point = await paragraph.evaluate(async (element) => {
    await document.fonts.ready;
    const range = document.createRange();
    range.selectNodeContents(element);
    const selection = window.getSelection()!;
    selection.removeAllRanges();
    selection.addRange(range);
    const rect = element.getBoundingClientRect();
    return { x: rect.x + 5, y: rect.y + 5 };
  });
  await page.mouse.move(point.x, point.y);
  await page.mouse.up();
  await page
    .getByRole("button", { name: "Add to context", exact: true })
    .click();
  await page.keyboard.press("Escape");
  const highlights = source
    .locator("..")
    .locator("[data-chat-annotation-highlights]");
  await expect(highlights.locator("path")).toHaveAttribute("d", /^M/);
  for (const width of [1000, 760]) {
    await page.setViewportSize({ width, height: 900 });
    await expect(async () => {
      const geometry = await paragraph.evaluate((element) => {
        const source = element.closest("[data-chat-annotation-source]")!;
        const bounds = source.getBoundingClientRect();
        const path = source.parentElement!.querySelector(
          "[data-chat-annotation-highlights] path",
        )!;
        const strokes = [
          ...path
            .getAttribute("d")!
            .matchAll(/M([\d.-]+),([\d.-]+)h([\d.-]+)v([\d.-]+)h[\d.-]+Z/g),
        ].map((match) => ({
          left: Number(match[1]) + bounds.left,
          top: Number(match[2]) + bounds.top,
          width: Number(match[3]),
          height: Number(match[4]),
        }));
        const walker = document.createTreeWalker(element, NodeFilter.SHOW_TEXT);
        const textRects: DOMRect[] = [];
        while (walker.nextNode()) {
          const node = walker.currentNode;
          if (
            node.parentElement?.closest(".katex-mathml") ||
            !node.textContent?.trim()
          )
            continue;
          const range = document.createRange();
          range.selectNodeContents(node);
          textRects.push(...range.getClientRects());
        }
        return {
          strokes,
          textRects: textRects.map((rect) => ({
            left: rect.left,
            right: rect.right,
            top: rect.top,
            bottom: rect.bottom,
          })),
          lineCount: Math.round(
            element.getBoundingClientRect().height /
              parseFloat(getComputedStyle(element).lineHeight),
          ),
        };
      });
      expect(geometry.strokes.length).toBe(geometry.lineCount);
      for (const rect of geometry.textRects) {
        expect(
          geometry.strokes.some(
            (stroke) =>
              stroke.left <= rect.left + 1 &&
              stroke.left + stroke.width >= rect.right - 1 &&
              stroke.top <= rect.top + 1 &&
              stroke.top + stroke.height >= rect.bottom - 1,
          ),
        ).toBe(true);
      }
      for (const stroke of geometry.strokes) {
        const lineText = geometry.textRects.filter(
          (rect) =>
            rect.top >= stroke.top - 1 &&
            rect.bottom <= stroke.top + stroke.height + 1,
        );
        expect(stroke.left).toBeCloseTo(
          Math.min(...lineText.map((rect) => rect.left)),
          0,
        );
        expect(stroke.left + stroke.width).toBeCloseTo(
          Math.max(...lineText.map((rect) => rect.right)),
          0,
        );
      }
    }).toPass();
  }
  await paragraph.screenshot({
    path: testInfo.outputPath("math-highlight.png"),
  });
});

test("native repeated and cross-node quotations keep their source and renumber after deletion", async ({
  page,
}) => {
  const log = await setupSidebarWorkflowMocks(page, {
    chatAnnotationHistory: true,
    includeThreadRead: true,
  });
  await page.goto(THREAD_URL);
  await expect(sourceBody(page)).toBeVisible();
  await expect(sourceBody(page).locator(".markdown-content")).toBeVisible();

  await selectText(page, sourceBody(page), REPEATED_CHAT_QUOTE);
  const add = page.getByRole("button", { name: "Add to context", exact: true });
  await expect(add).toBeVisible();
  const actionBox = await add.boundingBox();
  await page.mouse.dblclick(
    actionBox!.x + actionBox!.width / 2,
    actionBox!.y + actionBox!.height / 2,
  );
  await expect(
    page.getByRole("button", { name: "1 chat annotation", exact: true }),
  ).toHaveCount(1);
  await page
    .getByRole("button", { name: "Edit chat annotation 1", exact: true })
    .click();
  await expect(page.getByPlaceholder("Add optional comment")).toBeEmpty();
  await expect(
    page.getByRole("button", { name: "Save comment", exact: true }),
  ).toHaveCount(0);
  await page.getByPlaceholder("Ask about the open PDFs...").click();
  await expect(page.getByPlaceholder("Add optional comment")).toHaveCount(0);

  await addAnnotation(page, REPEATED_CHAT_QUOTE, 1);
  await saveComment(page, "Second occurrence comment");
  await addAnnotation(page, CROSS_NODE_CHAT_QUOTE);
  await saveComment(page, "Unicode and Markdown stay paired");
  const thirdMarker = page.getByRole("button", {
    name: "Edit chat annotation 3",
    exact: true,
  });
  const thirdId = await thirdMarker.getAttribute("data-chat-annotation-id");
  const badge = page.getByRole("button", {
    name: "3 chat annotations",
    exact: true,
  });
  await expect(badge).toHaveCount(1);
  await badge.hover();
  const firstEdit = page.getByRole("button", {
    name: "Edit chat annotation 1 comment",
    exact: true,
  });
  await firstEdit.hover();
  await expect(firstEdit).toBeVisible();
  await firstEdit.click();
  await expect(page.getByPlaceholder("Add optional comment")).toBeFocused();
  const firstParagraph = sourceBody(page).locator("p").first();
  await expect(firstParagraph).toBeInViewport();
  await page.keyboard.press("Escape");

  await badge.click();
  await page
    .getByRole("button", { name: "Delete chat annotation 2", exact: true })
    .click();
  await expect(
    page.getByRole("button", { name: "2 chat annotations", exact: true }),
  ).toBeVisible();
  await expect(
    page.getByRole("button", { name: "Edit chat annotation 3", exact: true }),
  ).toHaveCount(0);
  await expect(
    page.getByRole("button", { name: "Edit chat annotation 2", exact: true }),
  ).toHaveAttribute("data-chat-annotation-id", thirdId!);
  await page.keyboard.press("Escape");
  await page
    .getByRole("button", { name: "Edit chat annotation 2", exact: true })
    .click();
  await expect(page.getByPlaceholder("Add optional comment")).toHaveValue(
    "Unicode and Markdown stay paired",
  );
  await page.getByRole("button", { name: "Save comment", exact: true }).click();

  await page.getByRole("button", { name: "Send", exact: true }).click();
  await expect.poll(() => log.startBodies.length).toBe(1);
  const request = log.startBodies[0] as ChatStreamSubmitRequest;
  expect(request.text).toBe("");
  expect(Object.keys(request.chat_annotations![0]!).sort()).toEqual([
    "comment",
    "id",
    "locator",
    "selected_text",
    "source_message_id",
    "source_role",
  ]);
  expect(request.chat_annotations).toMatchObject([
    {
      source_message_id: MESSAGE_ASSISTANT_ID,
      source_role: "assistant",
      selected_text: REPEATED_CHAT_QUOTE,
      comment: null,
    },
    {
      source_message_id: MESSAGE_ASSISTANT_ID,
      source_role: "assistant",
      selected_text: CROSS_NODE_CHAT_QUOTE,
      comment: "Unicode and Markdown stay paired",
    },
  ]);
  expect(request.chat_annotations![0]!.locator.start).toBeLessThan(
    request.chat_annotations![1]!.locator.start,
  );
  await expect(
    page.getByRole("button", { name: /^Edit chat annotation \d+$/ }),
  ).toHaveCount(0);
});

test("unconfirmed buffers survive reload, block send, and clear without resurrecting a saved comment", async ({
  page,
}) => {
  const log = await setupSidebarWorkflowMocks(page, {
    chatAnnotationHistory: true,
    includeThreadRead: true,
  });
  await page.goto(THREAD_URL);
  const composer = page.getByPlaceholder("Ask about the open PDFs...");
  await composer.fill("Persist this next prompt");
  await addAnnotation(page, REPEATED_CHAT_QUOTE, 1);
  const editor = page.getByPlaceholder("Add optional comment");
  const buffer = [
    ...Array.from({ length: 10 }, (_, i) => `Unsaved line ${i + 1}`),
    "x".repeat(400),
  ].join("\n");
  await editor.fill(buffer);
  const dimensions = await editor.evaluate((element) => ({
    clientHeight: element.clientHeight,
    scrollHeight: element.scrollHeight,
    clientWidth: element.clientWidth,
    scrollWidth: element.scrollWidth,
  }));
  expect(dimensions.scrollHeight).toBeGreaterThan(dimensions.clientHeight);
  expect(dimensions.scrollWidth).toBeLessThanOrEqual(
    dimensions.clientWidth + 1,
  );
  await composer.click();
  await expect(editor).toHaveValue(buffer);
  await expect(
    page.getByRole("status").filter({ hasText: SAVE_CUE }),
  ).toBeVisible();
  await page.getByRole("button", { name: "Send", exact: true }).click();
  expect(log.startBodies).toHaveLength(0);

  await page.reload();
  await expect(composer).toHaveValue("Persist this next prompt");
  await expect(editor).toHaveValue(buffer);
  await page.keyboard.press("Escape");
  await expect(editor).toHaveValue(buffer);
  await page.getByRole("button", { name: "Send", exact: true }).click();
  expect(log.startBodies).toHaveLength(0);
  await page.getByRole("button", { name: "Save comment", exact: true }).click();
  await page
    .getByRole("button", { name: "Edit chat annotation 1", exact: true })
    .click();
  await expect(editor).toHaveValue(buffer);
  await editor.fill("");
  await page.keyboard.press("Escape");
  await expect(editor).toHaveCount(0);
  const badge = page.getByRole("button", {
    name: "1 chat annotation",
    exact: true,
  });
  await badge.click();
  await expect(page.getByText("No comment", { exact: true })).toBeVisible();
  await page.keyboard.press("Escape");
  await composer.fill("");
  await page.getByRole("button", { name: "Send", exact: true }).click();
  await expect.poll(() => log.startBodies.length).toBe(1);
  expect(log.startBodies[0]).toMatchObject({
    text: "",
    chat_annotations: [{ selected_text: REPEATED_CHAT_QUOTE, comment: null }],
  });
  await expect(
    page.getByRole("button", { name: "Edit chat annotation 1", exact: true }),
  ).toHaveCount(0);
  await expect(badge).toHaveCount(1);
  await badge.click();
  await expect(page.getByText("Selected text", { exact: true })).toBeVisible();
  await expect(page.getByText("User comment", { exact: true })).toBeVisible();
  await expect(
    page.getByRole("button", { name: /^(Edit|Delete) chat annotation/ }),
  ).toHaveCount(0);

  await page.reload();
  await expect(composer).toHaveValue("");
  await expect(badge).toHaveCount(1);
  await expect(
    page.getByRole("button", { name: "Edit chat annotation 1", exact: true }),
  ).toHaveCount(0);
  await badge.click();
  await expect(page.getByText("No comment", { exact: true })).toBeVisible();
  await expect(
    page.getByRole("button", { name: /^(Edit|Delete) chat annotation/ }),
  ).toHaveCount(0);
});

test("earlier, human, dismissed, and unsettled response selections cannot create draft annotations", async ({
  page,
}) => {
  let releaseResponse!: () => void;
  const responseGate = new Promise<void>((resolve) => {
    releaseResponse = resolve;
  });
  const log = await setupSidebarWorkflowMocks(page, {
    chatAnnotationHistory: true,
    delayedSubmit: { text: "Wait for next response", until: responseGate },
    includeThreadRead: true,
  });
  await page.goto(THREAD_URL);
  const olderBody = page.locator(
    '[data-chat-message-id="44444444-4444-4444-8444-444444444440"] .markdown-content',
  );
  await expect(olderBody).toBeVisible();
  await expect(sourceBody(page).locator(".markdown-content")).toBeVisible();
  const add = page.getByRole("button", { name: "Add to context", exact: true });
  await selectText(page, olderBody, OLD_CHAT_QUOTE);
  await expect(add).toHaveCount(0);
  await selectText(
    page,
    page.getByText("Explain the annotated proof", { exact: true }),
    "Explain the annotated proof",
  );
  await expect(add).toHaveCount(0);
  await selectText(page, sourceBody(page), REPEATED_CHAT_QUOTE, 1);
  await expect(add).toBeVisible();
  const composer = page.getByPlaceholder("Ask about the open PDFs...");
  await composer.click();
  await expect(add).toHaveCount(0);
  await expect(
    page.getByRole("button", { name: /chat annotations?$/ }),
  ).toHaveCount(0);
  await composer.fill("Wait for next response");
  await page.getByRole("button", { name: "Send", exact: true }).click();
  try {
    await expect.poll(() => log.startBodies.length).toBe(1);
    await expect(
      page.getByRole("button", { name: "Stop", exact: true }),
    ).toBeVisible();
    await selectText(
      page,
      page.getByText("Final selectable response text.", { exact: true }),
      "Final selectable response text.",
    );
    await expect(add).toHaveCount(0);
  } finally {
    releaseResponse();
  }
  await expect(
    page.getByText("Streamed answer for Wait for next response", {
      exact: true,
    }),
  ).toBeVisible();
  await expect(page.locator("[data-chat-annotation-eligible]")).toHaveCount(1);
});

test("PDF comments attach during resolution and mixed categories send exact quotations in two badges", async ({
  page,
}) => {
  test.setTimeout(90_000);
  const log = await setupSidebarWorkflowMocks(page, {
    chatAnnotationHistory: true,
    includeThreadRead: true,
    withoutInitialAnchors: true,
  });
  let releaseResolution!: () => void;
  const resolutionGate = new Promise<void>((resolve) => {
    releaseResolution = resolve;
  });
  const resolveRequests: string[] = [];
  for (const [documentId, quote] of [
    [DOC_INDEXED_ID, "FIRST PDF QUOTATION"],
    [DOC_SECOND_ID, "SECOND PDF QUOTATION"],
  ] as const) {
    await page.route(
      `${API_ORIGIN}/api/v1/documents/${documentId}/pdf`,
      async (route) => {
        if (route.request().method() !== "GET") return route.fallback();
        await route.fulfill({
          body: selectionPdfBuffer([{ text: quote, x: 72, y: 640 }]),
          headers: { ...corsHeaders, "content-type": "application/pdf" },
          status: 200,
        });
      },
    );
    await page.route(
      `${API_ORIGIN}/api/v1/documents/${documentId}/selection/resolve`,
      async (route) => {
        if (route.request().method() !== "POST") return route.fallback();
        const body = route.request().postDataJSON() as SelectionResolveRequest;
        resolveRequests.push(documentId);
        if (documentId === DOC_INDEXED_ID) await resolutionGate;
        await fulfillJson(route, {
          document_id: documentId,
          pages: body.pages,
          text: `Resolved context includes ${body.text}`,
        });
      },
    );
  }
  await page.goto(THREAD_URL);
  await page
    .getByRole("button", { name: "Alpha Project", exact: true })
    .click();
  await page.getByText("First thread", { exact: true }).click();
  await page.getByRole("button", { name: "Documents", exact: true }).click();
  const rawQuotes: string[] = [];
  try {
    for (const [index, documentId, title, quote] of [
      [0, DOC_INDEXED_ID, "Indexed Paper", "FIRST PDF QUOTATION"],
      [1, DOC_SECOND_ID, "Second Indexed Paper", "SECOND PDF QUOTATION"],
    ] as const) {
      await openOrActivateProjectDocument(page, documentId, title);
      await expect.poll(() => isPdfPageReady(page)).toBe(true);
      await expect(async () => {
        await dragPdfTextSelection(page, {
          start: { x: 68, y: 132 },
          end: { x: 420, y: 158 },
        });
        expect((await readPdfSelectionProbe(page))?.text).toContain(quote);
      }).toPass({ timeout: 10_000 });
      rawQuotes.push((await readPdfSelectionProbe(page))!.text);
      await page
        .getByRole("button", { name: "Add to context", exact: true })
        .click();
      await expect.poll(() => resolveRequests.length).toBe(index + 1);
      await expect(page.getByPlaceholder("Add optional comment")).toBeFocused();
      await saveComment(page, `PDF comment ${index + 1}`);
      if (index === 0) {
        await expect(
          page.getByRole("button", { name: "1 selection", exact: true }),
        ).toBeVisible();
        releaseResolution();
      }
    }
  } finally {
    releaseResolution();
  }
  await addAnnotation(page, REPEATED_CHAT_QUOTE, 0);
  await saveComment(page, "First chat comment");
  await addAnnotation(page, REPEATED_CHAT_QUOTE, 1);
  await page.keyboard.press("Escape");
  await addAnnotation(page, CROSS_NODE_CHAT_QUOTE);
  await page.keyboard.press("Escape");
  await expect(
    page.getByRole("button", { name: "2 selections", exact: true }),
  ).toHaveCount(1);
  await expect(
    page.getByRole("button", { name: "3 chat annotations", exact: true }),
  ).toHaveCount(1);
  await page.getByRole("button", { name: "2 selections", exact: true }).click();
  await expect(page.getByText("PDF comment 1", { exact: true })).toBeVisible();
  await expect(page.getByText("PDF comment 2", { exact: true })).toBeVisible();
  await page.keyboard.press("Escape");
  await page.getByRole("button", { name: "Send", exact: true }).click();
  await expect.poll(() => log.startBodies.length).toBe(1);
  const request = log.startBodies[0] as ChatStreamSubmitRequest;
  expect(request.text).toBe("");
  expect(request.selections).toMatchObject(
    rawQuotes.map((selected_text, index) => ({
      selected_text,
      text: `Resolved context includes ${selected_text}`,
      comment: `PDF comment ${index + 1}`,
    })),
  );
  expect(request.chat_annotations).toHaveLength(3);
  expect(
    request.chat_annotations!.map(({ selected_text }) => selected_text),
  ).toEqual([REPEATED_CHAT_QUOTE, REPEATED_CHAT_QUOTE, CROSS_NODE_CHAT_QUOTE]);
  expect(request.chat_annotations![1]!.locator.start).toBeGreaterThan(
    request.chat_annotations![0]!.locator.start,
  );
  await page.reload();
  await page.getByRole("button", { name: "2 selections", exact: true }).click();
  await expect(page.getByText(rawQuotes[0]!, { exact: true })).toBeVisible();
  await expect(page.getByText("PDF comment 1", { exact: true })).toBeVisible();
  await expect(
    page.getByRole("button", { name: /^(Edit|Delete) selection/ }),
  ).toHaveCount(0);
  await expect(
    page.getByRole("button", { name: /^Edit chat annotation \d+$/ }),
  ).toHaveCount(0);
});

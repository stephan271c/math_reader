import { expect, test, type Page } from "./fixtures/test";

import type { SelectionResolveRequest } from "../src/lib/api-client/types.gen";
import { selectionPdfBuffer } from "./fixtures/api-factories";
import { API_ORIGIN, corsHeaders, fulfillJson } from "./fixtures/api-core";
import {
  dragPdfTextSelection,
  readPdfSelectionProbe,
} from "./fixtures/pdf-selection-interaction";
import { openOrActivateProjectDocument } from "./fixtures/project-document-navigation";
import {
  DOC_INDEXED_ID,
  PROJECT_ALPHA_ID,
  setupSidebarWorkflowMocks,
  THREAD_FIRST_ID,
} from "./fixtures/sidebar-workflow";
import { REPEATED_CHAT_QUOTE } from "./fixtures/sidebar-workflow/chat-annotations";
import { MESSAGE_ASSISTANT_ID } from "./fixtures/sidebar-workflow/state";
import { selectText } from "./fixtures/text-selection";

const PDF_QUOTE = "FULLSCREEN PDF QUOTATION";
const artifact = {
  id: "aaaaaaaa-aaaa-4aaa-8aaa-000000000001",
  project_id: PROJECT_ALPHA_ID,
  filename: "notes.md",
  title: "Reading notes",
  created_at: "2026-09-11T12:00:00Z",
  updated_at: "2026-09-11T12:00:00Z",
};

async function toggleFullscreen(page: Page, active: boolean) {
  await page.keyboard.press("F11");
  await expect
    .poll(() =>
      page.evaluate(
        () => document.fullscreenElement?.getAttribute("data-testid") ?? null,
      ),
    )
    .toBe(active ? "reader-workspace" : null);
}

async function expectUsableComment(page: Page, fullscreen: boolean) {
  const editor = page.getByRole("dialog", {
    name: "Optional attachment comment",
  });
  await expect(editor).toBeVisible();
  await expect(editor).toBeInViewport({ ratio: 1 });
  await expect
    .poll(() =>
      editor.evaluate((element) => {
        const rect = element.getBoundingClientRect();
        const painted = document.elementFromPoint(
          rect.left + rect.width / 2,
          rect.top + rect.height / 2,
        );
        return {
          fullscreen: document.fullscreenElement?.contains(element) ?? false,
          reachable: painted !== null && element.contains(painted),
        };
      }),
    )
    .toEqual({ fullscreen, reachable: true });
  await expect(page.getByPlaceholder("Add optional comment")).toBeFocused();
}

for (const [source, badge, marker] of [
  ["PDF", "1 selection", "Edit selection 1 comment"],
  ["chat", "1 chat annotation", "Edit chat annotation 1"],
  ["artifact", "1 artifact annotation", "Edit artifact annotation 1"],
] as const) {
  test(`${source} selection comments stay usable across fullscreen changes @compat`, async ({
    page,
  }) => {
    test.setTimeout(60_000);
    await setupSidebarWorkflowMocks(page, {
      chatAnnotationHistory: source === "chat",
      includeThreadRead: true,
      withoutInitialAnchors: true,
    });
    if (source === "PDF") {
      await page.route(
        `${API_ORIGIN}/api/v1/documents/${DOC_INDEXED_ID}/pdf`,
        async (route) => {
          if (route.request().method() === "OPTIONS") {
            await route.fallback();
            return;
          }
          await route.fulfill({
            body: selectionPdfBuffer([{ text: PDF_QUOTE, x: 72, y: 640 }]),
            headers: { ...corsHeaders, "content-type": "application/pdf" },
            status: 200,
          });
        },
      );
      await page.route(
        `${API_ORIGIN}/api/v1/documents/${DOC_INDEXED_ID}/selection/resolve`,
        async (route) => {
          if (route.request().method() === "OPTIONS") {
            await route.fallback();
            return;
          }
          const body = route
            .request()
            .postDataJSON() as SelectionResolveRequest;
          await fulfillJson(route, { document_id: DOC_INDEXED_ID, ...body });
        },
      );
    } else if (source === "artifact") {
      await page.route(
        `${API_ORIGIN}/api/v1/projects/${PROJECT_ALPHA_ID}/artifacts**`,
        async (route) => {
          await fulfillJson(
            route,
            new URL(route.request().url()).pathname.endsWith(`/${artifact.id}`)
              ? {
                  ...artifact,
                  content: "# Notes\n\nArtifact quotation.",
                  citation_parts: [],
                }
              : { items: [artifact], next_cursor: null },
          );
        },
      );
    }
    await page.goto(
      `/?projectId=${PROJECT_ALPHA_ID}&threadId=${THREAD_FIRST_ID}`,
    );
    const workspace = page.getByTestId("reader-workspace");
    await workspace.click({ position: { x: 4, y: 4 } });
    await toggleFullscreen(page, true);

    if (source === "chat") {
      const body = page.locator(
        `[data-chat-annotation-source][data-chat-message-id="${MESSAGE_ASSISTANT_ID}"][data-chat-body-index="0"]`,
      );
      await expect(body.locator(".markdown-content")).toBeVisible();
      await selectText(page, body, REPEATED_CHAT_QUOTE);
    } else {
      await page
        .getByRole("button", { name: "Alpha Project", exact: true })
        .click();
      await page
        .getByRole("button", { name: "First thread", exact: true })
        .click();
      await page
        .getByRole("button", { name: "Documents", exact: true })
        .click();
      if (source === "PDF") {
        await openOrActivateProjectDocument(
          page,
          DOC_INDEXED_ID,
          "Indexed Paper",
        );
        await expect(async () => {
          await dragPdfTextSelection(page, {
            start: { x: 68, y: 132 },
            end: { x: 420, y: 158 },
          });
          expect((await readPdfSelectionProbe(page))?.text).toContain(
            PDF_QUOTE,
          );
        }).toPass({ timeout: 10_000 });
      } else {
        await page
          .getByRole("button", { name: "Open Reading notes", exact: true })
          .click();
        const body = page
          .getByTestId("artifact-viewer")
          .locator("[data-chat-annotation-source]");
        await expect(body.locator(".markdown-content")).toBeVisible();
        await selectText(page, body, "Artifact quotation");
      }
    }
    await page
      .getByRole("button", { name: "Add to context", exact: true })
      .click();
    await expectUsableComment(page, true);
    const field = page.getByPlaceholder("Add optional comment");
    const comment = `${source} comment\nkeeps its unfinished text`;
    await field.fill(comment);

    await toggleFullscreen(page, false);
    await expectUsableComment(page, false);
    await expect(field).toHaveValue(comment);
    await toggleFullscreen(page, true);
    await expectUsableComment(page, true);
    await expect(field).toHaveValue(comment);

    await page
      .getByRole("button", { name: "Save comment", exact: true })
      .click();
    await expect(field).toHaveCount(0);
    await page.getByRole("button", { name: marker, exact: true }).click();
    await expectUsableComment(page, true);
    await expect(field).toHaveValue(comment);
    await page
      .getByRole("button", { name: "Delete attachment", exact: true })
      .click();
    await expect(field).toHaveCount(0);
    await expect(
      page.getByRole("button", { name: badge, exact: true }),
    ).toHaveCount(0);
  });
}

import { expect, test } from "./fixtures/test";
import { API_ORIGIN, fulfillJson } from "./fixtures/api-core";
import {
  DOC_INDEXED_ID,
  PROJECT_ALPHA_ID,
  setupSidebarWorkflowMocks,
  THREAD_FIRST_ID,
} from "./fixtures/sidebar-workflow";

test("read-line previews render saved Markdown in and out of fullscreen", async ({
  page,
}) => {
  await setupSidebarWorkflowMocks(page);
  const snippet = `**Adjoints** are unique: $F \\cong G$.\n\n${"Full cited passage. ".repeat(80)}\n\nFinal cited line.`;
  await page.route(
    `${API_ORIGIN}/api/v1/chat/threads/${THREAD_FIRST_ID}/messages**`,
    async (route) => {
      await fulfillJson(route, {
        canonical_revision: 2,
        has_more: false,
        next_cursor: null,
        messages: [
          {
            id: "44444444-4444-4444-8444-444444444442",
            role: "ai",
            parts: [
              ...[3150, 1246].map((startLine) => ({
                type: "data-read-file-result",
                id: `read-${startLine}`,
                data: {
                  document_title: "Basic Category Theory",
                  show_document_label: true,
                  requested_start_line: startLine,
                  effective_limit: 60,
                  start_line: startLine,
                  end_line: startLine + 59,
                  total_lines: 4000,
                  preview: "**Historical preview** also renders $X$.",
                  source: {
                    citationId: `${DOC_INDEXED_ID}:read:${startLine}-${startLine + 59}`,
                    documentId: DOC_INDEXED_ID,
                    title: "Basic Category Theory",
                    startLine,
                    endLine: startLine + 59,
                    regions: [
                      {
                        page_index: 0,
                        rect: { x0: 72, y0: 80, x1: 320, y1: 104 },
                      },
                    ],
                    ...(startLine === 3150 ? { snippet } : {}),
                  },
                },
              })),
              {
                type: "text",
                id: "answer-text",
                state: "done",
                text: `See [source:${DOC_INDEXED_ID}:read:3150-3209] and [source:${DOC_INDEXED_ID}:read:1246-1305].`,
              },
            ],
          },
        ],
      });
    },
  );
  await page.goto(
    `/?projectId=${PROJECT_ALPHA_ID}&threadId=${THREAD_FIRST_ID}`,
  );
  const marker = page.getByRole("button", {
    name: "Basic Category Theory: lines 3150–3209",
    exact: true,
  });
  const historicalMarker = page.getByRole("button", {
    name: "Basic Category Theory: lines 1246–1305",
    exact: true,
  });
  const preview = page.locator('[data-slot="popover-content"][role="tooltip"]');
  await expect(marker).toBeVisible();

  for (const fullscreen of [false, true, false]) {
    if (
      fullscreen ||
      (await page.evaluate(() => !!document.fullscreenElement))
    ) {
      await page.keyboard.press("F11");
    }
    await expect
      .poll(() => page.evaluate(() => !!document.fullscreenElement))
      .toBe(fullscreen);
    await marker.hover();
    await expect(preview.locator("strong")).toHaveText("Adjoints");
    await expect(preview.locator(".katex")).toBeVisible();
    await expect(preview).toContainText("Final cited line.");
    await expect(preview).not.toContainText("Historical preview");
    await expect
      .poll(() =>
        preview.evaluate((element) => {
          const rect = element.getBoundingClientRect();
          const painted = document.elementFromPoint(
            rect.left + rect.width / 2,
            rect.top + rect.height / 2,
          );
          return {
            fullscreen: document.fullscreenElement?.contains(element) ?? false,
            painted: painted !== null && element.contains(painted),
          };
        }),
      )
      .toEqual({ fullscreen, painted: true });
    await page.mouse.move(0, 0);
    await expect(preview).toHaveCount(0);
    await historicalMarker.hover();
    await expect(preview.locator("strong")).toHaveText("Historical preview");
    await expect(preview.locator(".katex")).toBeVisible();
    await page.mouse.move(0, 0);
    await expect(preview).toHaveCount(0);
  }
});

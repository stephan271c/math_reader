import { expect, test } from "./fixtures/test";
import { selectionPdfBuffer } from "./fixtures/api-factories";
import {
  dragPdfTextSelection,
  readPdfSelectionProbe,
} from "./fixtures/pdf-selection-interaction";
import { openOrActivateProjectDocument } from "./fixtures/project-document-navigation";
import { API_ORIGIN, corsHeaders } from "./fixtures/api-core";
import {
  DOC_INDEXED_ID,
  PROJECT_ALPHA_ID,
  setupSidebarWorkflowMocks,
  THREAD_FIRST_ID,
} from "./fixtures/sidebar-workflow";

test("a user highlight is restored after reload @real-pdf", async ({
  page,
}) => {
  await setupSidebarWorkflowMocks(page);
  await page.route(
    `${API_ORIGIN}/api/v1/documents/${DOC_INDEXED_ID}/pdf`,
    async (route) => {
      await route.fulfill({
        body: selectionPdfBuffer([
          { text: "PERSISTED PDF HIGHLIGHT", x: 72, y: 640 },
        ]),
        headers: { ...corsHeaders, "content-type": "application/pdf" },
        status: 200,
      });
    },
  );
  await page.goto(
    `/?projectId=${PROJECT_ALPHA_ID}&threadId=${THREAD_FIRST_ID}`,
  );
  await page
    .getByRole("button", { exact: true, name: "Alpha Project" })
    .click();
  await page.getByText("First thread", { exact: true }).click();
  await page.getByRole("button", { name: "Documents" }).click();
  await openOrActivateProjectDocument(page, DOC_INDEXED_ID, "Indexed Paper");

  await expect(async () => {
    await dragPdfTextSelection(page, {
      end: { x: 420, y: 158 },
      start: { x: 68, y: 132 },
    });
    expect((await readPdfSelectionProbe(page))?.text ?? "").toContain(
      "PERSISTED PDF HIGHLIGHT",
    );
  }).toPass({ timeout: 10_000 });
  const selection = await readPdfSelectionProbe(page);
  if (!selection) throw new Error("The real PDF selection did not settle.");
  const saved = page.waitForResponse(
    (response) =>
      response.request().method() === "PUT" &&
      new URL(response.url()).pathname.endsWith(
        `/documents/${DOC_INDEXED_ID}/annotations`,
      ),
  );
  await page.getByRole("button", { exact: true, name: "Highlight" }).click();
  expect((await saved).status()).toBe(204);

  await page.reload();
  await page
    .getByRole("button", { exact: true, name: "Alpha Project" })
    .click();
  await page.getByText("First thread", { exact: true }).click();
  await page.getByRole("button", { name: "Documents" }).click();
  const restored = page.waitForResponse(
    (response) =>
      response.request().method() === "GET" &&
      new URL(response.url()).pathname.endsWith(
        `/documents/${DOC_INDEXED_ID}/annotations`,
      ) &&
      response.status() === 200,
  );
  await openOrActivateProjectDocument(page, DOC_INDEXED_ID, "Indexed Paper");
  await restored;
  await expect
    .poll(() =>
      page
        .locator("embedpdf-container")
        .evaluate((container, expectedBounds) => {
          const elements: Element[] = [];
          const visit = (root: ParentNode) => {
            root.querySelectorAll("*").forEach((element) => {
              elements.push(element);
              if (element.shadowRoot) visit(element.shadowRoot);
            });
          };
          visit(container.shadowRoot ?? container);
          return elements.filter((element) => {
            const bounds = element.getBoundingClientRect();
            const style = getComputedStyle(element);
            return (
              element.closest('[data-no-interaction="true"]') !== null &&
              style.backgroundColor !== "rgba(0, 0, 0, 0)" &&
              style.pointerEvents === "auto" &&
              bounds.left < expectedBounds.x + expectedBounds.width &&
              bounds.right > expectedBounds.x &&
              bounds.top < expectedBounds.y + expectedBounds.height &&
              bounds.bottom > expectedBounds.y
            );
          }).length;
        }, selection.box),
    )
    .toBe(1);
});

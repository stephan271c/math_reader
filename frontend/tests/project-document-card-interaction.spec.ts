import { expect, test } from "./fixtures/test";
import { seedExtractionSettings } from "./fixtures/browser-support";
import {
  closeProjectDocument,
  expectProjectDocumentActive,
  openOrActivateProjectDocument,
  projectDocumentCard,
} from "./fixtures/project-document-navigation";
import {
  DOC_FAILED_ID,
  DOC_INDEXED_ID,
  setupSidebarWorkflowMocks,
} from "./fixtures/sidebar-workflow";

test("compact document rows keep diagnostics and recovery independent of PDF selection", async ({
  page,
}) => {
  test.setTimeout(60_000);
  let failedPdfRequests = 0;
  let retryRequests = 0;
  page.on("request", (request) => {
    const pathname = new URL(request.url()).pathname;
    if (
      request.method() === "GET" &&
      pathname === `/api/v1/documents/${DOC_FAILED_ID}/pdf`
    )
      failedPdfRequests += 1;
    if (
      request.method() === "POST" &&
      pathname === `/api/v1/documents/${DOC_FAILED_ID}/ocr/retry`
    )
      retryRequests += 1;
  });
  await setupSidebarWorkflowMocks(page);
  await seedExtractionSettings(page);
  await page.goto("/");
  await page
    .getByRole("button", { exact: true, name: "Alpha Project" })
    .hover();
  await page.getByLabel("New thread in Alpha Project").click();
  await page.getByRole("button", { name: "Documents" }).click();

  const failedRow = projectDocumentCard(page, "Failed OCR");
  const indexedRow = projectDocumentCard(page, "Indexed Paper");
  const initialBox = await failedRow.boundingBox();
  expect(initialBox).not.toBeNull();
  expect(initialBox!.height).toBeLessThanOrEqual(36);
  expect((await indexedRow.boundingBox())!.height).toBe(initialBox!.height);
  await failedRow
    .getByRole("button", { name: "Processing details for Failed OCR: Issue" })
    .click();
  const details = page.getByRole("dialog", { name: "Failed OCR", exact: true });
  await expect(
    details.getByRole("button", { name: "Retry OCR", exact: true }),
  ).toBeVisible();
  expect(failedPdfRequests).toBe(0);
  expect(retryRequests).toBe(0);
  expect((await failedRow.boundingBox())!.height).toBe(initialBox!.height);
  await page.keyboard.press("Escape");
  await expect(details).not.toBeVisible();
  await expect(
    failedRow.getByRole("button", { name: /Processing details for/ }),
  ).toBeFocused();

  await openOrActivateProjectDocument(page, DOC_FAILED_ID, "Failed OCR");
  expect(failedPdfRequests).toBe(1);
  await openOrActivateProjectDocument(page, DOC_INDEXED_ID, "Indexed Paper");
  await failedRow
    .getByRole("button", { name: /Processing details for/ })
    .click();
  await details.getByRole("button", { name: "Retry OCR", exact: true }).click();
  await expect.poll(() => retryRequests).toBe(1);
  await expect(
    details.getByRole("button", { name: "Retry OCR", exact: true }),
  ).not.toBeVisible();
  await expect(details.getByText("OCR pending", { exact: true })).toBeVisible();
  await expect(page.getByTestId("workspace-probe")).toHaveAttribute(
    "data-active-document-id",
    DOC_INDEXED_ID,
  );
  expect((await failedRow.boundingBox())!.height).toBe(initialBox!.height);
  expect(failedPdfRequests).toBe(1);
  await details
    .getByRole("button", { name: "Close processing details" })
    .click();

  await failedRow
    .getByRole("button", { name: "Activate Failed OCR", exact: true })
    .click();
  await expectProjectDocumentActive(page, DOC_FAILED_ID, "Failed OCR");
  await closeProjectDocument(page, "Failed OCR");
  await expect(page.getByTestId("workspace-probe")).toHaveAttribute(
    "data-active-document-id",
    DOC_INDEXED_ID,
  );
  await expect(
    failedRow.getByRole("button", { name: "Open Failed OCR", exact: true }),
  ).toBeVisible();
  expect(failedPdfRequests).toBe(1);
  expect(retryRequests).toBe(1);

  await indexedRow
    .getByRole("button", { name: "Document actions for Indexed Paper" })
    .click();
  await page
    .getByRole("menuitem", { name: "Processing details", exact: true })
    .click();
  await expect(
    page
      .getByRole("dialog", { name: "Indexed Paper", exact: true })
      .getByText("Ready", { exact: true }),
  ).toBeVisible();
  await page.keyboard.press("Escape");
  await expect(
    indexedRow.getByRole("button", {
      name: "Document actions for Indexed Paper",
    }),
  ).toBeFocused();
});

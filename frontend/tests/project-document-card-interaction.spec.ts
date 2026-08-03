import { expect, test } from "./fixtures/test";

import { seedExtractionSettings } from "./fixtures/browser-support";
import {
  expectProjectDocumentActive,
  openOrActivateProjectDocument,
  projectDocumentCard,
} from "./fixtures/project-document-navigation";
import {
  DOC_FAILED_ID,
  DOC_INDEXED_ID,
  setupSidebarWorkflowMocks,
} from "./fixtures/sidebar-workflow";

test("retry-row whitespace opens the card while Retry and Close stay independent", async ({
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
    ) {
      failedPdfRequests += 1;
    }
    if (
      request.method() === "POST" &&
      pathname === `/api/v1/documents/${DOC_FAILED_ID}/ocr/retry`
    ) {
      retryRequests += 1;
    }
  });

  await setupSidebarWorkflowMocks(page);
  await seedExtractionSettings(page);
  await page.goto("/");
  const alphaProject = page.getByRole("button", {
    exact: true,
    name: "Alpha Project",
  });
  await alphaProject.hover();
  await page.getByLabel("New thread in Alpha Project").click();
  await page.getByRole("button", { name: "Documents" }).click();

  const failedCard = projectDocumentCard(page, "Failed OCR");
  const retryButton = failedCard.getByRole("button", {
    exact: true,
    name: "Retry OCR",
  });
  const [cardBox, retryBox] = await Promise.all([
    failedCard.boundingBox(),
    retryButton.boundingBox(),
  ]);
  expect(cardBox).not.toBeNull();
  expect(retryBox).not.toBeNull();
  if (!cardBox || !retryBox) {
    throw new Error("Expected the retryable document card to have layout.");
  }

  const whitespacePoint = {
    x: cardBox.x + cardBox.width - 12,
    y: retryBox.y + retryBox.height / 2,
  };
  expect(whitespacePoint.x).toBeGreaterThan(retryBox.x + retryBox.width);
  await page.mouse.click(whitespacePoint.x, whitespacePoint.y);

  await expectProjectDocumentActive(page, DOC_FAILED_ID, "Failed OCR");
  expect(failedPdfRequests).toBe(1);
  expect(retryRequests).toBe(0);

  await openOrActivateProjectDocument(page, DOC_INDEXED_ID, "Indexed Paper");
  await retryButton.click();
  await expect.poll(() => retryRequests).toBe(1);
  await expect(retryButton).not.toBeVisible();
  await expect(
    failedCard.getByText("OCR pending", { exact: true }),
  ).toBeVisible();
  await expect(page.getByTestId("workspace-probe")).toHaveAttribute(
    "data-active-document-id",
    DOC_INDEXED_ID,
  );
  expect(failedPdfRequests).toBe(1);

  await failedCard
    .getByRole("button", { exact: true, name: "Activate Failed OCR" })
    .click();
  await expectProjectDocumentActive(page, DOC_FAILED_ID, "Failed OCR");
  expect(failedPdfRequests).toBe(1);
  expect(retryRequests).toBe(1);

  await failedCard
    .getByRole("button", { exact: true, name: "Close Failed OCR" })
    .click();
  await expect(page.getByTestId("workspace-probe")).toHaveAttribute(
    "data-active-document-id",
    DOC_INDEXED_ID,
  );
  await expect(page.getByTestId("workspace-probe")).toHaveAttribute(
    "data-open-document-ids",
    DOC_INDEXED_ID,
  );
  await expect(
    failedCard.getByRole("button", {
      exact: true,
      name: "Open Failed OCR",
    }),
  ).toBeVisible();
  expect(failedPdfRequests).toBe(1);
  expect(retryRequests).toBe(1);

  await expect(
    page.getByRole("button", { exact: true, name: "Activate Indexed Paper" }),
  ).toHaveAttribute("aria-current", "true");
  await expect(retryButton).not.toBeVisible();
});

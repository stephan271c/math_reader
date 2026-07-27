import { expect, test } from "./fixtures/test";

import { clickEmbedPdfShadowButton } from "./fixtures/browser-support";

import {
  setupSidebarWorkflowMocks,
  THREAD_FIRST_ID,
} from "./fixtures/sidebar-workflow";

test("pdf chat anchors render, select their thread, and move with PDF zoom", async ({
  page,
}) => {
  await setupSidebarWorkflowMocks(page);

  const pdfium = await page.request.get("/embedpdf/pdfium.wasm");
  expect(pdfium.ok()).toBe(true);
  expect((await pdfium.body()).byteLength).toBeGreaterThan(4_000_000);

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

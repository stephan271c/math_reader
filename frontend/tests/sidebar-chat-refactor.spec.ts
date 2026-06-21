import { expect, test } from "@playwright/test";

import {
  clickEmbedPdfShadowButton,
  EXTRACTION_SETTINGS,
  installClipboardProbe,
  seedExtractionSettings,
} from "./fixtures/browser-support";
import {
  DOC_FAILED_ID,
  DOC_INDEXED_ID,
  DOC_STATEMENT_FAILED_ID,
  PROJECT_ALPHA_ID,
  PROJECT_BETA_ID,
  samplePdfBase64,
  setupSidebarWorkflowMocks,
  THREAD_FIRST_ID,
} from "./fixtures/sidebar-workflow";

test("sidebar composition workflows use the mocked backend correctly", async ({
  page,
}) => {
  const log = await setupSidebarWorkflowMocks(page);
  await seedExtractionSettings(page);

  await page.goto("/");

  await expect(page.getByRole("heading", { name: "Threads" })).toBeVisible();
  await expect(page.getByText("First thread preview")).toBeVisible();

  await page.getByText("First thread preview").click();
  await expect(page).toHaveURL(new RegExp(`threadId=${THREAD_FIRST_ID}`));
  await expect(page.getByText("What does Lemma 1 say?")).toBeVisible();

  await page
    .getByRole("button", { name: "Delete thread First thread preview" })
    .click();
  await expect(page.getByRole("dialog")).toContainText("Delete thread?");
  await page.getByRole("button", { name: "Delete" }).click();
  await expect(
    page.getByRole("button", { name: "Delete thread First thread preview" }),
  ).toBeHidden();
  await expect(page.getByRole("dialog")).toBeHidden();
  await expect(page).not.toHaveURL(new RegExp(`threadId=${THREAD_FIRST_ID}`));

  await page.getByRole("button", { name: "Projects" }).click();
  await expect(
    page.getByRole("heading", { name: "Documents", exact: true }),
  ).toBeVisible();
  await expect(page.getByText("Indexed Paper", { exact: true })).toBeVisible();

  await page
    .getByRole("button", { name: "Rename project Alpha Project" })
    .click();
  await page.getByLabel("Current Project").fill("Renamed Project");
  await page.keyboard.press("Enter");
  await expect(
    page.getByRole("button", { name: "Rename project Renamed Project" }),
  ).toBeVisible();

  await page
    .getByRole("button", { name: "Rename project Renamed Project" })
    .click();
  await page.getByLabel("Current Project").fill("Blur Saved Project");
  await page.getByRole("heading", { name: "Documents", exact: true }).click();
  await expect(
    page.getByRole("button", { name: "Rename project Blur Saved Project" }),
  ).toBeVisible();

  await page
    .getByRole("button", { name: "Rename project Blur Saved Project" })
    .click();
  await page.getByLabel("Current Project").fill("Escape Cancel Project");
  await page.keyboard.press("Escape");
  await expect(
    page.getByRole("button", { name: "Rename project Blur Saved Project" }),
  ).toBeVisible();

  await page.getByRole("button", { name: "New project" }).click();
  await page.getByPlaceholder("Project name").fill("Created Project");
  await page.getByRole("button", { name: "Create project" }).click();
  await expect(
    page.getByRole("button", { name: "Rename project Created Project" }),
  ).toBeVisible();

  await page.getByRole("button", { name: "New project" }).click();
  await page.getByPlaceholder("Project name").fill("Temporary Project");
  await page.keyboard.press("Escape");
  await expect(page.getByPlaceholder("Project name")).toBeHidden();

  await page.getByLabel("Switch project").selectOption(PROJECT_BETA_ID);
  await expect(
    page.getByText("No documents are linked to this project yet."),
  ).toBeVisible();
  await page.getByLabel("Switch project").selectOption(PROJECT_ALPHA_ID);
  await expect(page.getByText("Failed OCR")).toBeVisible();

  const indexedCard = page
    .getByText("Indexed Paper", { exact: true })
    .locator("xpath=ancestor::div[contains(@class, 'rounded-2xl')][1]");
  const secondCard = page
    .getByText("Second Indexed Paper", { exact: true })
    .locator("xpath=ancestor::div[contains(@class, 'rounded-2xl')][1]");

  await indexedCard.getByRole("button", { name: "Open" }).click();
  await expect(indexedCard.getByRole("button", { name: "Active" })).toBeVisible(
    {
      timeout: 15000,
    },
  );
  await secondCard.getByRole("button", { name: "Open" }).click();
  await expect(secondCard.getByRole("button", { name: "Active" })).toBeVisible({
    timeout: 15000,
  });
  await expect(
    indexedCard.getByRole("button", { name: "Activate" }),
  ).toBeVisible();
  await indexedCard.getByRole("button", { name: "Activate" }).click();
  await expect(
    indexedCard.getByRole("button", { name: "Active" }),
  ).toBeVisible();
  await indexedCard
    .getByRole("button", { name: "Close Indexed Paper" })
    .click();
  await expect(indexedCard.getByRole("button", { name: "Open" })).toBeVisible();

  const projectScope = page
    .getByRole("complementary")
    .filter({ hasText: "Project Scope" });
  const uploadedDocumentTitle = "Explicit Upload Title";

  await projectScope
    .locator('input[type="file"]')
    .setInputFiles({
      buffer: Buffer.from(samplePdfBase64, "base64"),
      mimeType: "application/pdf",
      name: "local-upload.pdf",
    });
  const titleDialog = page.getByRole("dialog", { name: "Document title" });
  await expect(titleDialog).toBeVisible();
  await expect(titleDialog.getByLabel("Title")).toHaveValue("local-upload");
  await titleDialog.getByLabel("Title").fill(uploadedDocumentTitle);
  await titleDialog.getByRole("button", { name: "Upload" }).click();

  await expect.poll(() => log.uploadedTitles).toEqual([uploadedDocumentTitle]);
  await expect(
    projectScope.getByText(uploadedDocumentTitle, { exact: true }).first(),
  ).toBeVisible();

  await page.getByRole("button", { name: "Retry OCR" }).click();
  await page.getByRole("button", { name: "Resume extraction" }).click();
  await page.getByRole("button", { name: "Restart extraction" }).click();

  await expect.poll(() => log.retryOcrDocumentIds).toEqual([DOC_FAILED_ID]);
  await expect
    .poll(() => log.resumeRequests)
    .toEqual([
      `${DOC_STATEMENT_FAILED_ID}?`,
      `${DOC_STATEMENT_FAILED_ID}?force_refresh=true`,
    ]);
  await expect
    .poll(() => log.resumeBodies)
    .toEqual([
      {
        api_key: EXTRACTION_SETTINGS.extractionApiKey,
        base_url: EXTRACTION_SETTINGS.extractionBaseUrl,
        chunk_limit: EXTRACTION_SETTINGS.extractionChunkLimit,
        model: EXTRACTION_SETTINGS.extractionModel,
        provider: EXTRACTION_SETTINGS.extractionProvider,
      },
      {
        api_key: EXTRACTION_SETTINGS.extractionApiKey,
        base_url: EXTRACTION_SETTINGS.extractionBaseUrl,
        chunk_limit: EXTRACTION_SETTINGS.extractionChunkLimit,
        model: EXTRACTION_SETTINGS.extractionModel,
        provider: EXTRACTION_SETTINGS.extractionProvider,
      },
    ]);
});

test("local upload retry reuses the explicit title", async ({ page }) => {
  const log = await setupSidebarWorkflowMocks(page, {
    uploadFailuresRemaining: 1,
  });
  await seedExtractionSettings(page);

  await page.goto("/");
  await page.getByRole("button", { name: "Projects" }).click();

  const projectScope = page
    .getByRole("complementary")
    .filter({ hasText: "Project Scope" });
  const uploadedDocumentTitle = "Retry Explicit Title";

  await expect(
    projectScope.getByRole("button", { name: "Upload PDF" }),
  ).toBeEnabled();
  await projectScope
    .locator('input[type="file"]')
    .setInputFiles({
      buffer: Buffer.from(samplePdfBase64, "base64"),
      mimeType: "application/pdf",
      name: "local-upload.pdf",
    });
  const titleDialog = page.getByRole("dialog", { name: "Document title" });
  await expect(titleDialog).toBeVisible();
  await titleDialog.getByLabel("Title").fill(uploadedDocumentTitle);
  await titleDialog.getByRole("button", { name: "Upload" }).click();

  await expect.poll(() => log.uploadedTitles).toEqual([uploadedDocumentTitle]);
  await expect(projectScope.getByText("local only")).toBeVisible();

  await projectScope.getByRole("button", { name: "Retry upload" }).click();

  await expect
    .poll(() => log.uploadedTitles)
    .toEqual([uploadedDocumentTitle, uploadedDocumentTitle]);
  expect(log.uploadedTitles).not.toContain("local-upload.pdf");
});

test("chat composition workflows preserve send, cancel, edit, rerun, toggles, and citation clicks", async ({
  page,
}) => {
  const log = await setupSidebarWorkflowMocks(page);

  await page.goto(`/?threadId=${THREAD_FIRST_ID}`);

  await expect(page.getByText("What does Lemma 1 say?")).toBeVisible();
  await expect(page.getByText("Existing answer cites")).toBeVisible();

  await page.getByLabel("Hide Steps").click();
  await expect(page).toHaveURL(/hideToolCalls=true/);
  await page.getByLabel("Show Reasoning").click();
  await expect(page).toHaveURL(/showReasoning=true/);

  await page.getByRole("button", { name: "Projects" }).click();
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

  await page.waitForFunction(
    () => typeof window.__mathReaderSetPendingSelection === "function",
  );
  await page.evaluate((documentId) => {
    window.__mathReaderSetPendingSelection?.({
      document_id: documentId,
      document_title: "Indexed Paper",
      pages: [
        {
          page_index: 0,
          rects: [{ x0: 1, x1: 2, y0: 3, y1: 4 }],
        },
      ],
      text: "Selected theorem text",
    });
  }, DOC_INDEXED_ID);
  await expect(page.getByText("Pending selection")).toBeVisible();
  await expect(page.getByText("Selected theorem text")).toBeVisible();
  await page.getByRole("button", { name: "Clear" }).click();
  await expect(page.getByText("Pending selection")).toBeHidden();

  await page.getByText("What does Lemma 1 say?").hover();
  await page.getByRole("button", { name: "Edit" }).click();
  await page.locator("textarea").first().fill("Edited browser question");
  await page.getByRole("button", { name: "Submit edit" }).click();
  await expect(page.getByText("Edited browser question")).toBeVisible();
  await expect.poll(() => log.editBodies.length).toBe(1);

  await page.getByText("Edited answer").hover();
  await page.getByRole("button", { name: "Refresh" }).click();
  await expect(page.getByText("Regenerated answer")).toBeVisible();
  await expect.poll(() => log.rerunBodies.length).toBe(1);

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
  await expect.poll(() => log.streamBodies.length).toBe(1);

  await page
    .getByPlaceholder("Ask about the open PDFs...")
    .fill("Slow question");
  await page.keyboard.press("Enter");
  await expect(page.getByRole("button", { name: "Cancel" })).toBeVisible();
  await page.getByRole("button", { name: "Cancel" }).click();
  await expect(page.getByRole("button", { name: "Send" })).toBeVisible();
});

test("markdown rendering lazy-loads highlighted code while preserving math and copy actions", async ({
  page,
}) => {
  await installClipboardProbe(page);
  await setupSidebarWorkflowMocks(page);

  await page.goto("/");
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

test("pdf chat anchors render, track viewport changes, and select their thread", async ({
  page,
}) => {
  await setupSidebarWorkflowMocks(page);

  await page.goto("/");
  await page.getByRole("button", { name: "Projects" }).click();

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
  const beforeResize = await anchor.boundingBox();
  expect(beforeResize).not.toBeNull();

  await page.setViewportSize({ width: 1280, height: 760 });
  await expect(anchor).toBeVisible();
  const afterResize = await anchor.boundingBox();
  expect(afterResize).not.toBeNull();

  await anchor.click();
  await expect(page).toHaveURL(new RegExp(`threadId=${THREAD_FIRST_ID}`));

  await clickEmbedPdfShadowButton(page, "Zoom Menu");
  await clickEmbedPdfShadowButton(page, "Zoom In");
  await expect
    .poll(async () => {
      const box = await anchor.boundingBox();
      return box && afterResize
        ? Math.abs(box.x - afterResize.x) + Math.abs(box.y - afterResize.y)
        : 0;
    })
    .toBeGreaterThan(8);
});

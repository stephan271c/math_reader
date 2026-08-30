import { expect, test } from "./fixtures/test";

import { installClipboardProbe } from "./fixtures/browser-support";

import {
  PROJECT_ALPHA_ID,
  setupSidebarWorkflowMocks,
  THREAD_FIRST_ID,
} from "./fixtures/sidebar-workflow";

test("markdown rendering lazy-loads highlighted code while preserving math and copy actions", async ({
  page,
}) => {
  await installClipboardProbe(page);
  await setupSidebarWorkflowMocks(page, { includeThreadRead: true });

  await page.goto(
    `/?projectId=${PROJECT_ALPHA_ID}&threadId=${THREAD_FIRST_ID}`,
  );
  await expect(page.getByText("What does Lemma 1 say?")).toBeVisible();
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

  const displayMath = page.locator(".katex-display").first();
  await expect(displayMath.locator(":scope > .katex")).toBeVisible();
  const verticalMathClearance = await displayMath.evaluate((element) => {
    const math = element.querySelector<HTMLElement>(":scope > .katex");
    if (!math) throw new Error("Expected KaTeX display content");
    const containerRect = element.getBoundingClientRect();
    const mathRect = math.getBoundingClientRect();
    return {
      above: mathRect.top - containerRect.top,
      below: containerRect.bottom - mathRect.bottom,
    };
  });
  expect(verticalMathClearance.above).toBeGreaterThan(2);
  expect(verticalMathClearance.below).toBeGreaterThan(2);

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

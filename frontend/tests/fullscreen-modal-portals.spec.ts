import { expect, test, type Page } from "@playwright/test";

import { seedExtractionSettings } from "./fixtures/browser-support";
import { setupFullscreenModalMocks } from "./fixtures/fullscreen-modal";

async function enterWorkspaceFullscreen(page: Page) {
  const workspace = page.getByTestId("reader-workspace");
  await expect(workspace).toBeVisible();

  await workspace.click({ position: { x: 4, y: 4 } });
  await page.keyboard.press("F11");
  await expect
    .poll(() =>
      page.evaluate(
        () => document.fullscreenElement?.getAttribute("data-testid") ?? null,
      ),
    )
    .toBe("reader-workspace");
}

async function expectActiveDialogInsideFullscreen(
  page: Page,
  expectedText: string,
) {
  const dialog = page.getByRole("dialog");
  await expect(dialog).toContainText(expectedText);
  await expect(dialog).toBeVisible();
  await expect
    .poll(() =>
      page.evaluate(() => {
        const fullscreenElement = document.fullscreenElement;
        const dialogElement = document.querySelector('[role="dialog"]');
        return Boolean(
          fullscreenElement &&
          dialogElement &&
          fullscreenElement.contains(dialogElement),
        );
      }),
    )
    .toBe(true);
}

test("fullscreen workspace keeps shared modal portals visible", async ({
  page,
}) => {
  await setupFullscreenModalMocks(page);
  await seedExtractionSettings(page);

  await page.goto("/");
  await expect(page.getByRole("heading", { name: "Projects" })).toBeVisible();
  await page
    .getByRole("button", { name: "Alpha Project", exact: true })
    .click();
  await page.getByText("First thread preview").click();
  await expect(page.getByRole("heading", { name: "Alpha Project" })).toBeVisible();

  await enterWorkspaceFullscreen(page);

  await page
    .getByRole("button", { name: "Delete thread First thread preview" })
    .click();
  await expectActiveDialogInsideFullscreen(page, "Delete thread?");
  await page.getByRole("button", { name: "Cancel" }).click();
  await expect(page.getByRole("dialog")).toBeHidden();

  await page.getByLabel("Back to projects").click();
  await expect(page.getByRole("heading", { name: "Projects" })).toBeVisible();
  await page.getByTitle("Settings").click();
  await expectActiveDialogInsideFullscreen(page, "Configuration");
  await page.getByRole("button", { name: "Close" }).click();
  await expect(page.getByRole("dialog")).toBeHidden();

  await page.evaluate(() =>
    document.fullscreenElement ? document.exitFullscreen() : Promise.resolve(),
  );
});

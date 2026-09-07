import { expect, test, type Page } from "./fixtures/test";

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

async function expectActiveMenuInsideFullscreen(page: Page) {
  const menu = page.getByRole("menu");
  await expect(menu).toContainText("Rename");
  await expect(menu).toContainText("Delete");
  await expect(menu).toBeVisible();
  await expect
    .poll(() =>
      page.evaluate(() => {
        const fullscreenElement = document.fullscreenElement;
        const menuElement = document.querySelector('[role="menu"]');
        return Boolean(
          fullscreenElement &&
          menuElement &&
          fullscreenElement.contains(menuElement),
        );
      }),
    )
    .toBe(true);
  return menu;
}

test("fullscreen workspace keeps shared modal portals visible @compat", async ({
  page,
}) => {
  await setupFullscreenModalMocks(page);
  await seedExtractionSettings(page);

  await page.goto("/");
  await expect(page.getByRole("heading", { name: "Projects" })).toBeVisible();
  await page
    .getByRole("button", { name: "Alpha Project", exact: true })
    .click();
  await page.getByText("First thread").click();
  await expect(
    page.getByRole("heading", { name: "Alpha Project" }),
  ).toBeVisible();

  await enterWorkspaceFullscreen(page);

  await page
    .getByRole("button", { name: "Thread actions for First thread" })
    .click();
  const threadMenu = await expectActiveMenuInsideFullscreen(page);
  await threadMenu
    .getByRole("menuitem", { name: "Delete", exact: true })
    .click();
  await expectActiveDialogInsideFullscreen(page, "Delete thread?");
  await page.getByRole("button", { name: "Cancel" }).click();
  await expect(page.getByRole("dialog")).toBeHidden();

  await page.getByLabel("Back to projects").click();
  await expect(page.getByRole("heading", { name: "Projects" })).toBeVisible();
  await page.getByTitle("Settings").click();
  await expectActiveDialogInsideFullscreen(page, "Configuration");
  await page.getByRole("tab", { name: "OCR service" }).click();
  await expect(page.getByRole("dialog")).toContainText("Active provider");
  const closeSettings = page.getByRole("button", {
    name: "Close",
    exact: true,
  });
  await closeSettings.focus();
  await closeSettings.press("Enter");
  await expect(page.getByRole("dialog")).toBeHidden();
  await expect(page.getByTitle("Settings")).toBeFocused();

  await page.getByRole("button", { name: "Beta Project", exact: true }).hover();
  await page.getByLabel("Project actions for Beta Project").click();
  const projectMenu = await expectActiveMenuInsideFullscreen(page);
  await projectMenu
    .getByRole("menuitem", { name: "Delete", exact: true })
    .click();
  await expectActiveDialogInsideFullscreen(page, "Delete project?");
  await page.getByRole("button", { name: "Cancel" }).click();
  await expect(page.getByRole("dialog")).toBeHidden();

  await page.evaluate(() =>
    document.fullscreenElement ? document.exitFullscreen() : Promise.resolve(),
  );
  await expect
    .poll(() => page.evaluate(() => document.fullscreenElement === null))
    .toBe(true);
  await page.getByTitle("Settings").click();
  await expect(page.getByRole("dialog")).toBeVisible();
  await page.keyboard.press("Escape");
  await expect(page.getByRole("dialog")).toBeHidden();
  await expect(page.getByTitle("Settings")).toBeFocused();
});

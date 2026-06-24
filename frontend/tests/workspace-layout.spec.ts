import { expect, test, type Page } from "@playwright/test";

import { setupSidebarWorkflowMocks } from "./fixtures/sidebar-workflow";

async function workspaceGridColumns(page: Page) {
  return page.getByTestId("reader-workspace").evaluate((element) => {
    return window.getComputedStyle(element).gridTemplateColumns;
  });
}

async function expectWorkspaceFullscreen(page: Page, fullscreen: boolean) {
  await expect
    .poll(() =>
      page.evaluate(
        () => document.fullscreenElement?.getAttribute("data-testid") ?? null,
      ),
    )
    .toBe(fullscreen ? "reader-workspace" : null);
}

test("workspace layout controls resize, collapse, fullscreen, and mobile sheets", async ({
  page,
}) => {
  const runtimeErrors: string[] = [];
  page.on("pageerror", (error) => runtimeErrors.push(error.message));

  await setupSidebarWorkflowMocks(page);
  await page.setViewportSize({ width: 1280, height: 760 });

  await page.goto("/");
  await expect(page.getByRole("heading", { name: "Threads" })).toBeVisible();
  await expect(page.getByTestId("reader-workspace")).toBeVisible();

  const initialColumns = await workspaceGridColumns(page);
  const navigationResizeHandle = page.getByRole("separator", {
    name: "Resize navigation panel",
  });
  await expect(navigationResizeHandle).toBeVisible();
  await navigationResizeHandle.focus();
  await page.keyboard.press("ArrowRight");
  await expect.poll(() => workspaceGridColumns(page)).not.toBe(initialColumns);

  const keyboardResizedColumns = await workspaceGridColumns(page);
  const navigationResizeBox = await navigationResizeHandle.boundingBox();
  expect(navigationResizeBox).not.toBeNull();
  await page.mouse.move(
    navigationResizeBox!.x + navigationResizeBox!.width / 2,
    navigationResizeBox!.y + navigationResizeBox!.height / 2,
  );
  await page.mouse.down();
  await page.mouse.move(
    navigationResizeBox!.x + navigationResizeBox!.width / 2 + 48,
    navigationResizeBox!.y + navigationResizeBox!.height / 2,
  );
  await page.mouse.up();
  await expect
    .poll(() => workspaceGridColumns(page))
    .not.toBe(keyboardResizedColumns);

  const chatResizeHandle = page.getByRole("separator", {
    name: "Resize chat panel",
  });
  const beforeChatResizeColumns = await workspaceGridColumns(page);
  await chatResizeHandle.focus();
  await page.keyboard.press("ArrowRight");
  await expect
    .poll(() => workspaceGridColumns(page))
    .not.toBe(beforeChatResizeColumns);

  await page
    .getByRole("button", { name: "Collapse navigation panel" })
    .click();
  await expect(
    page.getByRole("button", { name: "Open navigation panel" }),
  ).toBeVisible();
  await expect.poll(() => workspaceGridColumns(page)).toMatch(/^48px /);

  await page.getByRole("button", { name: "Open navigation panel" }).click();
  await expect(
    page.getByRole("button", { name: "Collapse navigation panel" }),
  ).toBeVisible();

  const workspace = page.getByTestId("reader-workspace");
  await workspace.click({ position: { x: 4, y: 4 } });
  await page.keyboard.press("F11");
  await expectWorkspaceFullscreen(page, true);
  await page.keyboard.press("F11");
  await expectWorkspaceFullscreen(page, false);

  await page.setViewportSize({ width: 390, height: 844 });
  await page.getByRole("button", { name: "Open navigation panel" }).click();
  await expect(page.getByRole("dialog", { name: "Navigation" })).toBeVisible();
  await page.getByRole("button", { name: "Close" }).click();
  await expect(page.getByRole("dialog", { name: "Navigation" })).toBeHidden();

  await page.getByRole("button", { name: "Open chat panel" }).click();
  await expect(page.getByRole("dialog", { name: "Chat" })).toBeVisible();
  const switchIds = await page
    .locator('[role="switch"]')
    .evaluateAll((switches) => switches.map((item) => item.id));
  expect(switchIds.every(Boolean)).toBe(true);
  expect(new Set(switchIds).size).toBe(switchIds.length);
  await page.getByRole("button", { name: "Close" }).click();
  await expect(page.getByRole("dialog", { name: "Chat" })).toBeHidden();
  expect(
    runtimeErrors.some((message) =>
      message.includes("Maximum update depth exceeded"),
    ),
  ).toBe(false);
});

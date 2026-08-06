import { expect, test, type Locator, type Page } from "./fixtures/test";

import { setupSidebarWorkflowMocks } from "./fixtures/sidebar-workflow";

async function workspaceGridColumns(page: Page) {
  return page.getByTestId("reader-workspace").evaluate((element) => {
    return window.getComputedStyle(element).gridTemplateColumns;
  });
}

async function requiredBoundingBox(locator: Locator) {
  const box = await locator.boundingBox();
  expect(box).not.toBeNull();
  return box!;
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

test("workspace layout controls resize, collapse, and fullscreen", async ({
  page,
}) => {
  await setupSidebarWorkflowMocks(page);
  await page.setViewportSize({ width: 1280, height: 760 });

  await page.goto("/");
  await expect(page.getByRole("heading", { name: "Projects" })).toBeVisible();
  await expect(page.getByTestId("reader-workspace")).toBeVisible();

  const composerFooter = page
    .getByPlaceholder("Ask about the open PDFs...")
    .locator("xpath=ancestor::form/parent::*");
  const composerFooterPresentation = () =>
    composerFooter.evaluate((element) => {
      const styles = window.getComputedStyle(element);
      return {
        backdropFilter: styles.backdropFilter,
        background: styles.backgroundColor,
      };
    });
  const absentFooterLayer = {
    backdropFilter: "none",
    background: "rgba(0, 0, 0, 0)",
  };
  await expect.poll(composerFooterPresentation).toEqual(absentFooterLayer);
  await page.getByRole("button", { name: "Switch to dark mode" }).click();
  await expect(page.locator("html")).toHaveClass(/dark/);
  await expect.poll(composerFooterPresentation).toEqual(absentFooterLayer);
  await page.getByRole("button", { name: "Switch to light mode" }).click();

  const headerActionBoxes = await Promise.all([
    requiredBoundingBox(page.getByTitle("Settings")),
    requiredBoundingBox(page.getByRole("button", { name: "New project" })),
    requiredBoundingBox(
      page.getByRole("button", { name: "Collapse navigation panel" }),
    ),
  ]);
  expect(headerActionBoxes.map((box) => box.width)).toEqual([36, 36, 36]);
  const headerActionCenters = headerActionBoxes.map(
    (box) => box.y + box.height / 2,
  );
  expect(
    Math.max(...headerActionCenters) - Math.min(...headerActionCenters),
  ).toBeLessThanOrEqual(1);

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

  await page.getByRole("button", { name: "Collapse navigation panel" }).click();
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

  const switchIds = await page
    .locator('[role="switch"]')
    .evaluateAll((switches) => switches.map((item) => item.id));
  expect(switchIds.every(Boolean)).toBe(true);
  expect(new Set(switchIds).size).toBe(switchIds.length);
});

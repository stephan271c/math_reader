import { expect, test, type Locator, type Page } from "./fixtures/test";

import {
  PROJECT_ALPHA_ID,
  setupSidebarWorkflowMocks,
  THREAD_FIRST_ID,
} from "./fixtures/sidebar-workflow";
import { openSelectedProjectDetail } from "./fixtures/workspace-persistence/projects-documents";

async function toggleFullscreen(page: Page, active: boolean) {
  await page.keyboard.press("F11");
  await expect
    .poll(() =>
      page.evaluate(
        () => document.fullscreenElement?.getAttribute("data-testid") ?? null,
      ),
    )
    .toBe(active ? "reader-workspace" : null);
}

async function expectPainted(overlay: Locator, fullscreen: boolean) {
  await expect(overlay).toBeVisible();
  await expect(overlay).toBeInViewport({ ratio: 1 });
  await expect
    .poll(() =>
      overlay.evaluate((element) => {
        const rect = element.getBoundingClientRect();
        const painted = document.elementFromPoint(
          rect.left + rect.width / 2,
          rect.top + rect.height / 2,
        );
        return {
          fullscreen: document.fullscreenElement?.contains(element) ?? false,
          painted: painted !== null && element.contains(painted),
        };
      }),
    )
    .toEqual({ fullscreen, painted: true });
}

test("tooltips display inside fullscreen and reopen after fullscreen changes @compat", async ({
  page,
}) => {
  await setupSidebarWorkflowMocks(page, { includeThreadRead: true });
  await page.goto(
    `/?projectId=${PROJECT_ALPHA_ID}&threadId=${THREAD_FIRST_ID}`,
  );
  const trigger = page.getByRole("button", {
    name: "Copy content",
    exact: true,
  });
  const tooltip = page.locator('[data-slot="tooltip-content"]');
  await trigger.focus();
  await expect(tooltip).toContainText("Copy content");
  await expectPainted(tooltip, false);

  await toggleFullscreen(page, true);
  await expectPainted(tooltip, true);
  await toggleFullscreen(page, false);
  // Fullscreen exit can scroll the page, which normally dismisses tooltips.
  await page.getByPlaceholder("Ask about the open PDFs...").focus();
  await trigger.focus();
  await expectPainted(tooltip, false);
  await page.getByPlaceholder("Ask about the open PDFs...").focus();
  await expect(tooltip).toHaveCount(0);

  await toggleFullscreen(page, true);
  await trigger.hover();
  await expectPainted(tooltip, true);
  await page.getByPlaceholder("Ask about the open PDFs...").click();
  await expect(tooltip).toHaveCount(0);
});

for (const initiallyFullscreen of [false, true]) {
  test(`toasts created ${initiallyFullscreen ? "in fullscreen" : "before fullscreen"} survive transitions and remain dismissible @compat`, async ({
    page,
  }) => {
    await setupSidebarWorkflowMocks(page);
    await page.goto("/");
    await page
      .getByRole("button", { name: "Alpha Project", exact: true })
      .click();
    await page
      .getByRole("button", { name: "First thread", exact: true })
      .click();
    if (initiallyFullscreen) await toggleFullscreen(page, true);
    await page
      .getByRole("button", { name: "Thread actions for First thread" })
      .click();
    await page.getByRole("menuitem", { name: "Delete", exact: true }).click();
    await page
      .getByRole("dialog", { name: "Delete thread?" })
      .getByRole("button", { name: "Delete", exact: true })
      .click();

    const toast = page
      .locator("[data-sonner-toast]")
      .filter({ hasText: "Thread deleted" });
    await expectPainted(toast, initiallyFullscreen);
    // The normal notification shortcut pauses expiry while we inspect it.
    await page.keyboard.press("Alt+t");
    await expect(page.locator("[data-sonner-toaster]")).toBeFocused();
    for (const active of initiallyFullscreen
      ? [false, true]
      : [true, false, true]) {
      await toggleFullscreen(page, active);
      await expectPainted(toast, active);
    }

    // Changing projects replaces the workspace. Global notifications must
    // survive that replacement, including the browser's fullscreen exit.
    await openSelectedProjectDetail(page, "Beta Project");
    await expect
      .poll(() => page.evaluate(() => document.fullscreenElement === null))
      .toBe(true);
    await expectPainted(toast, false);
    await toggleFullscreen(page, true);
    await expectPainted(toast, true);

    const box = await toast.boundingBox();
    if (!box) throw new Error("The notification must have browser geometry.");
    await page.mouse.move(box.x + 20, box.y + box.height / 2);
    await page.mouse.down();
    await page.mouse.move(box.x + box.width - 20, box.y + box.height / 2, {
      steps: 8,
    });
    await page.mouse.up();
    await expect(toast).toHaveCount(0);
  });
}

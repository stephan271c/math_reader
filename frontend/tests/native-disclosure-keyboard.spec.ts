import { expect, test } from "./fixtures/test";
import {
  PROJECT_ALPHA_ID,
  setupSidebarWorkflowMocks,
  THREAD_FIRST_ID,
} from "./fixtures/sidebar-workflow";

test("completed disclosure supports native keyboard activation @compat", async ({
  page,
}) => {
  await setupSidebarWorkflowMocks(page, { completedDisclosure: true });
  await page.goto(
    `/?projectId=${PROJECT_ALPHA_ID}&threadId=${THREAD_FIRST_ID}`,
  );
  await page
    .getByRole("button", { name: "Alpha Project", exact: true })
    .click();
  await page.getByText("First thread", { exact: true }).click();

  const activitySummary = page
    .locator("summary")
    .filter({ hasText: "Work details" });
  const activity = activitySummary.locator("..");
  await expect(activity).toHaveJSProperty("open", false);
  await activitySummary.focus();
  await page.keyboard.press("Enter");
  await expect(activity).toHaveJSProperty("open", true);

  const details = page.getByRole("status", {
    name: "Seeded documents: Completed",
  });
  const summary = details.locator("summary");
  await expect(summary).toHaveCount(1);
  await expect(details).toHaveJSProperty("open", false);

  await summary.focus();
  await expect(summary).toBeFocused();
  await page.keyboard.press("Enter");
  await expect(details).toHaveJSProperty("open", true);
  await page.keyboard.press("Enter");
  await expect(details).toHaveJSProperty("open", false);
  await expect(summary).toBeFocused();
  await page.keyboard.press("Space");
  await expect(details).toHaveJSProperty("open", true);
  await page.keyboard.press("Space");
  await expect(details).toHaveJSProperty("open", false);
  await expect(summary).toBeFocused();

  await activitySummary.focus();
  await page.keyboard.press("Enter");
  await expect(activity).toHaveJSProperty("open", false);
  await expect(activitySummary).toBeFocused();
});

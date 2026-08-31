import { expect, test } from "./fixtures/test";

import {
  PROJECT_ALPHA_ID,
  setupSidebarWorkflowMocks,
  THREAD_FIRST_ID,
  THREAD_SECOND_ID,
} from "./fixtures/sidebar-workflow";

test("chat search opens from both navigation surfaces and selects results", async ({
  page,
}) => {
  const log = await setupSidebarWorkflowMocks(page);
  await page.goto("/");

  const globalTrigger = page.getByRole("button", { name: "Search chats" });
  await globalTrigger.click();
  const globalDialog = page.getByRole("dialog", { name: "Search chats" });
  const globalInput = globalDialog.getByRole("combobox", {
    name: "Search chats",
  });
  await expect(globalInput).toBeFocused();
  await expect(globalInput).toHaveAttribute("placeholder", "Search all chats…");
  await expect(globalDialog.getByText("First thread")).toBeVisible();
  await expect(globalDialog.getByText("Alpha Project").first()).toBeVisible();
  await expect
    .poll(() => log.searchRequests)
    .toContainEqual({
      projectId: null,
      query: "",
    });

  await globalInput.press("Escape");
  await expect(globalDialog).toBeHidden();
  await expect(globalTrigger).toBeFocused();

  await globalTrigger.click();
  await globalDialog.getByRole("option", { name: /First thread/ }).click();
  await expect(page).toHaveURL(new RegExp(`threadId=${THREAD_FIRST_ID}`));
  await expect(
    page.getByRole("heading", { name: "Alpha Project" }),
  ).toBeVisible();

  const scopedTrigger = page.getByRole("button", { name: "Search chats" });
  await scopedTrigger.click();
  const scopedDialog = page.getByRole("dialog", { name: "Search chats" });
  const scopedInput = scopedDialog.getByRole("combobox", {
    name: "Search chats",
  });
  await expect(scopedInput).toHaveAttribute(
    "placeholder",
    "Search chats in Alpha Project…",
  );
  await scopedInput.fill("Second");
  await expect(
    scopedDialog.getByRole("option", { name: /Second thread/ }),
  ).toBeVisible();
  await expect
    .poll(() => log.searchRequests)
    .toContainEqual({
      projectId: PROJECT_ALPHA_ID,
      query: "Second",
    });
  await scopedInput.press("Enter");
  await expect(scopedDialog).toBeHidden();
  await expect(page).toHaveURL(new RegExp(`threadId=${THREAD_SECOND_ID}`));
});

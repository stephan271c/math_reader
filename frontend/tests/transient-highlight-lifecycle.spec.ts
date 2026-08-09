import { expect, test } from "./fixtures/test";
import { readTransientHighlightCount } from "./fixtures/pdf-selection-interaction";
import {
  lemmaCitation,
  openTransientHighlightFixture,
} from "./fixtures/transient-highlight";
import { THREAD_FIRST_ID, THREAD_SECOND_ID } from "./fixtures/sidebar-workflow";

test("citation highlights follow the selected chat @real-pdf", async ({
  page,
}) => {
  await openTransientHighlightFixture(page);

  await lemmaCitation(page).click();
  await expect(lemmaCitation(page)).toHaveAttribute("aria-pressed", "true");
  await expect.poll(() => readTransientHighlightCount(page)).toBe(1);

  await page.getByRole("button", { name: "New chat" }).click();
  await expect(page).not.toHaveURL(/threadId=/);
  await expect.poll(() => readTransientHighlightCount(page)).toBe(0);

  await page.getByText("First thread", { exact: true }).click();
  await expect(page).toHaveURL(new RegExp(`threadId=${THREAD_FIRST_ID}`));
  await lemmaCitation(page).click();
  await expect.poll(() => readTransientHighlightCount(page)).toBe(1);

  await page.getByText("Second thread", { exact: true }).click();
  await expect(page).toHaveURL(new RegExp(`threadId=${THREAD_SECOND_ID}`));
  await expect.poll(() => readTransientHighlightCount(page)).toBe(0);
});

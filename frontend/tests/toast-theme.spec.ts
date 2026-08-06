import { expect, test, type Locator, type Page } from "./fixtures/test";
import { setupSidebarWorkflowMocks } from "./fixtures/sidebar-workflow";

type ToastPresentation = {
  background: string;
  border: string;
  color: string;
  display: string;
  description: string;
  padding: string;
  styledBySonner: string | null;
};

async function readToastPresentation(
  toast: Locator,
): Promise<ToastPresentation> {
  return toast.evaluate((element) => {
    const description =
      element.querySelector<HTMLElement>("[data-description]");
    if (!description) throw new Error("Toast description is unavailable.");
    const styles = getComputedStyle(element);
    return {
      background: styles.backgroundColor,
      border: styles.borderColor,
      color: styles.color,
      display: styles.display,
      description: getComputedStyle(description).color,
      padding: styles.padding,
      styledBySonner: element.getAttribute("data-styled"),
    };
  });
}

async function deleteFirstThread(page: Page) {
  await page
    .getByRole("button", { exact: true, name: "Alpha Project" })
    .click();
  await page.getByText("First thread", { exact: true }).click();
  await page
    .getByRole("button", { name: "Thread actions for First thread" })
    .click();
  await page.getByRole("menuitem", { exact: true, name: "Delete" }).click();
  await page
    .getByRole("dialog", { name: "Delete thread?" })
    .getByRole("button", { name: "Delete" })
    .click();
}

test("toast surfaces contrast with both application themes", async ({
  page,
}) => {
  await setupSidebarWorkflowMocks(page);
  await page.goto("/");
  await deleteFirstThread(page);

  const toast = page.locator("[data-sonner-toast]").filter({
    hasText: "Thread deleted",
  });
  await expect(toast).toBeVisible();
  await expect
    .poll(() => readToastPresentation(toast))
    .toEqual({
      background: "rgb(16, 42, 70)",
      border: "rgb(59, 87, 120)",
      color: "rgb(248, 250, 252)",
      display: "flex",
      description: "rgb(201, 216, 232)",
      padding: "16px",
      styledBySonner: "false",
    });

  await page.getByRole("button", { name: "Switch to dark mode" }).click();
  await expect(page.locator("html")).toHaveClass(/dark/);
  await expect
    .poll(() => readToastPresentation(toast))
    .toEqual({
      background: "rgb(126, 166, 212)",
      border: "rgb(168, 196, 226)",
      color: "rgb(9, 22, 36)",
      display: "flex",
      description: "rgb(23, 50, 82)",
      padding: "16px",
      styledBySonner: "false",
    });
});

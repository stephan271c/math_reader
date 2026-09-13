import { expect, test } from "./fixtures/test";
import { seedExtractionSettings } from "./fixtures/browser-support";
import {
  DOC_INDEXED_ID,
  PROJECT_ALPHA_ID,
  PROJECT_BETA_ID,
  setupSidebarWorkflowMocks,
  THREAD_FIRST_ID,
} from "./fixtures/sidebar-workflow";

test("inactive project actions preserve the active route", async ({ page }) => {
  await setupSidebarWorkflowMocks(page);
  await page.goto(
    `/?projectId=${PROJECT_ALPHA_ID}&threadId=${THREAD_FIRST_ID}`,
  );

  await page.getByLabel("Project actions for Beta Project").click();
  await page.getByRole("menuitem", { name: "Rename" }).click();
  const renameInput = page.getByLabel("Rename project Beta Project");
  await renameInput.fill("Beta Project Renamed");
  await renameInput.press("Enter");
  await expect(
    page.getByRole("button", { name: "Beta Project Renamed", exact: true }),
  ).toBeVisible();

  await page.getByLabel("Project actions for Beta Project Renamed").click();
  await page.getByRole("menuitem", { name: "Delete" }).click();
  await page.getByRole("button", { name: "Delete" }).click();
  await expect(
    page.getByRole("button", { name: "Beta Project Renamed", exact: true }),
  ).toBeHidden();
  await expect(page).toHaveURL(new RegExp(`projectId=${PROJECT_ALPHA_ID}`));
  await expect(page).toHaveURL(new RegExp(`threadId=${THREAD_FIRST_ID}`));
});

test("deleting the active project clears stale workspace URL state", async ({
  page,
}) => {
  await setupSidebarWorkflowMocks(page);
  await page.goto(
    `/?projectId=${PROJECT_ALPHA_ID}&threadId=${THREAD_FIRST_ID}&documentIds=${DOC_INDEXED_ID}`,
  );

  await page.getByLabel("Project actions for Alpha Project").click();
  await page.getByRole("menuitem", { name: "Delete" }).click();
  await page.getByRole("button", { name: "Delete" }).click();
  await expect(
    page.getByRole("button", { name: "Alpha Project", exact: true }),
  ).toBeHidden();
  await expect(
    page.getByRole("button", { name: "Beta Project", exact: true }),
  ).toBeVisible();
  await expect(page).toHaveURL(new RegExp(`projectId=${PROJECT_BETA_ID}`));
  await expect(page).not.toHaveURL(/threadId=|documentIds=/);
});

test("project-scoped new chat creates visible canonical history", async ({
  page,
}) => {
  const log = await setupSidebarWorkflowMocks(page);
  await page.goto("/");
  await page.getByRole("button", { name: "Beta Project", exact: true }).hover();
  await page.getByLabel("New thread in Beta Project").click();
  await page
    .getByPlaceholder("Ask about the open PDFs...")
    .fill("Beta detail question");
  await page.keyboard.press("Enter");

  await expect(
    page.getByRole("paragraph").filter({ hasText: /^Beta detail question$/ }),
  ).toBeVisible();
  await expect(
    page.getByText("Streamed answer for Beta detail question"),
  ).toBeVisible();
  await expect.poll(() => log.threadCreateBodies.length).toBe(1);
  const createdThreadId = log.threadCreateBodies[0]?.threadId;
  expect(createdThreadId).toBeTruthy();
  await expect(page).toHaveURL(new RegExp(`threadId=${createdThreadId}`));
  await expect(
    page.getByRole("button", {
      name: "Thread actions for Beta detail question",
    }),
  ).toBeVisible();
});

test("the empty project switcher exits create mode", async ({ page }) => {
  await setupSidebarWorkflowMocks(page, { emptyProjects: true });
  await seedExtractionSettings(page);
  await page.goto("/");
  await page.getByPlaceholder("Project name").fill("First Project");
  await page.getByRole("button", { name: "Create project" }).click();
  await expect(
    page.getByRole("button", { name: "First Project", exact: true }),
  ).toBeVisible();
  await expect(page.getByPlaceholder("Project name")).toBeHidden();
});

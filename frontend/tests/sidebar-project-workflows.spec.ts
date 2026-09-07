import { expect, test, type Page } from "./fixtures/test";

import {
  PROJECT_ALPHA_ID,
  setupSidebarWorkflowMocks,
  THREAD_FIRST_ID,
} from "./fixtures/sidebar-workflow";

async function expectRightPanelIsChat(page: Page) {
  const chatPanel = page.locator("aside").last();
  await expect(
    chatPanel.getByRole("heading", { name: "Agent Chat" }),
  ).toBeVisible();
  await expect(chatPanel.getByText("Research Chat")).toHaveCount(0);
  await expect(
    chatPanel.getByPlaceholder("Ask about the open PDFs..."),
  ).toBeVisible();
}

async function effectiveOpacity(locator: ReturnType<Page["locator"]>) {
  return locator.evaluate((element) => {
    let opacity = 1;
    let current: Element | null = element;
    while (current) {
      opacity *= Number.parseFloat(getComputedStyle(current).opacity || "1");
      current = current.parentElement;
    }
    return opacity;
  });
}

test("project folders expand, paginate, collapse, and reveal row actions on hover or focus", async ({
  page,
}) => {
  const log = await setupSidebarWorkflowMocks(page);
  await page.setViewportSize({ width: 1280, height: 760 });

  await page.goto("/");

  const alphaProject = page.getByRole("button", {
    exact: true,
    name: "Alpha Project",
  });
  const newThreadButton = page.getByLabel("New thread in Alpha Project");
  const projectActionsButton = page.getByLabel(
    "Project actions for Alpha Project",
  );

  await expect(page.getByRole("heading", { name: "Projects" })).toBeVisible();
  await expect(alphaProject).toHaveAttribute("aria-expanded", "false");
  await expect(newThreadButton).toBeEnabled();
  await expect(projectActionsButton).toBeEnabled();
  await page.mouse.move(1240, 720);
  await expect.poll(() => effectiveOpacity(newThreadButton)).toBeLessThan(0.05);
  await expect
    .poll(() => effectiveOpacity(projectActionsButton))
    .toBeLessThan(0.05);
  await expect(page.getByText("First thread")).toBeHidden();

  await alphaProject.hover();
  await expect
    .poll(() => effectiveOpacity(newThreadButton))
    .toBeGreaterThan(0.9);
  await expect
    .poll(() => effectiveOpacity(projectActionsButton))
    .toBeGreaterThan(0.9);

  await page.mouse.move(1240, 720);
  await alphaProject.focus();
  await expect
    .poll(() => effectiveOpacity(newThreadButton))
    .toBeGreaterThan(0.9);
  await page.keyboard.press("Tab");
  await expect(newThreadButton).toBeFocused();
  await page.keyboard.press("Tab");
  await expect(projectActionsButton).toBeFocused();

  await projectActionsButton.focus();
  await page.keyboard.press("ArrowDown");
  await expect(page.getByRole("menu")).toBeVisible();
  await expect(page.getByRole("menuitem", { name: "Rename" })).toBeVisible();
  await page.keyboard.press("Escape");
  await expect(page.getByRole("menu")).toBeHidden();

  await newThreadButton.focus();
  await expect(newThreadButton).toBeFocused();

  await alphaProject.click();
  await expect(alphaProject).toHaveAttribute("aria-expanded", "true");
  await expect(page.getByText("First thread")).toBeVisible();
  await expect(page.getByText("Second thread")).toBeVisible();
  await expect(page.getByText("Alpha extra thread 5")).toBeVisible();
  await expect(page.getByText("Alpha extra thread 6")).toBeHidden();
  await expect
    .poll(() =>
      log.threadListRequests.filter(
        (request) => request.projectId === PROJECT_ALPHA_ID,
      ),
    )
    .toContainEqual({ limit: 6, offset: 0, projectId: PROJECT_ALPHA_ID });

  await page.getByRole("button", { name: "Show more" }).click();
  await expect(page.getByText("Alpha extra thread 15")).toBeVisible();
  await expect(page.getByText("Alpha extra thread 16")).toBeHidden();
  await expect
    .poll(() =>
      log.threadListRequests.filter(
        (request) => request.projectId === PROJECT_ALPHA_ID,
      ),
    )
    .toContainEqual({ limit: 11, offset: 5, projectId: PROJECT_ALPHA_ID });

  await alphaProject.click();
  await expect(alphaProject).toHaveAttribute("aria-expanded", "false");
  await expect(page.getByText("First thread")).toBeHidden();
});

test("selected project history loads fifty rows and appends the remaining history on scroll", async ({
  page,
}) => {
  const log = await setupSidebarWorkflowMocks(page);
  await page.setViewportSize({ width: 1280, height: 760 });

  await page.goto("/");

  const alphaProject = page.getByRole("button", {
    exact: true,
    name: "Alpha Project",
  });
  await expect(page.getByRole("heading", { name: "Projects" })).toBeVisible();
  await alphaProject.hover();
  await page.getByLabel("New thread in Alpha Project").click();

  await expect(
    page.getByRole("heading", { name: "Alpha Project" }),
  ).toBeVisible();
  await expect(page.getByText("Alpha extra thread 50")).toBeVisible();
  await expect(page.getByText("Alpha extra thread 51")).toBeHidden();
  await expect
    .poll(() =>
      log.threadListRequests.filter(
        (request) => request.projectId === PROJECT_ALPHA_ID,
      ),
    )
    .toContainEqual({ limit: 51, offset: 0, projectId: PROJECT_ALPHA_ID });

  const historyScroller = page.getByTestId("selected-project-thread-history");
  const firstThread = historyScroller.getByRole("button", {
    name: "First thread",
    exact: true,
  });
  const secondThread = historyScroller.getByRole("button", {
    name: "Second thread",
    exact: true,
  });
  const secondThreadActions = historyScroller.getByRole("button", {
    name: "Thread actions for Second thread",
  });

  await expect
    .poll(() =>
      firstThread.evaluate(
        (element) => element.parentElement?.getBoundingClientRect().height,
      ),
    )
    .toBe(32);
  await expect
    .poll(async () => {
      const [firstTop, secondTop] = await Promise.all([
        firstThread.evaluate(
          (element) => element.parentElement?.getBoundingClientRect().top,
        ),
        secondThread.evaluate(
          (element) => element.parentElement?.getBoundingClientRect().top,
        ),
      ]);
      return firstTop === undefined || secondTop === undefined
        ? undefined
        : secondTop - firstTop;
    })
    .toBe(32);

  await firstThread.click();
  await expect(page).toHaveURL(new RegExp(`threadId=${THREAD_FIRST_ID}`));
  await page.mouse.move(1240, 720);
  await expect
    .poll(() => effectiveOpacity(secondThreadActions))
    .toBeLessThan(0.05);
  await secondThread.hover();
  await expect
    .poll(() => effectiveOpacity(secondThreadActions))
    .toBeGreaterThan(0.9);

  await page.mouse.move(1240, 720);
  await secondThreadActions.focus();
  await expect(secondThreadActions).toBeFocused();
  await expect
    .poll(() => effectiveOpacity(secondThreadActions))
    .toBeGreaterThan(0.9);
  await page.keyboard.press("ArrowDown");
  const threadMenu = page.getByRole("menu");
  await expect(threadMenu).toBeVisible();
  await expect
    .poll(() => effectiveOpacity(secondThreadActions))
    .toBeGreaterThan(0.9);
  await expect
    .poll(() =>
      threadMenu.evaluate((element) =>
        Boolean(element.closest('[data-testid="reader-workspace"]')),
      ),
    )
    .toBe(true);
  await threadMenu
    .getByRole("menuitem", { name: "Rename", exact: true })
    .click();
  const renameInput = page.getByLabel("Rename thread Second thread");
  await expect(renameInput).toBeFocused();
  await expect(page).toHaveURL(new RegExp(`threadId=${THREAD_FIRST_ID}`));
  await expect(firstThread).toHaveAttribute("aria-current", "page");
  await renameInput.press("Escape");

  await historyScroller.evaluate((element) => {
    element.scrollTop = element.scrollHeight;
  });

  await expect(page.getByText("Alpha extra thread 60")).toBeVisible();
  await expect(page.getByText("Alpha extra thread 61")).toBeVisible();
  await expect(
    page.getByRole("button", { name: "Load more chats", exact: true }),
  ).toHaveCount(0);
  await expect
    .poll(() =>
      log.threadListRequests.filter(
        (request) => request.projectId === PROJECT_ALPHA_ID,
      ),
    )
    .toContainEqual({ limit: 21, offset: 50, projectId: PROJECT_ALPHA_ID });
});

test("selected project detail keeps the right panel as chat across navigation actions", async ({
  page,
}) => {
  await setupSidebarWorkflowMocks(page);

  await page.goto("/");
  await expectRightPanelIsChat(page);

  await page
    .getByRole("button", { name: "Alpha Project", exact: true })
    .click();
  await expectRightPanelIsChat(page);

  await page
    .getByRole("button", { name: "Alpha Project", exact: true })
    .hover();
  const newThreadInAlpha = page.getByLabel("New thread in Alpha Project");
  await expect(newThreadInAlpha).toBeEnabled();
  await newThreadInAlpha.click();
  await expect(
    page.getByRole("heading", { name: "Alpha Project" }),
  ).toBeVisible();
  await expect(
    page.getByRole("button", { name: "Chats", exact: true }),
  ).toHaveAttribute("aria-pressed", "false");
  await expect(page.getByText("First thread")).toBeVisible();
  await expectRightPanelIsChat(page);

  await page.getByRole("button", { name: "Documents", exact: true }).click();
  await expect(
    page.getByRole("button", { name: "Documents", exact: true }),
  ).toHaveAttribute("aria-pressed", "true");
  await expect(page.getByRole("button", { name: "Upload PDF" })).toBeVisible();
  await expect(page.getByText("Indexed Paper", { exact: true })).toBeVisible();
  await expectRightPanelIsChat(page);

  await page.getByLabel("Back to projects").click();
  await expect(page.getByRole("heading", { name: "Projects" })).toBeVisible();
  await expect(
    page.getByRole("button", { name: "Alpha Project", exact: true }),
  ).toHaveAttribute("aria-expanded", "true");
  await page.getByText("First thread").click();
  await expect(page).toHaveURL(new RegExp(`threadId=${THREAD_FIRST_ID}`));
  await expect(
    page.getByRole("heading", { name: "Alpha Project" }),
  ).toBeVisible();
  await expect(
    page.getByRole("button", { name: "Chats", exact: true }),
  ).toHaveAttribute("aria-pressed", "true");
  await expect(
    page.getByRole("button", { name: /^First thread/ }),
  ).toHaveAttribute("aria-current", "page");
  await expectRightPanelIsChat(page);

  await page.getByRole("button", { name: "Documents", exact: true }).click();
  await expect(
    page.getByRole("button", { name: "Documents", exact: true }),
  ).toHaveAttribute("aria-pressed", "true");
  await expectRightPanelIsChat(page);
});

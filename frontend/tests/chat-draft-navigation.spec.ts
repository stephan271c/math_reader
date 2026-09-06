import { expect, test } from "./fixtures/test";

import {
  PROJECT_BETA_ID,
  setupSidebarWorkflowMocks,
} from "./fixtures/sidebar-workflow";

test("queued New Chat releases after acknowledgement while A streams offscreen", async ({
  page,
}) => {
  let releaseAStream!: () => void;
  const aStreamGate = new Promise<void>((resolve) => {
    releaseAStream = resolve;
  });
  const log = await setupSidebarWorkflowMocks(page, {
    delayedSubmit: { text: "Draft A", until: aStreamGate },
  });

  let releaseFirstCreate!: () => void;
  const firstCreateGate = new Promise<void>((resolve) => {
    releaseFirstCreate = resolve;
  });
  let createAttempts = 0;
  await page.route("**/api/v1/projects/*/chat/threads", async (route) => {
    if (route.request().method() !== "POST") {
      await route.fallback();
      return;
    }
    createAttempts += 1;
    if (createAttempts === 1) await firstCreateGate;
    await route.fallback();
  });

  await page.goto(`/?projectId=${PROJECT_BETA_ID}`);
  const composer = page.getByPlaceholder("Ask about the open PDFs...");
  await composer.fill("Draft A");
  await page.getByRole("button", { name: "Send" }).click();
  await expect.poll(() => createAttempts).toBe(1);

  await page.getByRole("button", { name: "New chat" }).click();
  await expect.poll(() => log.threadCreateBodies.length).toBe(0);
  await expect.poll(() => log.startBodies.length).toBe(0);
  await expect(composer).toHaveValue("Draft A");

  await page
    .getByRole("button", { name: "Fixture default model", exact: true })
    .click();
  await page.getByRole("option", { name: "Fixture alternate model" }).click();

  releaseFirstCreate();
  await expect.poll(() => log.threadCreateBodies.length).toBe(1);
  await expect.poll(() => log.startBodies.length).toBe(1);
  const canonicalA = log.threadCreateBodies[0]!.threadId;
  expect(log.startBodies[0]).toMatchObject({
    modelRoute: {
      providerSlug: "fixture-provider",
      remoteModelId: "model-selected-during-initialization",
    },
  });
  await expect(page).toHaveURL(new RegExp(`projectId=${PROJECT_BETA_ID}`));
  await expect(page).not.toHaveURL(/threadId=/);
  await expect(composer).toHaveValue("");

  await composer.fill("Draft B");
  await page.getByRole("button", { name: "Send" }).click();
  await expect.poll(() => log.threadCreateBodies.length).toBe(2);
  await expect.poll(() => log.startBodies.length).toBe(2);
  const canonicalB = log.threadCreateBodies[1]!.threadId;
  expect(canonicalB).not.toBe(canonicalA);
  expect(log.threadCreateBodies[1]!.idempotencyKey).not.toBe(
    log.threadCreateBodies[0]!.idempotencyKey,
  );
  expect(log.threadCreateBodies.map(({ projectId }) => projectId)).toEqual([
    PROJECT_BETA_ID,
    PROJECT_BETA_ID,
  ]);
  await expect(
    page.getByText("Streamed answer for Draft B", { exact: true }),
  ).toBeVisible();

  releaseAStream();
  await page.getByLabel("Back to projects").click();
  await page.getByRole("button", { name: "Beta Project", exact: true }).click();
  await page.getByText("Draft A", { exact: true }).click();
  await expect(page).toHaveURL(new RegExp(`threadId=${canonicalA}`));
  await expect
    .poll(() =>
      log.messageRequests.some(({ threadId }) => threadId === canonicalA),
    )
    .toBe(true);
  await expect(
    page.getByText("Streamed answer for Draft A", { exact: true }),
  ).toBeVisible();
});

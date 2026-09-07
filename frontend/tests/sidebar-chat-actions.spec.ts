import { expect, test } from "./fixtures/test";

import { seedExtractionSettings } from "./fixtures/browser-support";
import { API_ORIGIN } from "./fixtures/api-core";
import { openOrActivateProjectDocument } from "./fixtures/project-document-navigation";
import { setupResumableChatLifecycleMocks } from "./fixtures/resumable-chat-lifecycle";

import {
  DOC_INDEXED_ID,
  PROJECT_ALPHA_ID,
  PROJECT_BETA_ID,
  setupSidebarWorkflowMocks,
  THREAD_FIRST_ID,
} from "./fixtures/sidebar-workflow";

test("chat composition workflows preserve commands, edit, regeneration, activity, and citation clicks", async ({
  page,
}) => {
  let releaseSlowResponse!: () => void;
  const slowResponseGate = new Promise<void>((resolve) => {
    releaseSlowResponse = resolve;
  });
  const log = await setupSidebarWorkflowMocks(page, {
    includeThreadRead: true,
    delayedSubmit: { text: "Slow question", until: slowResponseGate },
  });

  await page.goto(
    `/?projectId=${PROJECT_ALPHA_ID}&threadId=${THREAD_FIRST_ID}`,
  );

  await expect(page.getByText("What does Lemma 1 say?")).toBeVisible();
  await expect(page.getByText("Existing answer cites")).toBeVisible();

  const activity = page.locator("details").filter({
    has: page.locator("summary", { hasText: "Worked for 5 s" }),
  });
  await expect(activity.locator("summary").first()).toBeVisible();
  await expect(activity).not.toHaveAttribute("open");
  await activity.locator("summary").first().click();
  const reasoning = activity.locator("details");
  await expect(reasoning.locator("summary")).toHaveText("Thought for 5 s");
  await expect(reasoning).not.toHaveAttribute("open");
  await reasoning.locator("summary").click();
  await expect(
    reasoning.getByText("I checked the statement in the indexed paper."),
  ).toBeVisible();
  await activity.locator("summary").first().click();

  await page
    .getByRole("button", { name: "Alpha Project", exact: true })
    .click();
  await page.getByText("First thread").click();
  await page.getByRole("button", { name: "Documents" }).click();
  await openOrActivateProjectDocument(page, DOC_INDEXED_ID, "Indexed Paper");

  const statementCitationButton = page
    .getByRole("button", { name: "Lemma 1", exact: true })
    .last();
  await expect(statementCitationButton).toHaveText("D1: Lemma 1");
  await statementCitationButton.click();
  await expect(statementCitationButton).toHaveClass(/bg-amber-500/);

  await page.getByText("What does Lemma 1 say?").hover();
  await page.getByRole("button", { name: "Edit" }).click();
  const unchangedEditForm = page
    .getByRole("button", { name: "Submit edit" })
    .locator("xpath=ancestor::form");
  await unchangedEditForm.getByRole("button", { name: "Submit edit" }).click();
  await expect(unchangedEditForm).toHaveCount(0);
  expect(log.editBodies).toHaveLength(0);

  await page.getByText("What does Lemma 1 say?").hover();
  await page.getByRole("button", { name: "Edit" }).click();
  const editForm = page
    .getByRole("button", { name: "Submit edit" })
    .locator("xpath=ancestor::form");
  await editForm.getByRole("textbox").fill("Edited browser question");
  await page.getByRole("button", { name: "Submit edit" }).click();
  await expect(page.getByText("Edited browser question")).toBeVisible();
  await expect.poll(() => log.editBodies.length).toBe(1);
  expect(log.editBodies[0]).not.toHaveProperty("selections");

  await page.getByText("Edited answer").hover();
  await page.getByRole("button", { name: "Regenerate response" }).click();
  await expect(page.getByText("Regenerated answer")).toBeVisible();
  await expect.poll(() => log.regenerateBodies.length).toBe(1);
  expect(log.regenerateBodies[0]).toEqual({
    modelRoute: {
      providerSlug: "fixture-provider",
      remoteModelId: "fixture-model",
    },
    command: "regenerate",
    targetMessageId: expect.any(String),
  });

  await page
    .getByPlaceholder("Ask about the open PDFs...")
    .fill("Browser question");
  await page.keyboard.press("Enter");
  await expect(
    page.getByText("Browser question", { exact: true }),
  ).toBeVisible();
  await expect(
    page.getByText("Streamed answer for Browser question"),
  ).toBeVisible();
  await expect.poll(() => log.startBodies.length).toBe(1);

  await page
    .getByPlaceholder("Ask about the open PDFs...")
    .fill("Slow question");
  await page.keyboard.press("Enter");
  try {
    await expect(page.getByRole("button", { name: "Stop" })).toBeVisible();
    await page.getByText("Browser question", { exact: true }).hover();
    for (const edit of await page.getByRole("button", { name: "Edit" }).all()) {
      await expect(edit).toBeDisabled();
    }
    await expect(
      page.getByRole("button", { name: "Regenerate response" }),
    ).toHaveCount(0);
    await expect(
      page.getByRole("button", { name: "Retry response" }),
    ).toHaveCount(0);
    await page.getByRole("button", { name: "Stop" }).click();
    await expect.poll(() => log.stopRequests).toEqual([THREAD_FIRST_ID]);
  } finally {
    releaseSlowResponse();
  }
  await expect(page.getByRole("button", { name: "Send" })).toBeVisible();
  await expect(page.getByText("Streamed answer for Slow question")).toHaveCount(
    0,
  );
});

test("a failed first response hydrates its canonical human tail and Retry regenerates it", async ({
  page,
}) => {
  const failedQuestion = "Retry this unanswered question";
  const fixture = await setupResumableChatLifecycleMocks(page);
  await seedExtractionSettings(page);

  try {
    await page.goto(`/?projectId=${PROJECT_ALPHA_ID}`);
    const composer = page.getByPlaceholder("Ask about the open PDFs...");
    await composer.fill(failedQuestion);
    await page.getByRole("button", { name: "Send" }).click();

    await expect.poll(() => fixture.log.startRequests.length).toBe(1);
    const createdThreadId = fixture.log.startRequests[0]!.threadId;
    const failedRun = fixture.run(createdThreadId)!;
    await expect(page).toHaveURL(new RegExp(`threadId=${createdThreadId}`));
    await expect(
      page.getByText("Retained answer for", { exact: true }),
    ).toBeVisible();
    fixture.loseDuringNextDetach(createdThreadId);
    await page.reload({ waitUntil: "domcontentloaded" });

    const humanTail = page.getByText(failedQuestion, { exact: true });
    await expect(humanTail).toHaveCount(1);
    await expect(
      page.getByText(`Retained answer for ${failedQuestion}`),
    ).toHaveCount(0);
    await humanTail.hover();
    await expect(
      page.getByRole("button", { name: /^Retry(?: response)?$/ }),
    ).toBeVisible();

    await page
      .getByRole("button", { name: "Fixture default model", exact: true })
      .click();
    await page.getByRole("option", { name: "Fixture alternate model" }).click();
    await expect(
      page.getByRole("button", {
        name: "Fixture alternate model",
        exact: true,
      }),
    ).toBeVisible();
    await humanTail.hover();
    await page.getByRole("button", { name: /^Retry(?: response)?$/ }).click();

    await expect.poll(() => fixture.log.requestBodies.length).toBe(2);
    expect(fixture.log.requestBodies[1]).toEqual({
      body: {
        modelRoute: {
          providerSlug: "fixture-provider",
          remoteModelId: "model-selected-during-initialization",
        },
        command: "regenerate",
        targetMessageId: failedRun.humanId,
      },
      threadId: createdThreadId,
    });
    fixture.complete(createdThreadId);
    await expect(
      page.getByText(`Retained answer for ${failedQuestion}`, { exact: true }),
    ).toBeVisible();
  } finally {
    await fixture.close();
  }
});

test("only the canonical latest assistant exposes Reload in a multi-turn transcript", async ({
  page,
}) => {
  const log = await setupSidebarWorkflowMocks(page);
  await page.goto(
    `/?projectId=${PROJECT_ALPHA_ID}&threadId=${THREAD_FIRST_ID}`,
  );
  const composer = page.getByPlaceholder("Ask about the open PDFs...");
  await expect(page.getByText("What does Lemma 1 say?")).toBeVisible();

  await composer.fill("First later turn");
  await composer.press("Enter");
  await expect(
    page.getByText("Streamed answer for First later turn"),
  ).toBeVisible();
  await composer.fill("Second later turn");
  await composer.press("Enter");
  const latestAnswer = page.getByText("Streamed answer for Second later turn");
  await expect(latestAnswer).toBeVisible();

  await expect(
    page.getByRole("button", { name: "Regenerate response" }),
  ).toHaveCount(1);
  await latestAnswer.hover();
  await page.getByRole("button", { name: "Regenerate response" }).click();

  await expect.poll(() => log.regenerateBodies.length).toBe(1);
  expect(log.regenerateBodies[0]).toEqual({
    modelRoute: {
      providerSlug: "fixture-provider",
      remoteModelId: "fixture-model",
    },
    command: "regenerate",
    targetMessageId: expect.any(String),
  });
  await expect(
    page.getByText("Regenerated answer", { exact: true }),
  ).toBeVisible();
});

test.describe("chat creation replay", () => {
  test.use({
    expectedBrowserErrors: {
      entries: [
        "409 (Conflict)",
        "409 (Conflict)",
        "409 (Conflict)",
        "409 (Conflict)",
        "409 (Conflict)",
        "status of 422",
        "status of 422",
        "status of 422",
      ],
    },
  });

  test("a lost create response retries the same idempotency operation", async ({
    page,
  }) => {
    const log = await setupSidebarWorkflowMocks(page, {
      loseFirstCreateResponse: true,
    });
    await page.goto(`/?projectId=${PROJECT_BETA_ID}`);
    const composer = page.getByPlaceholder("Ask about the open PDFs...");

    await composer.fill("Initialize once");
    await page.getByRole("button", { name: "Send" }).click();
    await expect.poll(() => log.threadCreateBodies.length).toBe(1);
    await expect(page.getByRole("button", { name: "Send" })).toBeVisible();

    await composer.fill("Retry initialization");
    await page.getByRole("button", { name: "Send" }).click();
    await expect.poll(() => log.threadCreateBodies.length).toBe(2);

    const createdIds = log.threadCreateBodies.map(({ threadId }) => threadId);
    const creationKeys = log.threadCreateBodies.map(
      ({ idempotencyKey }) => idempotencyKey,
    );
    expect(new Set(createdIds).size).toBe(1);
    expect(createdIds[1]).toBe(createdIds[0]);
    expect(new Set(creationKeys).size).toBe(1);
    expect(log.threadCreateBodies[1]!.body).toEqual(
      log.threadCreateBodies[0]!.body,
    );
    await expect(page).toHaveURL(new RegExp(`threadId=${createdIds[0]}`));
    await expect.poll(() => log.startBodies.length).toBe(1);
    expect(log.startBodies[0]).toMatchObject({
      command: "submit",
      text: "Retry initialization",
    });

    const documentA = "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaa1";
    const documentB = "bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbb2";
    const normalizedReplay = await page.evaluate(
      async ({ apiOrigin, documentA, documentB, projectId }) => {
        const endpoint = `${apiOrigin}/api/v1/projects/${projectId}/chat/threads`;
        const create = async (
          idempotencyKey: string,
          body: Record<string, unknown>,
        ) => {
          const response = await fetch(endpoint, {
            body: JSON.stringify(body),
            headers: {
              "Content-Type": "application/json",
              "Idempotency-Key": idempotencyKey,
            },
            method: "POST",
          });
          return { body: await response.json(), status: response.status };
        };
        const lowerPayload = {
          title: "  Canonical   workspace ",
          workspaceState: {
            activeDocumentId: documentA,
            openDocumentIds: [documentA, documentB],
            pageByDocumentId: { [documentB]: 4, [documentA]: 2 },
          },
        };
        const workspaceWithSpelling = (
          spellUuid: (value: string) => string,
        ) => ({
          activeDocumentId: spellUuid(documentA),
          openDocumentIds: [spellUuid(documentA), spellUuid(documentB)],
          pageByDocumentId: {
            [spellUuid(documentA)]: 2,
            [spellUuid(documentB)]: 4,
          },
        });
        const equivalentPayloads = [
          workspaceWithSpelling((value) => value.toUpperCase()),
          workspaceWithSpelling((value) => value.replaceAll("-", "")),
          workspaceWithSpelling((value) => `{${value}}`),
          workspaceWithSpelling((value) => `urn:uuid:${value}`),
        ].map((workspaceState) => ({
          title: "Canonical workspace",
          workspaceState,
        }));
        const canonicalWorkspace = workspaceWithSpelling((value) => value);
        const semanticDifferences = [
          {
            title: "Different title",
            workspaceState: canonicalWorkspace,
          },
          {
            title: "Canonical workspace",
            workspaceState: {
              ...canonicalWorkspace,
              openDocumentIds: [documentB, documentA],
            },
          },
          {
            title: "Canonical workspace",
            workspaceState: {
              ...canonicalWorkspace,
              activeDocumentId: documentB,
            },
          },
          {
            title: "Canonical workspace",
            workspaceState: {
              ...canonicalWorkspace,
              pageByDocumentId: { [documentA]: 3, [documentB]: 4 },
            },
          },
        ];
        const first = await create("canonical-uuid-replay", lowerPayload);
        const replays = [];
        for (const payload of equivalentPayloads) {
          replays.push(await create("canonical-uuid-replay", payload));
        }
        const conflicts = [];
        for (const payload of semanticDifferences) {
          conflicts.push(await create("canonical-uuid-replay", payload));
        }
        const invalid = await Promise.all([
          create("invalid-duplicate-open", {
            title: "Invalid duplicate",
            workspaceState: {
              activeDocumentId: documentA,
              openDocumentIds: [documentA, `{${documentA}}`],
              pageByDocumentId: {},
            },
          }),
          create("invalid-active", {
            title: "Invalid active",
            workspaceState: {
              activeDocumentId: `urn:uuid:${documentB}`,
              openDocumentIds: [documentA.replaceAll("-", "")],
              pageByDocumentId: {},
            },
          }),
          create("invalid-page", {
            title: "Invalid page",
            workspaceState: {
              activeDocumentId: documentA,
              openDocumentIds: [`urn:uuid:${documentA}`],
              pageByDocumentId: {
                [documentB.replaceAll("-", "")]: 1,
              },
            },
          }),
        ]);
        return { conflicts, first, invalid, replays };
      },
      {
        apiOrigin: API_ORIGIN,
        documentA,
        documentB,
        projectId: PROJECT_ALPHA_ID,
      },
    );
    expect(normalizedReplay.first.status).toBe(200);
    expect(normalizedReplay.replays).toHaveLength(4);
    for (const replay of normalizedReplay.replays) {
      expect(replay.status).toBe(200);
      expect(replay.body.id).toBe(normalizedReplay.first.body.id);
    }
    expect(normalizedReplay.first.body).toMatchObject({
      title: "Canonical workspace",
      workspaceState: {
        activeDocumentId: documentA,
        openDocumentIds: [documentA, documentB],
        pageByDocumentId: { [documentA]: 2, [documentB]: 4 },
      },
    });
    expect(normalizedReplay.conflicts).toHaveLength(4);
    for (const conflict of normalizedReplay.conflicts) {
      expect(conflict).toMatchObject({
        body: { error: { code: "chat_thread_idempotency_conflict" } },
        status: 409,
      });
    }
    expect(normalizedReplay.invalid).toHaveLength(3);
    for (const invalid of normalizedReplay.invalid) {
      expect(invalid).toMatchObject({
        body: { error: { code: "chat_workspace_state_invalid" } },
        status: 422,
      });
    }
    expect(log.threadCreateBodies).toHaveLength(7);

    const conflict = await page.evaluate(
      async ({ apiOrigin, idempotencyKey, projectId }) => {
        const response = await fetch(
          `${apiOrigin}/api/v1/projects/${projectId}/chat/threads`,
          {
            body: JSON.stringify({
              title: "A different operation",
              workspaceState: {
                activeDocumentId: null,
                openDocumentIds: [],
                pageByDocumentId: {},
              },
            }),
            headers: {
              "Content-Type": "application/json",
              "Idempotency-Key": idempotencyKey,
            },
            method: "POST",
          },
        );
        return { body: await response.json(), status: response.status };
      },
      {
        apiOrigin: API_ORIGIN,
        idempotencyKey: creationKeys[0]!,
        projectId: PROJECT_BETA_ID,
      },
    );
    expect(conflict).toMatchObject({
      body: { error: { code: "chat_thread_idempotency_conflict" } },
      status: 409,
    });
  });
});

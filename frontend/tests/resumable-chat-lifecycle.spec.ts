import { expect, test, type Page } from "./fixtures/test";

import {
  setupResumableChatLifecycleMocks,
  type ResumableChatLifecycleFixture,
} from "./fixtures/resumable-chat-lifecycle";
import {
  PROJECT_ALPHA_ID,
  THREAD_FIRST_ID,
  THREAD_SECOND_ID,
} from "./fixtures/sidebar-workflow";
import {
  MESSAGE_ASSISTANT_ID,
  MESSAGE_HUMAN_ID,
} from "./fixtures/sidebar-workflow/state";
import { resumableChatStorageKey } from "../src/sections/chat/runtime/resumable-chat";
import { canonicalThreadId } from "../src/lib/chat/canonical-thread-id";

function workspaceUrl(
  fixture: ResumableChatLifecycleFixture,
  threadId: string,
) {
  return `/?projectId=${PROJECT_ALPHA_ID}&threadId=${threadId}&apiUrl=${encodeURIComponent(fixture.apiOrigin)}`;
}

function projectUrl(fixture: ResumableChatLifecycleFixture) {
  return `/?projectId=${PROJECT_ALPHA_ID}&apiUrl=${encodeURIComponent(fixture.apiOrigin)}`;
}

async function selectAlphaThread(page: Page, title: string) {
  const navigation = page.locator("aside").first();
  const target = navigation.getByText(title, { exact: true });
  const back = navigation.getByLabel("Back to projects");
  const alpha = navigation.getByRole("button", {
    name: "Alpha Project",
    exact: true,
  });
  await expect(back.or(alpha).first()).toBeVisible();
  if (await back.isVisible()) {
    await expect(target).toBeVisible();
  } else if (!(await target.isVisible())) {
    await alpha.click();
    await expect(target).toBeVisible();
  }
  await target.click();
}

async function chooseThreadAction(
  page: Page,
  title: string,
  action: "Rename" | "Delete",
) {
  const navigation = page.locator("aside").first();
  await navigation
    .getByRole("button", { name: `Thread actions for ${title}` })
    .click();
  const menu = page.getByRole("menu");
  await expect(menu).toBeVisible();
  await menu.getByRole("menuitem", { name: action, exact: true }).click();
}

async function expectProjectFolderTitle(page: Page, title: string) {
  const navigation = page.locator("aside").first();
  const back = navigation.getByLabel("Back to projects");
  if (await back.isVisible()) await back.click();
  const alpha = navigation.getByRole("button", {
    name: "Alpha Project",
    exact: true,
  });
  await expect(alpha).toBeVisible();
  if ((await alpha.getAttribute("aria-expanded")) !== "true") {
    await alpha.click();
  }
  await expect(navigation.getByText(title, { exact: true })).toBeVisible();
}

async function submitControlledQuestion(
  page: Page,
  fixture: ResumableChatLifecycleFixture,
  threadId: string,
  question: string,
) {
  await expect(page.getByText("What does Lemma 1 say?")).toBeVisible();
  await expect
    .poll(() =>
      fixture.state.log.messageRequests.some(
        (request) => request.threadId === threadId,
      ),
    )
    .toBe(true);
  const composer = page.getByPlaceholder("Ask about the open PDFs...");
  const streamResponse = page.waitForResponse(
    (response) =>
      response.request().method() === "POST" &&
      new URL(response.url()).pathname ===
        `/api/v1/chat/threads/${threadId}/stream`,
  );
  await composer.fill(question);
  await page.getByRole("button", { name: "Send" }).click();
  await expect
    .poll(() =>
      fixture.log.startRequests.find((item) => item.threadId === threadId),
    )
    .toEqual({
      streamId: expect.any(String),
      threadId,
    });
  const run = fixture.run(threadId);
  expect(run).toBeDefined();
  expect(
    await (await streamResponse).headerValue("x-resumable-stream-id"),
  ).toBe(run!.streamId);
  const storageKey = resumableChatStorageKey({
    apiUrl: fixture.apiOrigin,
    threadId: canonicalThreadId(threadId),
  });
  await expect
    .poll(() =>
      page.evaluate((key) => window.sessionStorage.getItem(key), storageKey),
    )
    .toBe(run!.streamId);
  return run!;
}

async function submitDisclosureQuestion(
  page: Page,
  fixture: ResumableChatLifecycleFixture,
  threadId: string,
) {
  await expect(page.getByText("What does Lemma 1 say?")).toBeVisible();
  const composer = page.getByPlaceholder("Ask about the open PDFs...");
  await composer.fill("Keyboard disclosure");
  await page.getByRole("button", { name: "Send" }).click();
  await expect
    .poll(() =>
      fixture.log.startRequests.find((item) => item.threadId === threadId),
    )
    .toEqual({
      streamId: expect.any(String),
      threadId,
    });
  expect(fixture.run(threadId)).toBeDefined();
}

test("hard refresh resumes the exact active stream and publishes one canonical completion", async ({
  page,
}) => {
  const fixture = await setupResumableChatLifecycleMocks(page);
  const question = "Refresh lifecycle";
  const answer = `Retained answer for ${question}`;
  try {
    await page.goto(projectUrl(fixture));
    await selectAlphaThread(page, "First thread");
    await expect(page).toHaveURL(new RegExp(`threadId=${THREAD_FIRST_ID}`));
    await expect(page.getByText("What does Lemma 1 say?")).toBeVisible();
    const run = await submitControlledQuestion(
      page,
      fixture,
      THREAD_FIRST_ID,
      question,
    );
    const storageKey = resumableChatStorageKey({
      apiUrl: fixture.apiOrigin,
      threadId: canonicalThreadId(THREAD_FIRST_ID),
    });
    await expect
      .poll(() =>
        page.evaluate((key) => window.sessionStorage.getItem(key), storageKey),
      )
      .toBe(run.streamId);
    const streamingAssistantBody = page
      .locator(".assistant-message-body")
      .last();
    await expect(
      page.getByRole("status", { name: "Assistant is responding" }),
    ).toHaveCount(1);
    await expect
      .poll(() =>
        streamingAssistantBody.evaluate(
          (element) => getComputedStyle(element, "::after").backgroundImage,
        ),
      )
      .toBe("none");

    await page.reload({ waitUntil: "domcontentloaded" });
    await expect
      .poll(() =>
        page.evaluate((key) => window.sessionStorage.getItem(key), storageKey),
      )
      .toBe(run.streamId);
    await expect
      .poll(() => fixture.log.consumerDetached)
      .toContainEqual({ streamId: run.streamId, threadId: THREAD_FIRST_ID });
    await expect
      .poll(() => fixture.log.resumeRequests)
      .toEqual([{ streamId: run.streamId, threadId: THREAD_FIRST_ID }]);
    await expect(
      page.getByText("Retained answer for", { exact: true }),
    ).toBeVisible();

    fixture.complete(THREAD_FIRST_ID);

    await expect(page.getByText(answer, { exact: true })).toHaveCount(1);
    await expect(page.getByText(question, { exact: true })).toHaveCount(1);
    await expect(
      page.getByText("Lifecycle documents", { exact: true }),
    ).toHaveCount(1);
    await expect(
      page.getByRole("button", { name: "[lifecycle-source]" }),
    ).toHaveCount(1);
    const assistant = page.getByText(answer, { exact: true });
    await assistant.hover();
    await expect(
      page.getByRole("button", { name: "Fork conversation" }),
    ).toHaveCount(2);
    await expect(
      page.getByRole("button", { name: "Regenerate response" }),
    ).toHaveCount(1);

    await expect
      .poll(() =>
        fixture.state.messagesByThread[THREAD_FIRST_ID]?.map(
          ({ id, role }) => ({ id, role }),
        ),
      )
      .toEqual([
        { id: MESSAGE_HUMAN_ID, role: "human" },
        { id: MESSAGE_ASSISTANT_ID, role: "ai" },
        { id: run.humanId, role: "human" },
        { id: run.assistantId, role: "ai" },
      ]);
    await expectProjectFolderTitle(page, "First thread");
  } finally {
    await fixture.close();
  }
});

test("completed tool disclosure opens and closes with native keyboard activation", async ({
  page,
}) => {
  const fixture = await setupResumableChatLifecycleMocks(page);
  try {
    await page.goto(workspaceUrl(fixture, THREAD_FIRST_ID));
    await submitDisclosureQuestion(page, fixture, THREAD_FIRST_ID);
    fixture.complete(THREAD_FIRST_ID);

    const details = page.getByRole("status", {
      name: "Lifecycle documents: Completed",
    });
    const summary = details.locator("summary");
    await expect(summary).toHaveCount(1);
    await expect(summary).toHaveJSProperty("tabIndex", 0);
    await expect(details).toHaveJSProperty("open", false);

    await summary.focus();
    await expect(summary).toBeFocused();
    await page.keyboard.press("Enter");
    await expect(details).toHaveJSProperty("open", true);
    await page.keyboard.press("Enter");
    await expect(details).toHaveJSProperty("open", false);
    await expect(summary).toBeFocused();
  } finally {
    await fixture.close();
  }
});

test("completion in the refresh gap returns 204 and canonical history wins once", async ({
  page,
}) => {
  const fixture = await setupResumableChatLifecycleMocks(page);
  const question = "Complete in the gap";
  const answer = `Retained answer for ${question}`;
  try {
    await page.goto(workspaceUrl(fixture, THREAD_FIRST_ID));
    const run = await submitControlledQuestion(
      page,
      fixture,
      THREAD_FIRST_ID,
      question,
    );
    fixture.completeDuringNextDetach(THREAD_FIRST_ID);

    await page.reload({ waitUntil: "domcontentloaded" });

    await expect
      .poll(() => fixture.log.resumeRequests)
      .toEqual([{ streamId: run.streamId, threadId: THREAD_FIRST_ID }]);
    await expect(page.getByText(answer, { exact: true })).toHaveCount(1);
    await expect(page.getByText(question, { exact: true })).toHaveCount(1);
    expect(fixture.runState(THREAD_FIRST_ID)).toBe("completed");
    expect(
      fixture.state.messagesByThread[THREAD_FIRST_ID]?.slice(-2).map(
        (message) => ({
          content:
            message.role === "human"
              ? message.text
              : message.parts
                  .filter((part) => part.type === "text")
                  .map((part) => part.text)
                  .join(""),
          id: message.id,
          role: message.role,
        }),
      ),
    ).toEqual([
      { content: question, id: run.humanId, role: "human" },
      { content: answer, id: run.assistantId, role: "ai" },
    ]);
  } finally {
    await fixture.close();
  }
});

test("a lost process stream clears resume state and leaves the admitted human retryable", async ({
  page,
}) => {
  const fixture = await setupResumableChatLifecycleMocks(page);
  const question = "Lost retained stream";
  try {
    await page.goto(workspaceUrl(fixture, THREAD_FIRST_ID));
    const run = await submitControlledQuestion(
      page,
      fixture,
      THREAD_FIRST_ID,
      question,
    );
    fixture.loseDuringNextDetach(THREAD_FIRST_ID);

    await page.reload({ waitUntil: "domcontentloaded" });

    await expect
      .poll(() => fixture.log.resumeRequests)
      .toEqual([{ streamId: run.streamId, threadId: THREAD_FIRST_ID }]);
    await expect(page.getByText(question, { exact: true })).toHaveCount(1);
    await expect(
      page.getByText(`Retained answer for ${question}`, { exact: true }),
    ).toHaveCount(0);
    await page.getByText(question, { exact: true }).hover();
    await expect(
      page.getByRole("button", { name: "Retry response" }),
    ).toBeVisible();
    await expect
      .poll(() =>
        page.evaluate(() =>
          Object.keys(sessionStorage).filter((key) =>
            key.startsWith("math-reader:chat-stream:"),
          ),
        ),
      )
      .toEqual([]);
  } finally {
    await fixture.close();
  }
});

test("concurrent threads retain distinct stream IDs across refresh and navigation", async ({
  page,
}) => {
  const fixture = await setupResumableChatLifecycleMocks(page);
  try {
    await page.goto(workspaceUrl(fixture, THREAD_FIRST_ID));
    const first = await submitControlledQuestion(
      page,
      fixture,
      THREAD_FIRST_ID,
      "Concurrent first",
    );
    await selectAlphaThread(page, "Second thread");
    await expect(page).toHaveURL(new RegExp(`threadId=${THREAD_SECOND_ID}`));
    const second = await submitControlledQuestion(
      page,
      fixture,
      THREAD_SECOND_ID,
      "Concurrent second",
    );

    await page.reload({ waitUntil: "domcontentloaded" });
    await expect
      .poll(() => fixture.log.resumeRequests)
      .toContainEqual({
        streamId: second.streamId,
        threadId: THREAD_SECOND_ID,
      });
    await selectAlphaThread(page, "First thread");
    await expect(page).toHaveURL(new RegExp(`threadId=${THREAD_FIRST_ID}`));
    await expect
      .poll(() => fixture.log.resumeRequests)
      .toContainEqual({ streamId: first.streamId, threadId: THREAD_FIRST_ID });

    expect(fixture.log.resumeRequests).toEqual([
      { streamId: second.streamId, threadId: THREAD_SECOND_ID },
      { streamId: first.streamId, threadId: THREAD_FIRST_ID },
    ]);
    fixture.complete(THREAD_FIRST_ID);
    fixture.complete(THREAD_SECOND_ID);
  } finally {
    await fixture.close();
  }
});

test.describe("stale post-Stop and post-delete settlement", () => {
  test.use({
    expectedBrowserErrors: {
      entries: [
        {
          message:
            "Failed to load resource: the server responded with a status of 404 (Not Found)",
          urlPath: `/api/v1/chat/threads/${THREAD_SECOND_ID}/messages`,
        },
      ],
    },
  });

  test("navigation keeps producer work alive, explicit Stop cancels it, and deletion settles first", async ({
    page,
  }) => {
    const fixture = await setupResumableChatLifecycleMocks(page);
    try {
      await page.goto(workspaceUrl(fixture, THREAD_FIRST_ID));
      const first = await submitControlledQuestion(
        page,
        fixture,
        THREAD_FIRST_ID,
        "Stop ownership",
      );
      await selectAlphaThread(page, "Second thread");
      expect(fixture.runState(THREAD_FIRST_ID)).toBe("active");
      expect(fixture.log.stopRequests).toEqual([]);
      await selectAlphaThread(page, "First thread");
      await page.getByRole("button", { name: "Stop", exact: true }).click();
      await expect
        .poll(() => fixture.log.stopRequests)
        .toEqual([{ streamId: first.streamId, threadId: THREAD_FIRST_ID }]);
      expect(fixture.runState(THREAD_FIRST_ID)).toBe("stopped");
      await expect
        .poll(() =>
          fixture.state.messagesByThread[THREAD_FIRST_ID]?.map(
            ({ id, role }) => ({ id, role }),
          ),
        )
        .toEqual([
          { id: MESSAGE_HUMAN_ID, role: "human" },
          { id: MESSAGE_ASSISTANT_ID, role: "ai" },
          { id: first.humanId, role: "human" },
        ]);

      await selectAlphaThread(page, "Second thread");
      await submitControlledQuestion(
        page,
        fixture,
        THREAD_SECOND_ID,
        "Delete ownership",
      );
      await chooseThreadAction(page, "Second thread", "Delete");
      const dialog = page.getByRole("dialog", { name: "Delete thread?" });
      await dialog.getByRole("button", { name: "Delete" }).click();
      await expect
        .poll(() => fixture.log.deleteOrder)
        .toEqual([`settle:${THREAD_SECOND_ID}`, `delete:${THREAD_SECOND_ID}`]);
      await expect
        .poll(() => fixture.log.staleMessageRequests)
        .toEqual(
          expect.arrayContaining([
            expect.objectContaining({
              reason: "thread-missing",
              threadId: THREAD_SECOND_ID,
            }),
          ]),
        );
      expect(fixture.runState(THREAD_SECOND_ID)).toBe("stopped");
      expect(fixture.state.messagesByThread[THREAD_SECOND_ID]).toBeUndefined();
      expect(
        fixture.state.threadsByProject[PROJECT_ALPHA_ID]?.map(
          (thread) => thread.id,
        ),
      ).not.toContain(THREAD_SECOND_ID);
      await expect(page).not.toHaveURL(
        new RegExp(`threadId=${THREAD_SECOND_ID}`),
      );
    } finally {
      await fixture.close();
    }
  });
});

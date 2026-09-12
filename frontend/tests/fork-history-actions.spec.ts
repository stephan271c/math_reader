import type {
  ChatAssistantHistoryMessageRead,
  ChatHumanHistoryMessageRead,
} from "../src/lib/api-client/types.gen";
import { API_ORIGIN, fulfillJson } from "./fixtures/api-core";
import { expect, test } from "./fixtures/test";
import {
  PROJECT_ALPHA_ID,
  setupSidebarWorkflowMocks,
  THREAD_FIRST_ID,
} from "./fixtures/sidebar-workflow";

type HistoryMessage =
  ChatHumanHistoryMessageRead | ChatAssistantHistoryMessageRead;

function historyMessage(
  index: number,
  role: HistoryMessage["role"],
  text: string,
): HistoryMessage {
  const id = `11111111-1111-4111-8111-${String(index).padStart(12, "0")}`;
  return {
    id,
    role,
    parts: [{ id: `${id}:text`, type: "text", text, state: "done" }],
  };
}

for (const hasOwnedTurn of [false, true]) {
  test(`fork history advertises only its owned checkpoint actions${hasOwnedTurn ? " after continuation" : " at the seed"}`, async ({
    page,
  }) => {
    await setupSidebarWorkflowMocks(page);
    const messages: HistoryMessage[] = [
      {
        ...historyMessage(1, "human", "Earlier inherited question"),
        checkpoint_actions: "none",
      },
      {
        ...historyMessage(2, "ai", "Earlier inherited answer"),
        checkpoint_actions: "none",
      },
      {
        ...historyMessage(3, "human", "Inherited seed question"),
        checkpoint_actions: "none",
      },
      {
        ...historyMessage(4, "ai", "Inherited seed answer"),
        role: "ai",
        checkpoint_actions: "fork",
      },
    ];
    if (hasOwnedTurn) {
      messages.push(
        historyMessage(5, "human", "New owned question"),
        historyMessage(6, "ai", "New owned answer"),
      );
    }
    await page.route(
      (url) =>
        url.origin === API_ORIGIN &&
        url.pathname === `/api/v1/chat/threads/${THREAD_FIRST_ID}/messages`,
      (route) =>
        fulfillJson(route, {
          canonical_revision: 2,
          has_more: false,
          next_cursor: null,
          messages,
        }),
    );

    await page.goto(
      `/?projectId=${PROJECT_ALPHA_ID}&threadId=${THREAD_FIRST_ID}`,
    );
    await expect(page.getByText("Earlier inherited question")).toBeVisible();
    await expect(page.getByText("Earlier inherited answer")).toBeVisible();
    await expect(page.getByText("Inherited seed answer")).toBeVisible();
    await expect(
      page.getByRole("button", { name: "Edit", exact: true }),
    ).toHaveCount(hasOwnedTurn ? 1 : 0);
    await expect(
      page.getByRole("button", { name: "Regenerate response" }),
    ).toHaveCount(hasOwnedTurn ? 1 : 0);
    await expect(
      page.getByRole("button", { name: "Fork conversation" }),
    ).toHaveCount(hasOwnedTurn ? 2 : 1);
    await expect(
      page.getByRole("button", { name: /^Retry(?: response)?$/ }),
    ).toHaveCount(0);
  });
}

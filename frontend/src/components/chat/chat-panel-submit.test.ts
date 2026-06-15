import test from "node:test";
import assert from "node:assert/strict";

import type { PendingSelection } from "@/lib/chat-scope";
import { prepareChatPanelDraftSubmit } from "./chat-panel-submit";

const selection: PendingSelection = {
  document_id: "doc-1",
  document_title: "Paper.pdf",
  pages: [{ page_index: 0, rects: [{ x0: 1, y0: 2, x1: 3, y1: 4 }] }],
  text: "Selected text",
};

test("chat panel submit without active project preserves draft inputs", () => {
  let createdMessageId = false;

  const preparedSubmit = prepareChatPanelDraftSubmit({
    createMessageId: () => {
      createdMessageId = true;
      return "h1";
    },
    input: "Explain this selection",
    isLoading: false,
    pendingSelection: selection,
    projectId: "",
  });

  assert.deepEqual(preparedSubmit, { kind: "missing-project" });
  assert.equal(createdMessageId, false);
});

test("chat panel submit ignores blank and loading drafts", () => {
  assert.deepEqual(
    prepareChatPanelDraftSubmit({
      createMessageId: () => "h1",
      input: "   ",
      isLoading: false,
      pendingSelection: selection,
      projectId: "project-1",
    }),
    { kind: "ignored" },
  );

  assert.deepEqual(
    prepareChatPanelDraftSubmit({
      createMessageId: () => "h1",
      input: "Explain this selection",
      isLoading: true,
      pendingSelection: selection,
      projectId: "project-1",
    }),
    { kind: "ignored" },
  );
});

test("chat panel submit with active project prepares a human message", () => {
  const preparedSubmit = prepareChatPanelDraftSubmit({
    createMessageId: () => "h1",
    input: "Explain this selection",
    isLoading: false,
    pendingSelection: selection,
    projectId: "project-1",
  });

  assert.equal(preparedSubmit.kind, "ready");
  assert.deepEqual(preparedSubmit, {
    kind: "ready",
    message: {
      id: "h1",
      role: "user",
      parts: [{ type: "text", text: "Explain this selection" }],
      metadata: {
        backend_message_id: "h1",
        selection,
      },
    },
  });
});

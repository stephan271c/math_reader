import test from "node:test";
import assert from "node:assert/strict";

import { buildRunContext, type PendingSelection } from "@/lib/chat-scope";
import type { Message } from "@/lib/chat-types";
import { prepareChatPanelDraftSubmit } from "./chat-panel-submit";

const selection: PendingSelection = {
  document_id: "doc-1",
  document_title: "Paper.pdf",
  pages: [{ page_index: 0, rects: [{ x0: 1, y0: 2, x1: 3, y1: 4 }] }],
  text: "Selected text",
};

const context = buildRunContext("project-1", selection, "Paper.pdf", "doc-1");

test("chat panel submit without active project preserves draft inputs", () => {
  let createdMessageId = false;
  let builtContext = false;

  const preparedSubmit = prepareChatPanelDraftSubmit({
    buildRunContextForSelection: () => {
      builtContext = true;
      assert.fail("missing-project submit should not build run context");
    },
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
  assert.equal(builtContext, false);
});

test("chat panel submit ignores blank and loading drafts", () => {
  assert.deepEqual(
    prepareChatPanelDraftSubmit({
      buildRunContextForSelection: () => {
        assert.fail("blank submit should not build run context");
      },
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
      buildRunContextForSelection: () => {
        assert.fail("loading submit should not build run context");
      },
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
    buildRunContextForSelection: (runSelection) => {
      assert.equal(runSelection, selection);
      return context;
    },
    createMessageId: () => "h1",
    input: "Explain this selection",
    isLoading: false,
    pendingSelection: selection,
    projectId: "project-1",
  });

  assert.equal(preparedSubmit.kind, "ready");
  if (preparedSubmit.kind !== "ready") {
    assert.fail("expected ready submit plan");
  }

  const expectedMessage: Message = {
    id: "h1",
    role: "user",
    parts: [{ type: "text", text: "Explain this selection" }],
    metadata: {
      backend_message_id: "h1",
      selection,
    },
  };

  assert.deepEqual(preparedSubmit.message, expectedMessage);
  assert.deepEqual(preparedSubmit.beforeSubmit, {
    activeRunHumanMessageId: "h1",
    assistantTextReceived: false,
  });
  assert.deepEqual(preparedSubmit.submit.payload, {
    messages: [expectedMessage],
  });
  assert.equal(preparedSubmit.submit.options.context, context);
  assert.deepEqual(
    preparedSubmit.submit.options.optimisticValues?.({ messages: [] }),
    { messages: [expectedMessage] },
  );
  assert.deepEqual(preparedSubmit.afterSubmit, {
    clearDraft: true,
    clearHighlightsDocumentId: "doc-1",
    clearPendingSelection: true,
  });
});

test("chat panel submit plan keeps clear effects after submit data", () => {
  const events: string[] = [];
  const state = {
    activeRunHumanMessageId: "existing-human" as string | null,
    assistantTextReceived: true,
    highlightClearedFor: null as string | null,
    input: "Explain this selection",
    pendingSelection: selection as PendingSelection | null,
  };
  const stateAtSubmit: typeof state = {
    activeRunHumanMessageId: "existing-human",
    assistantTextReceived: true,
    highlightClearedFor: null,
    input: "",
    pendingSelection: null,
  };

  const preparedSubmit = prepareChatPanelDraftSubmit({
    buildRunContextForSelection: (runSelection) => {
      events.push("context");
      assert.equal(runSelection, selection);
      return context;
    },
    createMessageId: () => {
      events.push("message-id");
      return "h1";
    },
    input: state.input,
    isLoading: false,
    pendingSelection: state.pendingSelection,
    projectId: "project-1",
  });

  if (preparedSubmit.kind !== "ready") {
    assert.fail("expected ready submit plan");
  }

  state.activeRunHumanMessageId =
    preparedSubmit.beforeSubmit.activeRunHumanMessageId;
  events.push(`active:${state.activeRunHumanMessageId ?? "null"}`);
  state.assistantTextReceived =
    preparedSubmit.beforeSubmit.assistantTextReceived;
  events.push("reset-assistant");

  events.push("submit");
  Object.assign(stateAtSubmit, state);

  if (preparedSubmit.afterSubmit.clearDraft) {
    events.push("clear-draft");
    state.input = "";
  }
  if (preparedSubmit.afterSubmit.clearHighlightsDocumentId) {
    events.push(
      `clear-highlights:${preparedSubmit.afterSubmit.clearHighlightsDocumentId}`,
    );
    state.highlightClearedFor =
      preparedSubmit.afterSubmit.clearHighlightsDocumentId;
  }
  if (preparedSubmit.afterSubmit.clearPendingSelection) {
    events.push("clear-selection");
    state.pendingSelection = null;
  }

  assert.deepEqual(events, [
    "message-id",
    "context",
    "active:h1",
    "reset-assistant",
    "submit",
    "clear-draft",
    "clear-highlights:doc-1",
    "clear-selection",
  ]);
  assert.deepEqual(stateAtSubmit, {
    activeRunHumanMessageId: "h1",
    assistantTextReceived: false,
    highlightClearedFor: null,
    input: "Explain this selection",
    pendingSelection: selection,
  });
  assert.equal(state.input, "");
  assert.equal(state.pendingSelection, null);
  assert.equal(state.highlightClearedFor, "doc-1");
  assert.equal(state.activeRunHumanMessageId, "h1");
  assert.equal(state.assistantTextReceived, false);
});

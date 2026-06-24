import test from "node:test";
import assert from "node:assert/strict";

import {
  buildRunContext,
  createPendingSelection,
  type PendingSelection,
} from "@/lib/chat-scope";
import type { Message } from "@/lib/chat-types";
import type {
  SubmitOptions,
  SubmitPayload,
} from "@/providers/stream-contracts";
import type { ClearDocumentHighlightsTarget } from "@/providers/pdf-viewer/types";
import { submitChatPanelDraft } from "./chat-panel-submit";

const selection: PendingSelection = createPendingSelection({
  identity: {
    type: "backend",
    backendDocumentId: "doc-1",
    viewerDocumentId: "viewer-doc-1",
  },
  document_title: "Paper.pdf",
  pages: [{ page_index: 0, rects: [{ x0: 1, y0: 2, x1: 3, y1: 4 }] }],
  text: "Selected text",
});

const context = buildRunContext("project-1", selection, "Paper.pdf", "doc-1");
const chatSelection = context.selection;

test("chat panel submit without active project preserves draft inputs", () => {
  const events: string[] = [];
  const state = {
    activeRunHumanMessageId: "existing-human" as string | null,
    assistantTextReceived: true,
    highlightClearedFor: null as ClearDocumentHighlightsTarget | null,
    input: "Explain this selection",
    pendingSelection: selection as PendingSelection | null,
  };
  let createdMessageId = false;
  let builtContext = false;

  submitChatPanelDraft({
    buildRunContextForSelection: () => {
      builtContext = true;
      assert.fail("missing-project submit should not build run context");
    },
    clearDocumentHighlights: () => {
      assert.fail("missing-project submit should not clear highlights");
    },
    createMessageId: () => {
      createdMessageId = true;
      assert.fail("missing-project submit should not create a message id");
    },
    input: state.input,
    isLoading: false,
    pendingSelection: state.pendingSelection,
    projectId: "",
    setActiveRunHumanMessageId: () => {
      assert.fail("missing-project submit should not set active run state");
    },
    setAssistantTextReceived: () => {
      assert.fail("missing-project submit should not reset assistant state");
    },
    setInput: () => {
      assert.fail("missing-project submit should not clear input");
    },
    setPendingSelection: () => {
      assert.fail("missing-project submit should not clear selection");
    },
    showMissingProjectToast: (message) => {
      events.push(`toast:${message}`);
    },
    submit: () => {
      assert.fail("missing-project submit should not call stream.submit");
    },
  });

  assert.deepEqual(events, [
    "toast:Select a project before starting a chat.",
  ]);
  assert.equal(createdMessageId, false);
  assert.equal(builtContext, false);
  assert.deepEqual(state, {
    activeRunHumanMessageId: "existing-human",
    assistantTextReceived: true,
    highlightClearedFor: null,
    input: "Explain this selection",
    pendingSelection: selection,
  });
});

test("chat panel submit ignores blank and loading drafts", () => {
  const assertIgnoredSubmit = (input: string, isLoading: boolean) => {
    submitChatPanelDraft({
      buildRunContextForSelection: () => {
        assert.fail("ignored submit should not build run context");
      },
      clearDocumentHighlights: () => {
        assert.fail("ignored submit should not clear highlights");
      },
      createMessageId: () => {
        assert.fail("ignored submit should not create a message id");
      },
      input,
      isLoading,
      pendingSelection: selection,
      projectId: "project-1",
      setActiveRunHumanMessageId: () => {
        assert.fail("ignored submit should not set active run state");
      },
      setAssistantTextReceived: () => {
        assert.fail("ignored submit should not reset assistant state");
      },
      setInput: () => {
        assert.fail("ignored submit should not clear input");
      },
      setPendingSelection: () => {
        assert.fail("ignored submit should not clear selection");
      },
      showMissingProjectToast: () => {
        assert.fail("ignored submit should not emit a toast");
      },
      submit: () => {
        assert.fail("ignored submit should not call stream.submit");
      },
    });
  };

  assertIgnoredSubmit("   ", false);
  assertIgnoredSubmit("Explain this selection", true);
});

test("chat panel submit with active project executes submit side effects in order", () => {
  const events: string[] = [];
  const state = {
    activeRunHumanMessageId: "existing-human" as string | null,
    assistantTextReceived: true,
    highlightClearedFor: null as ClearDocumentHighlightsTarget | null,
    input: "Explain this selection",
    pendingSelection: selection as PendingSelection | null,
  };
  let stateAtSubmit:
    | {
        activeRunHumanMessageId: string | null;
        assistantTextReceived: boolean;
        highlightClearedFor: ClearDocumentHighlightsTarget | null;
        input: string;
        pendingSelection: PendingSelection | null;
      }
    | undefined;
  let submittedPayload: SubmitPayload | undefined;
  let submittedOptions: SubmitOptions | undefined;

  submitChatPanelDraft({
    buildRunContextForSelection: (runSelection) => {
      events.push("context");
      assert.equal(runSelection, selection);
      return context;
    },
    clearDocumentHighlights: (target) => {
      events.push(
        target.type === "backend"
          ? `clear-backend-highlights:${target.backendDocumentId}`
          : `clear-highlights:${target.type}`,
      );
      state.highlightClearedFor = target;
    },
    createMessageId: () => {
      events.push("message-id");
      return "h1";
    },
    input: state.input,
    isLoading: false,
    pendingSelection: state.pendingSelection,
    projectId: "project-1",
    setActiveRunHumanMessageId: (messageId) => {
      events.push(`active:${messageId ?? "null"}`);
      state.activeRunHumanMessageId = messageId;
    },
    setAssistantTextReceived: (received) => {
      events.push("reset-assistant");
      state.assistantTextReceived = received;
    },
    setInput: (value) => {
      events.push("clear-draft");
      state.input = value;
    },
    setPendingSelection: (nextSelection) => {
      events.push("clear-selection");
      state.pendingSelection = nextSelection;
    },
    showMissingProjectToast: () => {
      assert.fail("successful submit should not emit missing-project toast");
    },
    submit: (payload, options) => {
      events.push("submit");
      submittedPayload = payload;
      submittedOptions = options;
      stateAtSubmit = { ...state };
    },
  });

  const expectedMessage: Message = {
    id: "h1",
    role: "user",
    parts: [{ type: "text", text: "Explain this selection" }],
    metadata: {
      backend_message_id: "h1",
      selection: chatSelection ?? undefined,
    },
  };

  assert.deepEqual(events, [
    "message-id",
    "context",
    "active:h1",
    "reset-assistant",
    "submit",
    "clear-draft",
    "clear-backend-highlights:doc-1",
    "clear-selection",
  ]);
  assert.deepEqual(stateAtSubmit, {
    activeRunHumanMessageId: "h1",
    assistantTextReceived: false,
    highlightClearedFor: null,
    input: "Explain this selection",
    pendingSelection: selection,
  });
  assert.deepEqual(submittedPayload, { messages: [expectedMessage] });
  assert.equal(submittedOptions?.context, context);
  assert.deepEqual(submittedOptions?.optimisticValues?.({ messages: [] }), {
    messages: [expectedMessage],
  });
  assert.deepEqual(state, {
    activeRunHumanMessageId: "h1",
    assistantTextReceived: false,
    highlightClearedFor: { type: "backend", backendDocumentId: "doc-1" },
    input: "",
    pendingSelection: null,
  });
});

test("chat panel submit clears viewer-only selection without sending it to chat", () => {
  const viewerOnlySelection: PendingSelection = createPendingSelection({
    identity: {
      type: "viewer",
      viewerDocumentId: "viewer-local-1",
    },
    document_title: "Local Paper.pdf",
    pages: [{ page_index: 0, rects: [{ x0: 1, y0: 2, x1: 3, y1: 4 }] }],
    text: "Selected local text",
  });
  const events: string[] = [];
  let submittedPayload: SubmitPayload | undefined;
  let submittedOptions: SubmitOptions | undefined;

  submitChatPanelDraft({
    buildRunContextForSelection: (runSelection) => {
      events.push("context");
      assert.equal(runSelection, viewerOnlySelection);
      return buildRunContext("project-1", runSelection, "Local Paper.pdf", null);
    },
    clearDocumentHighlights: (target) => {
      events.push(
        target.type === "viewer"
          ? `clear-viewer-highlights:${target.viewerDocumentId}`
          : `clear-highlights:${target.type}`,
      );
    },
    createMessageId: () => {
      events.push("message-id");
      return "h-local";
    },
    input: "Explain this selection",
    isLoading: false,
    pendingSelection: viewerOnlySelection,
    projectId: "project-1",
    setActiveRunHumanMessageId: (messageId) => {
      events.push(`active:${messageId ?? "null"}`);
    },
    setAssistantTextReceived: () => {
      events.push("reset-assistant");
    },
    setInput: () => {
      events.push("clear-draft");
    },
    setPendingSelection: (nextSelection) => {
      events.push(nextSelection === null ? "clear-selection" : "set-selection");
    },
    showMissingProjectToast: () => {
      assert.fail("successful submit should not emit missing-project toast");
    },
    submit: (payload, options) => {
      events.push("submit");
      submittedPayload = payload;
      submittedOptions = options;
    },
  });

  assert.deepEqual(events, [
    "message-id",
    "context",
    "active:h-local",
    "reset-assistant",
    "submit",
    "clear-draft",
    "clear-viewer-highlights:viewer-local-1",
    "clear-selection",
  ]);
  assert.deepEqual(submittedPayload, {
    messages: [
      {
        id: "h-local",
        role: "user",
        parts: [{ type: "text", text: "Explain this selection" }],
        metadata: {
          backend_message_id: "h-local",
        },
      },
    ],
  });
  assert.equal(submittedOptions?.context.selection, null);
});

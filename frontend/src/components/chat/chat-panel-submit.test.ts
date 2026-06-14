import test from "node:test";
import assert from "node:assert/strict";

import { buildRunContext, type PendingSelection } from "@/lib/chat-scope";
import type { SubmitOptions, SubmitPayload } from "@/providers/Stream";
import { submitChatPanelDraft } from "./chat-panel-submit";

const selection: PendingSelection = {
  document_id: "doc-1",
  document_title: "Paper.pdf",
  pages: [{ page_index: 0, rects: [{ x0: 1, y0: 2, x1: 3, y1: 4 }] }],
  text: "Selected text",
};

test("chat panel submit without active project preserves draft and selection", () => {
  let showedProjectError = false;
  let submitted = false;
  let clearedInput = false;
  let clearedSelection = false;
  let clearedHighlights = false;
  let createdMessageId = false;
  let activeRunMessageId: string | null | undefined;
  let assistantTextReceived: boolean | undefined;

  const submittedDraft = submitChatPanelDraft({
    buildRunContextForSelection: () => buildRunContext("", selection),
    clearDocumentHighlights: () => {
      clearedHighlights = true;
    },
    createMessageId: () => {
      createdMessageId = true;
      return "h1";
    },
    input: "Explain this selection",
    isLoading: false,
    pendingSelection: selection,
    projectId: "",
    setActiveRunHumanMessageId: (messageId) => {
      activeRunMessageId = messageId;
    },
    setAssistantTextReceived: (value) => {
      assistantTextReceived = value;
    },
    setInput: () => {
      clearedInput = true;
    },
    setPendingSelection: () => {
      clearedSelection = true;
    },
    showNoActiveProjectError: () => {
      showedProjectError = true;
    },
    submit: (_payload: SubmitPayload, _options: SubmitOptions) => {
      submitted = true;
    },
  });

  assert.equal(submittedDraft, false);
  assert.equal(showedProjectError, true);
  assert.equal(submitted, false);
  assert.equal(clearedInput, false);
  assert.equal(clearedSelection, false);
  assert.equal(clearedHighlights, false);
  assert.equal(createdMessageId, false);
  assert.equal(activeRunMessageId, undefined);
  assert.equal(assistantTextReceived, undefined);
});

test("chat panel submit with active project clears draft after submitting", () => {
  const events: string[] = [];

  const submittedDraft = submitChatPanelDraft({
    buildRunContextForSelection: () => buildRunContext("project-1", selection),
    clearDocumentHighlights: (documentId) => {
      events.push(`clear-highlights:${documentId}`);
    },
    createMessageId: () => "h1",
    input: "Explain this selection",
    isLoading: false,
    pendingSelection: selection,
    projectId: "project-1",
    setActiveRunHumanMessageId: (messageId) => {
      events.push(`active:${messageId ?? ""}`);
    },
    setAssistantTextReceived: (value) => {
      events.push(`assistant-text:${String(value)}`);
    },
    setInput: (value) => {
      events.push(`input:${value}`);
    },
    setPendingSelection: (nextSelection) => {
      events.push(`selection:${nextSelection?.document_id ?? ""}`);
    },
    showNoActiveProjectError: () => {
      events.push("project-error");
    },
    submit: (payload: SubmitPayload, options: SubmitOptions) => {
      events.push(`submit:${payload.messages[0]?.id ?? ""}`);
      events.push(`context:${options.context.project_id}`);
    },
  });

  assert.equal(submittedDraft, true);
  assert.deepEqual(events, [
    "assistant-text:false",
    "active:h1",
    "submit:h1",
    "context:project-1",
    "input:",
    "clear-highlights:doc-1",
    "selection:",
  ]);
});

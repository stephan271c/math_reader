import "@/test/dom-test-setup";

import test from "node:test";
import assert from "node:assert/strict";
import { createElement } from "react";
import { fireEvent, render } from "@testing-library/react";

import type { Message } from "@/lib/chat-types";
import {
  PdfViewerHighlightContext,
  type PdfViewerHighlightContextValue,
} from "@/sections/pdf-viewer/pdf-viewer-highlight-context";
import { MessageList } from "./message-list";

const highlights: PdfViewerHighlightContextValue = {
  clearDocumentHighlights: () => true,
  highlightBackendDocumentRegions: async () => true,
  reserveDocumentHighlightFocus: () => ({ isCurrent: () => true }),
};

function human(id: string, text: string): Message {
  return { id, role: "user", parts: [{ type: "text", text }] };
}

function assistant(id: string, text: string): Message {
  return {
    id,
    role: "assistant",
    parts: [{ type: "text", text, state: "done" }],
  };
}

function renderList(
  overrides: Partial<Parameters<typeof MessageList>[0]> = {},
) {
  const props: Parameters<typeof MessageList>[0] = {
    canonicalMessages: [],
    chatStarted: true,
    footer: null,
    generationError: null,
    hideToolCalls: false,
    hydrateCitationTarget: async (target) => target,
    isBusy: false,
    isRunning: false,
    liveAssistant: null,
    onFork: () => undefined,
    onRegenerate: () => undefined,
    onSubmitEdit: () => undefined,
    projectDocuments: [],
    regeneration: { availability: "ineligible" },
    showBackgroundGeneration: false,
    showLoadingAssistantMessage: false,
    showReasoning: false,
    statementCitationTargetsByDocument: {},
    ...overrides,
  };
  return render(
    createElement(
      PdfViewerHighlightContext.Provider,
      { value: highlights },
      createElement(MessageList, props),
    ),
  );
}

test("renders canonical history plus one distinct running assistant overlay", () => {
  const canonical = [human("human-1", "Question"), assistant("ai-1", "Saved")];
  const view = renderList({
    canonicalMessages: canonical,
    isBusy: true,
    isRunning: true,
    liveAssistant: assistant("ai-live", "Streaming"),
  });

  assert.ok(view.getByText("Question"));
  assert.ok(view.getByText("Saved"));
  assert.ok(view.getByText("Streaming"));

  view.rerender(
    createElement(
      PdfViewerHighlightContext.Provider,
      { value: highlights },
      createElement(MessageList, {
        ...({
          canonicalMessages: canonical,
          chatStarted: true,
          footer: null,
          generationError: null,
          hideToolCalls: false,
          hydrateCitationTarget: async (target) => target,
          isBusy: true,
          isRunning: true,
          liveAssistant: assistant("ai-1", "Duplicate"),
          onFork: () => undefined,
          onRegenerate: () => undefined,
          onSubmitEdit: () => undefined,
          projectDocuments: [],
          regeneration: { availability: "ineligible" },
          showBackgroundGeneration: false,
          showLoadingAssistantMessage: false,
          showReasoning: false,
          statementCitationTargetsByDocument: {},
        } satisfies Parameters<typeof MessageList>[0]),
      }),
    ),
  );

  assert.equal(view.queryByText("Duplicate"), null);
});

test("renders an explicit background indicator without a live suffix", () => {
  const view = renderList({
    canonicalMessages: [human("human-1", "Question")],
    isBusy: true,
    isRunning: true,
    liveAssistant: null,
    showBackgroundGeneration: true,
  });

  assert.ok(view.getByText("Generating in background..."));
  assert.equal(view.queryByText("Streaming"), null);
});

test("offers regenerate only for the exact backend-eligible canonical tail", () => {
  const target = {
    humanMessageId: "human-2",
    expectedAssistantMessageId: "ai-2",
  };
  let regenerated = 0;
  const view = renderList({
    canonicalMessages: [
      human("human-1", "Earlier"),
      assistant("ai-1", "Earlier answer"),
      human("human-2", "Latest"),
      assistant("ai-2", "Latest answer"),
    ],
    regeneration: { availability: "eligible", target },
    onRegenerate: (received) => {
      assert.deepEqual(received, target);
      regenerated += 1;
    },
  });

  const buttons = view.getAllByRole("button", { name: "Regenerate response" });
  assert.equal(buttons.length, 1);
  fireEvent.click(buttons[0]);
  assert.equal(regenerated, 1);
});

test("keeps fork on canonical assistants and never exposes actions on live overlay", () => {
  const forked: string[] = [];
  const view = renderList({
    canonicalMessages: [
      human("human-1", "Question"),
      assistant("ai-1", "Saved"),
    ],
    isRunning: true,
    liveAssistant: assistant("ai-live", "Streaming"),
    onFork: (messageId) => forked.push(messageId),
  });

  const forkButtons = view.getAllByRole("button", {
    name: "Fork conversation",
  });
  assert.equal(forkButtons.length, 1);
  fireEvent.click(forkButtons[0]);
  assert.deepEqual(forked, ["ai-1"]);
});

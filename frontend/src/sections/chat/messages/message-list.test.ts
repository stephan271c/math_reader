import "@/test/dom-test-setup";

import test from "node:test";
import assert from "node:assert/strict";
import { createElement } from "react";
import { fireEvent, render, within } from "@testing-library/react";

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

test("offers regenerate only on the exact backend-approved assistant", () => {
  const target = {
    humanMessageId: "human-1",
    expectedAssistantMessageId: "ai-1",
  };
  let receivedTarget: unknown = null;
  const view = renderList({
    canonicalMessages: [
      human("human-1", "Target question"),
      assistant("ai-1", "Target answer"),
      human("human-2", "Later question"),
      assistant("ai-2", "Later answer"),
    ],
    regeneration: { availability: "eligible", target },
    onRegenerate: (received) => {
      receivedTarget = received;
    },
  });

  const buttons = view.getAllByRole("button", { name: "Regenerate response" });
  assert.equal(buttons.length, 1);
  const targetMessage = view.getByText("Target answer").closest(".group");
  const targetHuman = view.getByText("Target question").closest(".group");
  const laterHuman = view.getByText("Later question").closest(".group");
  const laterAssistant = view.getByText("Later answer").closest(".group");
  assert.ok(targetMessage instanceof HTMLElement);
  assert.ok(targetHuman instanceof HTMLElement);
  assert.ok(laterHuman instanceof HTMLElement);
  assert.ok(laterAssistant instanceof HTMLElement);
  assert.equal(
    within(targetMessage).getByRole("button", {
      name: "Regenerate response",
    }),
    buttons[0],
  );
  assert.equal(
    within(targetHuman).queryByRole("button", {
      name: "Regenerate response",
    }),
    null,
  );
  assert.equal(
    within(laterHuman).queryByRole("button", {
      name: "Regenerate response",
    }),
    null,
  );
  assert.equal(
    within(laterAssistant).queryByRole("button", {
      name: "Regenerate response",
    }),
    null,
  );
  fireEvent.click(buttons[0]);
  assert.equal(receivedTarget, target);
});

test("offers regenerate only on the exact backend-approved unanswered human", () => {
  const target = {
    humanMessageId: "human-2",
    expectedAssistantMessageId: null,
  };
  const view = renderList({
    canonicalMessages: [
      human("human-1", "Earlier question"),
      assistant("ai-1", "Earlier answer"),
      human("human-2", "Unanswered question"),
    ],
    regeneration: { availability: "eligible", target },
  });

  const buttons = view.getAllByRole("button", { name: "Regenerate response" });
  assert.equal(buttons.length, 1);
  const targetHuman = view.getByText("Unanswered question").closest(".group");
  const otherHuman = view.getByText("Earlier question").closest(".group");
  const otherAssistant = view.getByText("Earlier answer").closest(".group");
  assert.ok(targetHuman instanceof HTMLElement);
  assert.ok(otherHuman instanceof HTMLElement);
  assert.ok(otherAssistant instanceof HTMLElement);
  assert.equal(
    within(targetHuman).getByRole("button", {
      name: "Regenerate response",
    }),
    buttons[0],
  );
  assert.equal(
    within(otherHuman).queryByRole("button", {
      name: "Regenerate response",
    }),
    null,
  );
  assert.equal(
    within(otherAssistant).queryByRole("button", {
      name: "Regenerate response",
    }),
    null,
  );
});

test("renders no regenerate action when the exact canonical anchor is absent", () => {
  const answeredView = renderList({
    canonicalMessages: [
      human("human-1", "Question"),
      assistant("ai-other", "Different answer"),
    ],
    regeneration: {
      availability: "eligible",
      target: {
        humanMessageId: "human-1",
        expectedAssistantMessageId: "ai-missing",
      },
    },
  });
  assert.equal(
    answeredView.queryByRole("button", { name: "Regenerate response" }),
    null,
  );
  answeredView.unmount();

  const unansweredView = renderList({
    canonicalMessages: [human("human-other", "Different question")],
    regeneration: {
      availability: "eligible",
      target: {
        humanMessageId: "human-missing",
        expectedAssistantMessageId: null,
      },
    },
  });
  assert.equal(
    unansweredView.queryByRole("button", { name: "Regenerate response" }),
    null,
  );
});

test("keeps the busy presentation gate for an exact backend target", () => {
  const view = renderList({
    canonicalMessages: [
      human("human-1", "Question"),
      assistant("ai-1", "Answer"),
    ],
    isBusy: true,
    regeneration: {
      availability: "eligible",
      target: {
        humanMessageId: "human-1",
        expectedAssistantMessageId: "ai-1",
      },
    },
  });

  assert.equal(
    view.queryByRole("button", { name: "Regenerate response" }),
    null,
  );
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
    regeneration: {
      availability: "eligible",
      target: {
        humanMessageId: "human-1",
        expectedAssistantMessageId: "ai-live",
      },
    },
    onFork: (messageId) => forked.push(messageId),
  });

  const forkButtons = view.getAllByRole("button", {
    name: "Fork conversation",
  });
  assert.equal(forkButtons.length, 1);
  fireEvent.click(forkButtons[0]);
  assert.deepEqual(forked, ["ai-1"]);
  assert.equal(
    view.queryByRole("button", { name: "Regenerate response" }),
    null,
  );
});

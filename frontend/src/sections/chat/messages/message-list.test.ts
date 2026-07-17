import "@/test/dom-test-setup";

import { registerHooks } from "node:module";
import test, { after } from "node:test";
import assert from "node:assert/strict";
import { act, createElement } from "react";
import { fireEvent, render, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";

import type { Message } from "@/lib/chat/types";
import {
  PdfViewerHighlightContext,
  type PdfViewerHighlightContextValue,
} from "@/sections/pdf-viewer/pdf-viewer-highlight-context";
import { MessageList } from "./message-list";

const styleModuleHooks = registerHooks({
  resolve(specifier, context, nextResolve) {
    if (specifier.endsWith(".css")) {
      return {
        url: "data:text/javascript,export default {};",
        shortCircuit: true,
      };
    }
    return nextResolve(specifier, context);
  },
});

after(() => styleModuleHooks.deregister());

const highlights: PdfViewerHighlightContextValue = {
  clearTransientHighlightOwner: () => true,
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

type RenderListOptions = Readonly<{
  canonicalMessages?: Parameters<typeof MessageList>[0]["canonicalMessages"];
  chatStarted?: boolean;
  footer?: Parameters<typeof MessageList>[0]["footer"];
  generationError?: string | null;
  hideToolCalls?: boolean;
  hydrateCitationTarget?: Parameters<
    typeof MessageList
  >[0]["assistantRendering"]["hydrateCitationTarget"];
  isBusy?: boolean;
  isRunning?: boolean;
  liveAssistant?: Parameters<
    typeof MessageList
  >[0]["presentation"]["liveAssistant"];
  onFork?: Parameters<typeof MessageList>[0]["actions"]["onFork"];
  onRegenerate?: Parameters<typeof MessageList>[0]["actions"]["onRegenerate"];
  onSubmitEdit?: Parameters<typeof MessageList>[0]["actions"]["onSubmitEdit"];
  projectDocuments?: Parameters<typeof MessageList>[0]["projectDocuments"];
  regeneration?: Parameters<
    typeof MessageList
  >[0]["presentation"]["regeneration"];
  showBackgroundGeneration?: boolean;
  showLoadingAssistantMessage?: boolean;
  showReasoning?: boolean;
  statementCitationTargetsByDocument?: Parameters<
    typeof MessageList
  >[0]["assistantRendering"]["statementCitationTargetsByDocument"];
}>;

function listProps(
  options: RenderListOptions = {},
): Parameters<typeof MessageList>[0] {
  return {
    actions: {
      onFork: options.onFork ?? (() => undefined),
      onRegenerate: options.onRegenerate ?? (() => undefined),
      onSubmitEdit: options.onSubmitEdit ?? (async () => true),
    },
    assistantRendering: {
      hideToolCalls: options.hideToolCalls ?? false,
      hydrateCitationTarget:
        options.hydrateCitationTarget ?? (async (target) => target),
      showReasoning: options.showReasoning ?? false,
      statementCitationTargetsByDocument:
        options.statementCitationTargetsByDocument ?? {},
    },
    canonicalMessages: options.canonicalMessages ?? [],
    chatStarted: options.chatStarted ?? true,
    footer: options.footer ?? null,
    presentation: {
      generationError: options.generationError ?? null,
      isBusy: options.isBusy ?? false,
      isRunning: options.isRunning ?? false,
      liveAssistant: options.liveAssistant ?? null,
      regeneration: options.regeneration ?? { availability: "ineligible" },
      showBackgroundGeneration: options.showBackgroundGeneration ?? false,
      showLoadingAssistantMessage: options.showLoadingAssistantMessage ?? false,
    },
    projectDocuments: options.projectDocuments ?? [],
  };
}

function renderList(options: RenderListOptions = {}) {
  const props = listProps(options);
  return render(
    createElement(
      PdfViewerHighlightContext.Provider,
      { value: highlights },
      createElement(MessageList, props),
    ),
  );
}

async function waitForLazyMarkdown(
  view: ReturnType<typeof renderList>,
  expectedCount: number,
) {
  await waitFor(() => {
    assert.equal(
      view.container.querySelectorAll(".markdown-content").length,
      expectedCount,
    );
  });
}

test("renders canonical history plus one distinct running assistant overlay", async () => {
  const canonical = [human("human-1", "Question"), assistant("ai-1", "Saved")];
  const view = renderList({
    canonicalMessages: canonical,
    isBusy: true,
    isRunning: true,
    liveAssistant: assistant("ai-live", "Streaming"),
  });
  await waitForLazyMarkdown(view, 2);

  assert.ok(view.getByText("Question"));
  assert.ok(view.getByText("Saved"));
  assert.ok(view.getByText("Streaming"));

  await act(async () => {
    view.rerender(
      createElement(
        PdfViewerHighlightContext.Provider,
        { value: highlights },
        createElement(
          MessageList,
          listProps({
            canonicalMessages: canonical,
            isBusy: true,
            isRunning: true,
            liveAssistant: assistant("ai-1", "Duplicate"),
          }),
        ),
      ),
    );
  });
  await waitForLazyMarkdown(view, 1);

  assert.equal(view.queryByText("Duplicate"), null);
  view.unmount();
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
  view.unmount();
});

const regenerationPlacementScenarios = [
  {
    name: "assistant",
    target: {
      humanMessageId: "human-target",
      expectedAssistantMessageId: "assistant-target",
    },
    canonicalMessages: [
      human("human-target", "Target question"),
      assistant("assistant-target", "Target answer"),
      human("human-later", "Later question"),
      assistant("assistant-later", "Later answer"),
    ],
    targetText: "Target answer",
    nonTargetTexts: ["Target question", "Later question", "Later answer"],
  },
  {
    name: "unanswered human despite later canonical messages",
    target: {
      humanMessageId: "human-target",
      expectedAssistantMessageId: null,
    },
    canonicalMessages: [
      human("human-target", "Unanswered target question"),
      human("human-later", "Later question"),
      assistant("assistant-later", "Later answer"),
    ],
    targetText: "Unanswered target question",
    nonTargetTexts: ["Later question", "Later answer"],
  },
] as const;

for (const scenario of regenerationPlacementScenarios) {
  test(`offers regenerate only on the exact backend-approved ${scenario.name}`, async () => {
    let receivedTarget: unknown = null;
    const view = renderList({
      canonicalMessages: [...scenario.canonicalMessages],
      regeneration: { availability: "eligible", target: scenario.target },
      onRegenerate: (received) => {
        receivedTarget = received;
      },
    });
    await waitForLazyMarkdown(
      view,
      scenario.canonicalMessages.filter(
        (message) => message.role === "assistant",
      ).length,
    );

    const buttons = view.getAllByRole("button", {
      name: "Regenerate response",
    });
    assert.equal(buttons.length, 1);
    const targetMessage = view.getByText(scenario.targetText).closest(".group");
    assert.ok(targetMessage instanceof HTMLElement);
    assert.equal(
      within(targetMessage).getByRole("button", {
        name: "Regenerate response",
      }),
      buttons[0],
    );
    for (const nonTargetText of scenario.nonTargetTexts) {
      const nonTargetMessage = view.getByText(nonTargetText).closest(".group");
      assert.ok(nonTargetMessage instanceof HTMLElement);
      assert.equal(
        within(nonTargetMessage).queryByRole("button", {
          name: "Regenerate response",
        }),
        null,
      );
    }
    fireEvent.click(buttons[0]);
    assert.equal(receivedTarget, scenario.target);
    view.unmount();
  });
}

test("renders no regenerate action when the exact canonical anchor is absent", async () => {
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
  await waitForLazyMarkdown(answeredView, 1);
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
  unansweredView.unmount();
});

test("busy state gates edit, fork, and regeneration actions", async () => {
  let editCalls = 0;
  let forkCalls = 0;
  let regenerateCalls = 0;
  const view = renderList({
    canonicalMessages: [
      human("human-1", "Question"),
      assistant("ai-1", "Answer"),
    ],
    isBusy: true,
    onSubmitEdit: async () => {
      editCalls += 1;
      return true;
    },
    onFork: () => {
      forkCalls += 1;
    },
    onRegenerate: () => {
      regenerateCalls += 1;
    },
    regeneration: {
      availability: "eligible",
      target: {
        humanMessageId: "human-1",
        expectedAssistantMessageId: "ai-1",
      },
    },
  });
  await waitForLazyMarkdown(view, 1);

  assert.equal(
    view.queryByRole("button", { name: "Regenerate response" }),
    null,
  );
  assert.equal(view.queryByRole("button", { name: "Edit" }), null);
  assert.equal(view.queryByRole("button", { name: "Fork conversation" }), null);
  assert.equal(editCalls, 0);
  assert.equal(forkCalls, 0);
  assert.equal(regenerateCalls, 0);
  view.unmount();
});

test("offers edit only on the tail human and submits its identity", async () => {
  const user = userEvent.setup();
  let submittedEdit: { content: string; messageId: string } | null = null;
  const view = renderList({
    canonicalMessages: [
      human("human-older", "Older question"),
      human("human-tail", "Latest question"),
    ],
    onSubmitEdit: async (messageId, content) => {
      submittedEdit = { content, messageId };
      return true;
    },
  });

  const editButtons = view.getAllByRole("button", { name: "Edit" });
  assert.equal(editButtons.length, 1);
  const tailMessage = view.getByText("Latest question").closest(".group");
  assert.ok(tailMessage instanceof HTMLElement);
  assert.equal(
    within(tailMessage).getByRole("button", { name: "Edit" }),
    editButtons[0],
  );

  await user.click(editButtons[0]);
  const textbox = within(tailMessage).getByRole("textbox");
  await user.clear(textbox);
  await user.type(textbox, "Updated question");
  await user.click(
    within(tailMessage).getByRole("button", { name: "Submit edit" }),
  );

  assert.deepEqual(submittedEdit, {
    content: "Updated question",
    messageId: "human-tail",
  });
  view.unmount();
});

test("keeps fork on canonical assistants and never exposes actions on live overlay", async () => {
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
  await waitForLazyMarkdown(view, 2);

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
  view.unmount();
});

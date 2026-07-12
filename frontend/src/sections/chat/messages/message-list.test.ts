import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import { createElement } from "react";
import { register } from "node:module";
import test from "node:test";

import { act, render, type RenderResult } from "@testing-library/react";
import userEvent from "@testing-library/user-event";

import type { Message } from "@/lib/chat-types";
import { PdfViewerHighlightContext } from "@/sections/pdf-viewer/pdf-viewer-highlight-context";
import type { MessageList as MessageListComponent } from "./message-list";

const cssLoaderSource = `
export async function load(url, context, nextLoad) {
  if (url.endsWith(".css")) {
    return {
      format: "module",
      shortCircuit: true,
      source: "export default {};"
    };
  }

  return nextLoad(url, context);
}
`;

register(
  `data:text/javascript,${encodeURIComponent(cssLoaderSource)}`,
  import.meta.url,
);

type MessageListProps = Parameters<typeof MessageListComponent>[0];

async function loadMessageList(): Promise<typeof MessageListComponent> {
  const loadedModule = await import("./message-list");
  return loadedModule.MessageList;
}

const userMessage: Message = {
  id: "h1",
  role: "user",
  parts: [{ type: "text", text: "Question" }],
};

const assistantMessage: Message = {
  id: "a1",
  role: "assistant",
  parts: [{ type: "text", text: "Answer", state: "done" }],
};

const pdfHighlights = {
  clearDocumentHighlights: () => true,
  highlightBackendDocumentRegions: async () => true,
  reserveDocumentHighlightFocus: () => ({ isCurrent: () => true }),
};

function propsFixture(events: string[] = []) {
  return {
    chatStarted: true,
    footer: createElement("div"),
    hideToolCalls: false,
    hydrateCitationTarget: async (target) => target,
    isLoading: false,
    latestAssistantMessageId: "a1",
    latestHumanMessageId: "h1",
    messages: [userMessage],
    onRegenerate: () => {
      events.push("regenerate");
    },
    onFork: (messageId: string) => {
      events.push(`fork:${messageId}`);
    },
    onRetryHuman: (messageId: string) => {
      events.push(`retry:${messageId}`);
    },
    onSubmitEdit: (messageId: string, content: string) => {
      events.push(`edit:${messageId}:${content}`);
    },
    projectDocuments: [],
    showLoadingAssistantMessage: false,
    showReasoning: false,
    statementCitationTargetsByDocument: {},
  } satisfies MessageListProps;
}

test("message list uses the required user message id for edit submission", async () => {
  const MessageList = await loadMessageList();
  const events: string[] = [];
  const user = userEvent.setup();
  const view = render(createElement(MessageList, propsFixture(events)));

  await user.click(view.getByRole("button", { name: "Edit" }));
  const editor = view.getByRole("textbox");
  await user.clear(editor);
  await user.type(editor, "Edited question");
  await user.click(view.getByRole("button", { name: "Submit edit" }));

  assert.deepEqual(events, ["edit:h1:Edited question"]);
});

test("message list exposes Retry, not Regenerate, for a trailing human", async () => {
  const MessageList = await loadMessageList();
  const events: string[] = [];
  const user = userEvent.setup();
  const view = render(createElement(MessageList, propsFixture(events)));

  await user.click(view.getByRole("button", { name: "Retry response" }));

  assert.deepEqual(events, ["retry:h1"]);
  assert.equal(view.queryAllByRole("button", { name: "Refresh" }).length, 0);
});

test("message list keeps an interrupted partial and exposes inline Retry", async () => {
  const MessageList = await loadMessageList();
  const events: string[] = [];
  const user = userEvent.setup();
  const view = render(
    createElement(
      PdfViewerHighlightContext.Provider,
      { value: pdfHighlights },
      createElement(MessageList, {
        ...propsFixture(events),
        interruptedResponse: {
          humanMessageId: "h1",
          provisionalAssistantMessageId: "a1",
        },
        messages: [userMessage, assistantMessage],
      }),
    ),
  );

  assert.ok(view.getByText("Response interrupted"));
  assert.equal(view.queryByRole("button", { name: "Fork conversation" }), null);
  assert.equal(view.queryByRole("button", { name: "Refresh" }), null);
  await user.click(view.getByRole("button", { name: "Retry" }));
  assert.deepEqual(events, ["retry:h1"]);
});

test("an interrupted partial can request canonical Retry revalidation", async () => {
  const MessageList = await loadMessageList();
  const events: string[] = [];
  const user = userEvent.setup();
  const view = render(
    createElement(
      PdfViewerHighlightContext.Provider,
      { value: pdfHighlights },
      createElement(MessageList, {
        ...propsFixture(events),
        interruptedResponse: {
          humanMessageId: "h1",
          provisionalAssistantMessageId: "a1",
        },
        messages: [userMessage, assistantMessage],
      }),
    ),
  );

  assert.ok(view.getByText("Response interrupted"));
  await user.click(view.getByRole("button", { name: "Retry" }));
  assert.deepEqual(events, ["retry:h1"]);
});

test("message list exposes a fork action on a past assistant response", async () => {
  const MessageList = await loadMessageList();
  const events: string[] = [];
  const user = userEvent.setup();
  const view = render(
    createElement(
      PdfViewerHighlightContext.Provider,
      { value: pdfHighlights },
      createElement(MessageList, {
        ...propsFixture(events),
        latestAssistantMessageId: undefined,
        messages: [userMessage, assistantMessage],
      }),
    ),
  );
  await view.findByText("Answer", { selector: "p" });

  await user.click(view.getByRole("button", { name: "Fork conversation" }));

  assert.deepEqual(events, ["fork:a1"]);
  assert.equal(view.queryAllByRole("button", { name: "Refresh" }).length, 0);
});

test("message list hides actions when durable message identities are omitted", async () => {
  const MessageList = await loadMessageList();
  let view!: RenderResult;
  await act(async () => {
    view = render(
      createElement(
        PdfViewerHighlightContext.Provider,
        { value: pdfHighlights },
        createElement(MessageList, {
          ...propsFixture(),
          latestAssistantMessageId: undefined,
          latestHumanMessageId: undefined,
          messages: [userMessage, assistantMessage],
          onRetryHuman: undefined,
        }),
      ),
    );
  });
  await view.findByText("Answer", { selector: "p" });

  assert.equal(view.queryAllByRole("button", { name: "Edit" }).length, 0);
  assert.equal(
    view.queryAllByRole("button", { name: "Retry response" }).length,
    0,
  );
  assert.equal(view.queryAllByRole("button", { name: "Refresh" }).length, 0);
});

test("message list rejects blank renderable user message ids", async () => {
  const MessageList = await loadMessageList();

  assert.throws(
    () =>
      render(
        createElement(MessageList, {
          ...propsFixture(),
          messages: [{ ...userMessage, id: " " }],
        }),
      ),
    /Chat rendering invariant violated: user message is missing a stable id\./,
  );
});

test("message list keeps system messages non-renderable", async () => {
  const MessageList = await loadMessageList();
  const view = render(
    createElement(MessageList, {
      ...propsFixture(),
      messages: [
        {
          role: "system",
          parts: [{ type: "text", text: "Hidden" }],
        } as Message,
      ],
    }),
  );

  assert.equal(view.queryAllByText("Hidden").length, 0);
});

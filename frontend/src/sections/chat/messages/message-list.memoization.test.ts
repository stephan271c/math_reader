import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import { createElement, memo } from "react";
import { register } from "node:module";
import test from "node:test";

import { render } from "@testing-library/react";

import type { DocumentRead } from "@/lib/backend-api";
import type { CitationTarget } from "@/lib/chat-citation-targets";
import type { Message } from "@/lib/chat-types";
import type { MessageList as MessageListComponent } from "./message-list";

declare global {
  var __messageListRowRenderCounts: Map<string, number> | undefined;
  var __messageListMemo: typeof memo;
}

const rowMockSource = `
const memo = globalThis.__messageListMemo;

function record(messageId) {
  const counts = globalThis.__messageListRowRenderCounts;
  if (!counts) return;
  counts.set(messageId, (counts.get(messageId) ?? 0) + 1);
}

export const AssistantMessage = memo(function AssistantMessage({ message }) {
  record(message.id);
  return null;
});

export function AssistantMessageLoading() {
  return null;
}

export const HumanMessage = memo(function HumanMessage({ messageId }) {
  record(messageId);
  return null;
});
`;

globalThis.__messageListMemo = memo;

const loaderSource = `
const rowMockUrl = "data:text/javascript,${encodeURIComponent(rowMockSource)}";

export async function resolve(specifier, context, nextResolve) {
  if (
    specifier === "@/sections/chat/thread/messages/ai" ||
    specifier === "@/sections/chat/thread/messages/human"
  ) {
    return {
      url: rowMockUrl,
      shortCircuit: true
    };
  }

  return nextResolve(specifier, context);
}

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
  `data:text/javascript,${encodeURIComponent(loaderSource)}`,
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

test("message list keeps unchanged row props stable during streaming updates", async () => {
  const MessageList = await loadMessageList();
  const renderCounts = new Map<string, number>();
  const footer = createElement("div");
  const projectDocuments: DocumentRead[] = [];
  const statementCitationTargetsByDocument: Record<string, CitationTarget[]> =
    {};
  const hydrateCitationTarget = async (target: CitationTarget) => target;
  const onFork = (_messageId: string) => {};
  const onRegenerate = () => {};
  const onSubmitEdit = (_messageId: string, _content: string) => {};
  const human: Message = userMessage;
  const previousAssistant: Message = {
    id: "a1",
    role: "assistant",
    parts: [],
  };
  const streamingAssistant: Message = {
    id: "a2",
    role: "assistant",
    parts: [],
  };
  const baseProps = {
    chatStarted: true,
    footer,
    hideToolCalls: false,
    hydrateCitationTarget,
    isLoading: true,
    latestAssistantMessageId: "a2",
    latestHumanMessageId: "h1",
    messages: [human, previousAssistant, streamingAssistant],
    onFork,
    onRegenerate,
    onSubmitEdit,
    projectDocuments,
    showLoadingAssistantMessage: false,
    showReasoning: false,
    statementCitationTargetsByDocument,
  } satisfies MessageListProps;

  globalThis.__messageListRowRenderCounts = renderCounts;
  try {
    const view = render(createElement(MessageList, baseProps));

    assert.deepEqual(Object.fromEntries(renderCounts), {
      h1: 1,
      a1: 1,
      a2: 1,
    });

    view.rerender(
      createElement(MessageList, {
        ...baseProps,
        messages: [
          human,
          previousAssistant,
          {
            ...streamingAssistant,
            parts: [],
          },
        ],
      }),
    );

    assert.deepEqual(Object.fromEntries(renderCounts), {
      h1: 1,
      a1: 1,
      a2: 2,
    });
  } finally {
    globalThis.__messageListRowRenderCounts = undefined;
  }
});

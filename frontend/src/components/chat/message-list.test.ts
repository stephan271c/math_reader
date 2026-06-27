import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import { createElement } from "react";
import { register } from "node:module";
import test from "node:test";

import { render } from "@testing-library/react";
import userEvent from "@testing-library/user-event";

import type { Message } from "@/lib/chat-types";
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
  const module = await import("./message-list");
  return module.MessageList;
}

const userMessage: Message = {
  id: "h1",
  role: "user",
  parts: [{ type: "text", text: "Question" }],
};

function propsFixture(events: string[] = []) {
  return {
    assistantTextReceived: true,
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
    onSubmitEdit: (messageId: string, content: string) => {
      events.push(`edit:${messageId}:${content}`);
    },
    projectDocuments: [],
    showReasoning: false,
    showStalledStreamIndicator: false,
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
        { role: "system", parts: [{ type: "text", text: "Hidden" }] } as Message,
      ],
    }),
  );

  assert.equal(view.queryByText("Hidden"), null);
});

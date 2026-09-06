import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import test from "node:test";
import { act, createElement } from "react";
import { render } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import {
  AssistantRuntimeProvider,
  ThreadPrimitive,
  useLocalRuntime,
  type ChatModelAdapter,
} from "@assistant-ui/react";

import type { HumanChatMessage } from "@/lib/chat/types";
import { ensureCssModuleHooks } from "@/test/module-hooks";
import { HumanMessage } from "./human";

ensureCssModuleHooks();

const inertChatModel = {
  async run() {
    return { content: [] };
  },
} satisfies ChatModelAdapter;

function HumanMessageHarness({ message }: { message: HumanChatMessage }) {
  const runtime = useLocalRuntime(inertChatModel, {
    initialMessages: [
      {
        content: "Compare these",
        id: message.id,
        role: "user",
      },
    ],
  });
  const RuntimeHumanMessage = () =>
    createElement(HumanMessage, {
      isLoading: false,
      message,
      messageId: message.id,
    });
  const RuntimeMessages = () => (
    <ThreadPrimitive.Messages>
      {({ message }) =>
        message.role === "user" ? <RuntimeHumanMessage /> : null
      }
    </ThreadPrimitive.Messages>
  );

  return createElement(
    AssistantRuntimeProvider,
    { runtime },
    createElement(
      ThreadPrimitive.Root,
      null,
      createElement(
        ThreadPrimitive.Viewport,
        null,
        createElement(RuntimeMessages),
      ),
    ),
  );
}

test("persisted attachment snapshots are grouped above the human message and remain read-only", async () => {
  const message: HumanChatMessage = {
    id: "human-1",
    role: "user",
    parts: [{ type: "text", text: "Compare these" }],
    metadata: {
      selections: [
        {
          document_id: "doc-a",
          document_title: "Paper A",
          pages: [{ page_index: 0, rects: [] }],
          text: "Resolved selection A",
          selected_text: "Selection A",
          comment: "Explain the notation",
        },
        {
          document_id: "doc-b",
          document_title: "Paper B",
          pages: [{ page_index: 2, rects: [] }],
          text: "Selection B",
        },
      ],
      chat_annotations: [
        {
          id: "annotation-1",
          source_message_id: "assistant-1",
          source_role: "assistant",
          selected_text: "Quoted response",
          comment: "Compare this too",
          locator: { body_index: 0, start: 0, end: 15 },
        },
      ],
    },
  };
  const view = render(createElement(HumanMessageHarness, { message }));
  const badge = await view.findByRole("button", {
    name: "2 selections",
  });
  assert.ok(view.getByRole("button", { name: "1 chat annotation" }));
  const bubble = view.getByText("Compare these", { selector: "p" });
  assert.ok(
    badge.compareDocumentPosition(bubble) & Node.DOCUMENT_POSITION_FOLLOWING,
  );
  await userEvent.setup().hover(badge);
  assert.equal(badge.getAttribute("aria-expanded"), "true");
  assert.ok(await view.findByText("Selection A"));
  assert.ok(view.getByText("Selection B"));
  assert.ok(view.getByText("Explain the notation"));
  assert.ok(view.getByText("No comment"));
  assert.match(document.body.textContent ?? "", /Paper A.*page 1/);
  assert.match(document.body.textContent ?? "", /Paper B.*page 3/);
  assert.equal(view.queryByRole("button", { name: /Remove selection/ }), null);
  await userEvent.setup().keyboard("{Escape}");
  await act(async () => {
    view.unmount();
    await new Promise((resolve) => setTimeout(resolve, 0));
  });
});

test("quote-only human messages show both identical entries through one badge without an empty bubble", async () => {
  const selection = {
    document_id: "doc-a",
    document_title: "Paper A",
    pages: [{ page_index: 0, rects: [] }],
    text: "Repeated selection",
  };
  const message: HumanChatMessage = {
    id: "human-duplicates",
    role: "user",
    parts: [{ type: "text", text: "" }],
    metadata: { selections: [selection, selection] },
  };
  const view = render(createElement(HumanMessageHarness, { message }));
  assert.equal(view.container.querySelector("p"), null);
  const badge = await view.findByRole("button", {
    name: "2 selections",
  });
  await userEvent.setup().hover(badge);
  assert.equal((await view.findAllByText("Repeated selection")).length, 2);
  await userEvent.setup().keyboard("{Escape}");
  await act(async () => {
    view.unmount();
    await new Promise((resolve) => setTimeout(resolve, 0));
  });
});

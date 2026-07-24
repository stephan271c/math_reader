import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import test from "node:test";
import { createElement } from "react";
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

test("persisted human messages render one immutable sent card per plural selection", async () => {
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
          text: "Selection A",
        },
        {
          document_id: "doc-b",
          document_title: "Paper B",
          pages: [{ page_index: 2, rects: [] }],
          text: "Selection B",
        },
      ],
    },
  };
  const view = render(createElement(HumanMessageHarness, { message }));

  const sentCards = await view.findAllByRole("button", {
    name: /Selection sent/,
  });
  assert.equal(sentCards.length, 2);
  assert.match(view.container.textContent ?? "", /Paper A, page 1/);
  assert.match(view.container.textContent ?? "", /Paper B, page 3/);
  assert.equal(view.queryByRole("button", { name: "Clear" }), null);

  await userEvent.setup().click(sentCards[1]!);
  assert.equal(sentCards[1]?.getAttribute("aria-expanded"), "true");
  assert.ok(await view.findByText("Selection B", { selector: "p" }));
});

test("identical sent selections render without serializing their content", async (t) => {
  const selection = {
    document_id: "doc-a",
    document_title: "Paper A",
    pages: [{ page_index: 0, rects: [] }],
    text: "Repeated selection",
  };
  Object.defineProperty(selection, "toJSON", {
    value() {
      throw new Error(
        "selection content must not be serialized while rendering",
      );
    },
  });
  const duplicateKeyWarnings: unknown[][] = [];
  const originalConsoleError = console.error;
  console.error = (...args: unknown[]) => {
    if (args.some((arg) => String(arg).includes("same key"))) {
      duplicateKeyWarnings.push(args);
    }
    originalConsoleError(...args);
  };
  t.after(() => {
    console.error = originalConsoleError;
  });
  const message: HumanChatMessage = {
    id: "human-duplicates",
    role: "user",
    parts: [{ type: "text", text: "Compare these" }],
    metadata: { selections: [selection, selection] },
  };

  const view = render(createElement(HumanMessageHarness, { message }));
  const sentCards = await view.findAllByRole("button", {
    name: /Selection sent/,
  });

  assert.equal(sentCards.length, 2);
  assert.equal(duplicateKeyWarnings.length, 0);
  assert.deepEqual(
    sentCards.map((card) => card.textContent),
    ["Selection sentPaper A, page 1", "Selection sentPaper A, page 1"],
  );
  assert.equal(
    (await view.findAllByText("Repeated selection", { selector: "p" })).length,
    2,
  );
  view.unmount();
});

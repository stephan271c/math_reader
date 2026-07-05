import assert from "node:assert/strict";
import test from "node:test";

import type { Message } from "@/lib/chat-types";
import {
  latestRenderableMessageId,
  requireRenderableMessageId,
} from "./renderable-message-id";

type RenderableTestMessage = Extract<
  Message,
  { role: "assistant" | "user" }
>;

const userMessage: Message = {
  id: "h1",
  role: "user",
  parts: [{ type: "text", text: "Question" }],
};

const assistantMessage: Message = {
  id: "a1",
  role: "assistant",
  parts: [{ type: "text", text: "Answer" }],
};

function messageWithId(
  role: "assistant" | "user",
  id: unknown,
): RenderableTestMessage {
  return {
    id,
    role,
    parts: [{ type: "text", text: "Content" }],
  } as RenderableTestMessage;
}

test("requireRenderableMessageId returns stable user and assistant ids", () => {
  assert.equal(requireRenderableMessageId(userMessage), "h1");
  assert.equal(requireRenderableMessageId(assistantMessage), "a1");
});

test("requireRenderableMessageId rejects missing and blank ids", () => {
  for (const id of [undefined, null, "", "   "]) {
    assert.throws(
      () => requireRenderableMessageId(messageWithId("user", id)),
      /Chat rendering invariant violated: user message is missing a stable id\./,
    );
    assert.throws(
      () => requireRenderableMessageId(messageWithId("assistant", id)),
      /Chat rendering invariant violated: assistant message is missing a stable id\./,
    );
  }
});

test("latestRenderableMessageId requires the latest matching role id instead of falling back", () => {
  assert.throws(
    () =>
      latestRenderableMessageId(
        [
          assistantMessage,
          userMessage,
          messageWithId("assistant", "   "),
        ],
        "assistant",
      ),
    /Chat rendering invariant violated: assistant message is missing a stable id\./,
  );

  assert.throws(
    () =>
      latestRenderableMessageId(
        [userMessage, assistantMessage, messageWithId("user", undefined)],
        "user",
      ),
    /Chat rendering invariant violated: user message is missing a stable id\./,
  );
});

test("latestRenderableMessageId returns undefined when the role is absent", () => {
  assert.equal(latestRenderableMessageId([userMessage], "assistant"), undefined);
  assert.equal(
    latestRenderableMessageId([assistantMessage], "user"),
    undefined,
  );
});

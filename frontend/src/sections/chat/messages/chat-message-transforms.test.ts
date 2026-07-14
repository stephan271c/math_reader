import assert from "node:assert/strict";
import test from "node:test";

import type { Message } from "@/lib/chat/types";
import { chatMessageTail, contentToString } from "./chat-message-transforms";

const human: Message = {
  id: "h1",
  role: "user",
  parts: [{ type: "text", text: "Hi" }],
};
const assistant: Message = {
  id: "a1",
  role: "assistant",
  parts: [{ type: "text", text: "Hello" }],
};

test("contentToString joins only text parts", () => {
  assert.equal(
    contentToString({
      id: "a2",
      role: "assistant",
      parts: [
        { type: "reasoning", text: "Hidden", state: "done" },
        { type: "text", text: "Hello" },
        { type: "text", text: " world" },
      ],
    }),
    "Hello world",
  );
});

test("chatMessageTail returns the latest canonical human and assistant pair", () => {
  assert.deepEqual(chatMessageTail([human, assistant]), {
    assistant,
    human,
  });
  assert.deepEqual(chatMessageTail([human]), {
    assistant: null,
    human,
  });
});

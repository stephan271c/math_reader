import assert from "node:assert/strict";
import test from "node:test";

import { contentToString } from "./chat-message-transforms";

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

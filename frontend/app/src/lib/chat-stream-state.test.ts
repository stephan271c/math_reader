import test from "node:test";
import assert from "node:assert/strict";

import type { Message } from "./chat-types";
import {
  appendAssistantText,
  ensureAssistantMessage,
  finalizeAssistantMessage,
  hasVisibleStreamOutput,
  upsertStep,
} from "./chat-stream-state";

test("chat stream state keeps tool steps before final assistant text", () => {
  const human: Message = { id: "h1", type: "human", content: "Use tools" };
  let messages: Message[] = [human];

  messages = upsertStep(messages, "tool-1", "Listing documents", "in_progress");
  messages = upsertStep(messages, "tool-1", "Listing documents", "completed");
  messages = ensureAssistantMessage(messages, "ai-1");
  messages = appendAssistantText(messages, "ai-1", "Done.");

  assert.deepEqual(
    messages.map((message) => message.type),
    ["human", "tool", "ai"],
  );
  assert.equal(messages[1].content, "Completed");
  assert.equal(messages[2].content, "Done.");
});

test("chat stream state creates and reconciles assistant text without message_start", () => {
  let messages: Message[] = [{ id: "h1", type: "human", content: "Hi" }];

  messages = appendAssistantText(messages, "temporary-ai", "Hello");
  messages = appendAssistantText(messages, "temporary-ai", " there");
  messages = finalizeAssistantMessage(messages, "temporary-ai", "final-ai", "Hello there");

  assert.equal(messages.length, 2);
  assert.equal(messages[1].id, "final-ai");
  assert.equal(messages[1].content, "Hello there");
});

test("chat stream state treats tool progress and assistant text as visible output", () => {
  const human: Message = { id: "h1", type: "human", content: "Use tools" };
  assert.equal(hasVisibleStreamOutput([human]), false);

  const withTool = upsertStep([human], "tool-1", "Reading document", "in_progress");
  assert.equal(hasVisibleStreamOutput(withTool.slice(1)), true);

  const withText = appendAssistantText([human], "ai-1", "A");
  assert.equal(hasVisibleStreamOutput(withText.slice(1)), true);
});

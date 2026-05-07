import test from "node:test";
import assert from "node:assert/strict";

import type { Message } from "./chat-types";
import {
  appendAssistantText,
  ensureAssistantMessage,
  finalizeAssistantMessage,
  hasAssistantTextOutput,
  removeMessageAndFollowing,
  replaceHumanMessageAndRemoveFollowing,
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
  messages = finalizeAssistantMessage(
    messages,
    "temporary-ai",
    "final-ai",
    "Hello there",
  );

  assert.equal(messages.length, 2);
  assert.equal(messages[1].id, "final-ai");
  assert.equal(messages[1].content, "Hello there");
});

test("chat stream state only treats assistant text as answer output", () => {
  const human: Message = { id: "h1", type: "human", content: "Use tools" };
  assert.equal(hasAssistantTextOutput([human]), false);

  const withTool = upsertStep(
    [human],
    "tool-1",
    "Reading document",
    "in_progress",
  );
  assert.equal(hasAssistantTextOutput(withTool.slice(1)), false);

  const withText = appendAssistantText([human], "ai-1", "A");
  assert.equal(hasAssistantTextOutput(withText.slice(1)), true);
});

test("chat stream state removes stale assistant output for rerun", () => {
  const messages: Message[] = [
    { id: "h1", type: "human", content: "Hi" },
    { id: "a1", type: "ai", content: "Old answer" },
  ];

  assert.deepEqual(removeMessageAndFollowing(messages, "a1"), [
    { id: "h1", type: "human", content: "Hi" },
  ]);
});

test("chat stream state replaces edited human message and removes following output", () => {
  const messages: Message[] = [
    { id: "h1", type: "human", content: "Original" },
    {
      id: "tool-1",
      type: "tool",
      name: "Tool",
      tool_call_id: "tool-1",
      content: "Completed",
    },
    { id: "a1", type: "ai", content: "Old answer" },
  ];

  assert.deepEqual(
    replaceHumanMessageAndRemoveFollowing(messages, "h1", "Edited"),
    [{ id: "h1", type: "human", content: "Edited" }],
  );
});

import test from "node:test";
import assert from "node:assert/strict";

import type { Message } from "./chat-types";
import {
  contentToString,
  hasAssistantTextOutput,
  removeMessageAndFollowing,
  replaceHumanMessageAndRemoveFollowing,
  upsertStreamingAssistantMessage,
} from "./chat-stream-state";

const human: Message = {
  id: "h1",
  role: "user",
  parts: [{ type: "text", text: "Hi" }],
};

test("chat stream state upserts streaming assistant snapshots", () => {
  let messages: Message[] = [human];

  messages = upsertStreamingAssistantMessage(messages, {
    id: "a1",
    role: "assistant",
    parts: [{ type: "text", text: "Hel", state: "streaming" }],
  });
  messages = upsertStreamingAssistantMessage(messages, {
    id: "a1",
    role: "assistant",
    parts: [{ type: "text", text: "Hello", state: "done" }],
  });

  assert.equal(messages.length, 2);
  assert.equal(contentToString(messages[1]), "Hello");
});

test("chat stream state only treats assistant text as answer output", () => {
  assert.equal(hasAssistantTextOutput([human]), false);

  const withTool: Message = {
    id: "a1",
    role: "assistant",
    parts: [
      { type: "step-start" },
      {
        type: "tool-list_scoped_documents",
        toolCallId: "call-1",
        state: "input-available",
        input: {},
      },
    ],
  };
  assert.equal(hasAssistantTextOutput([withTool]), false);

  const withText: Message = {
    id: "a2",
    role: "assistant",
    parts: [{ type: "text", text: "A" }],
  };
  assert.equal(hasAssistantTextOutput([withText]), true);
});

test("chat stream state removes stale assistant output for rerun", () => {
  const messages: Message[] = [
    human,
    { id: "a1", role: "assistant", parts: [{ type: "text", text: "Old answer" }] },
  ];

  assert.deepEqual(removeMessageAndFollowing(messages, "a1"), [human]);
});

test("chat stream state replaces edited human message and removes following output", () => {
  const messages: Message[] = [
    { id: "h1", role: "user", parts: [{ type: "text", text: "Original" }] },
    {
      id: "a1",
      role: "assistant",
      parts: [
        { type: "step-start" },
        { type: "text", text: "Old answer" },
      ],
    },
  ];

  assert.deepEqual(
    replaceHumanMessageAndRemoveFollowing(messages, "h1", "Edited"),
    [{ id: "h1", role: "user", parts: [{ type: "text", text: "Edited" }] }],
  );
});

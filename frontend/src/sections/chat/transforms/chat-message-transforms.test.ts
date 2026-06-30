import test from "node:test";
import assert from "node:assert/strict";

import type { Message } from "@/lib/chat-types";
import {
  appendOrReplaceHumanMessage,
  applyStreamingAssistantSnapshot,
  contentToString,
  hasAssistantTextOutput,
  planEditMessages,
  planRerunMessages,
  prepareSubmittedHumanMessage,
  removeMessageAndFollowing,
  replaceHumanMessageAndRemoveFollowing,
  upsertStreamingAssistantMessage,
} from "./chat-message-transforms";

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

test("chat stream state leaves empty assistant stream snapshots unchanged", () => {
  const messages: Message[] = [human];

  const next = applyStreamingAssistantSnapshot(messages, {
    id: "a-empty",
    role: "assistant",
    parts: [],
  });

  assert.equal(next, messages);
});

test("chat stream state prepares submitted human messages", () => {
  assert.deepEqual(
    prepareSubmittedHumanMessage({
      id: "h2",
      role: "user",
      parts: [{ type: "text", text: "  Hi there  " }],
    }),
    {
      humanMessage: {
        id: "h2",
        role: "user",
        parts: [{ type: "text", text: "  Hi there  " }],
      },
      pendingMessages: [
        {
          id: "h2",
          role: "user",
          parts: [{ type: "text", text: "  Hi there  " }],
        },
      ],
      trimmedMessage: "Hi there",
    },
  );
});

test("chat stream state ignores blank submitted human messages", () => {
  assert.equal(
    prepareSubmittedHumanMessage({
      id: "h2",
      role: "user",
      parts: [{ type: "text", text: "   " }],
    }),
    null,
  );
});

test("chat stream state rejects non-human submit messages", () => {
  assert.throws(
    () =>
      prepareSubmittedHumanMessage({
        id: "a1",
        role: "assistant",
        parts: [{ type: "text", text: "Answer" }],
      }),
    /Cannot submit chat run: user message is required\./,
  );
});

test("chat stream state appends or replaces human messages", () => {
  const first = appendOrReplaceHumanMessage([], human);
  assert.deepEqual(first, [human]);

  const replacement: Message = {
    ...human,
    parts: [{ type: "text", text: "Updated" }],
  };
  assert.deepEqual(appendOrReplaceHumanMessage(first, replacement), [
    replacement,
  ]);
});

test("chat stream state only treats assistant text as answer output", () => {
  assert.equal(hasAssistantTextOutput([human]), false);

  const withTool: Message = {
    id: "a1",
    role: "assistant",
    parts: [
      { type: "step-start" },
      {
        type: "tool-list_project_documents",
        toolCallId: "call-1",
        state: "input-available",
        input: {},
      },
    ],
  };
  assert.equal(hasAssistantTextOutput([withTool]), false);

  const withMarkdownReadTool: Message = {
    id: "a-read",
    role: "assistant",
    parts: [
      { type: "step-start" },
      {
        type: "tool-read_file",
        toolCallId: "call-read",
        state: "output-available",
        input: { document_id: "doc-1", offset: 1, limit: 2 },
        output: {
          document_id: "doc-1",
          title: "Paper",
          content_type: "ocr_markdown",
          line_numbering: "1-indexed",
          offset: 1,
          limit: 2,
          total_lines: 3,
          start_line: 1,
          end_line: 2,
          has_more: true,
          next_offset: 3,
          truncated_by: "line_limit",
          text: "00001 | Alpha\n00002 | Beta",
        },
      },
    ],
  };
  assert.equal(hasAssistantTextOutput([withMarkdownReadTool]), false);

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
    {
      id: "a1",
      role: "assistant",
      parts: [{ type: "text", text: "Old answer" }],
    },
  ];

  assert.deepEqual(removeMessageAndFollowing(messages, "a1"), [human]);
});

test("chat stream state plans rerun rollback state", () => {
  const messages: Message[] = [
    human,
    {
      id: "a1",
      role: "assistant",
      parts: [{ type: "text", text: "Old answer" }],
    },
  ];

  assert.deepEqual(planRerunMessages(messages, "a1"), {
    nextMessages: [human],
    rollbackMessages: messages,
  });
});

test("chat stream state rejects missing rerun target", () => {
  assert.throws(
    () => removeMessageAndFollowing([human], "missing"),
    /Cannot rerun chat message: assistant message "missing" is not in current state\./,
  );
});

test("chat stream state rejects non-assistant rerun target", () => {
  assert.throws(
    () => removeMessageAndFollowing([human], "h1"),
    /Cannot rerun chat message: assistant message "h1" is not in current state\./,
  );
});

test("chat stream state replaces edited human message and removes following output", () => {
  const messages: Message[] = [
    { id: "h1", role: "user", parts: [{ type: "text", text: "Original" }] },
    {
      id: "a1",
      role: "assistant",
      parts: [{ type: "step-start" }, { type: "text", text: "Old answer" }],
    },
  ];

  assert.deepEqual(
    replaceHumanMessageAndRemoveFollowing(messages, "h1", "Edited"),
    [{ id: "h1", role: "user", parts: [{ type: "text", text: "Edited" }] }],
  );
});

test("chat stream state plans edit rollback state", () => {
  const messages: Message[] = [
    { id: "h1", role: "user", parts: [{ type: "text", text: "Original" }] },
    {
      id: "a1",
      role: "assistant",
      parts: [{ type: "text", text: "Old answer" }],
    },
  ];

  assert.deepEqual(planEditMessages(messages, "h1", "  Edited  "), {
    nextMessages: [
      { id: "h1", role: "user", parts: [{ type: "text", text: "Edited" }] },
    ],
    rollbackMessages: messages,
    trimmedMessage: "Edited",
  });
});

test("chat stream state skips blank edit messages", () => {
  assert.equal(planEditMessages([human], "h1", "   "), null);
});

test("chat stream state rejects missing edit target", () => {
  assert.throws(
    () => replaceHumanMessageAndRemoveFollowing([human], "missing", "Edited"),
    /Cannot edit chat message: user message "missing" is not in current state\./,
  );
});

test("chat stream state rejects non-human edit target", () => {
  const assistant: Message = {
    id: "a1",
    role: "assistant",
    parts: [{ type: "text", text: "Old answer" }],
  };

  assert.throws(
    () =>
      replaceHumanMessageAndRemoveFollowing([human, assistant], "a1", "Edited"),
    /Cannot edit chat message: user message "a1" is not in current state\./,
  );
});

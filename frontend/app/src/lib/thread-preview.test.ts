import test from "node:test";
import assert from "node:assert/strict";
import type { ChatThread } from "./chat-types";

import { threadPreview } from "./thread-preview";

function thread(overrides: Partial<ChatThread>): ChatThread {
  return {
    id: "thread-123",
    thread_id: "thread-123",
    project_id: "project-1",
    title: null,
    document_ids: [],
    preview: null,
    created_at: "2026-04-25T00:00:00.000Z",
    updated_at: "2026-04-25T00:00:00.000Z",
    ...overrides,
  };
}

test("threadPreview prefers backend preview text", () => {
  assert.equal(threadPreview(thread({ preview: "First question" })), "First question");
});

test("threadPreview falls back to title", () => {
  assert.equal(threadPreview(thread({ title: "Named thread" })), "Named thread");
});

test("threadPreview falls back to thread id", () => {
  assert.equal(threadPreview(thread({})), "thread-123");
});

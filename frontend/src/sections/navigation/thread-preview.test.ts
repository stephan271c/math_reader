import test from "node:test";
import assert from "node:assert/strict";

import type { ChatThread } from "@/lib/chat/types";
import { canonicalThreadId } from "@/lib/chat/canonical-thread-id";
import { threadPreview } from "./thread-preview";

function thread(overrides: Partial<ChatThread>): ChatThread {
  return {
    id: canonicalThreadId("thread-123"),
    project_id: "project-1",
    title: "Named thread",
    preview: null,
    created_at: "2026-04-25T00:00:00.000Z",
    updated_at: "2026-04-25T00:00:00.000Z",
    workspaceState: {
      activeDocumentId: null,
      openDocumentIds: [],
      pageByDocumentId: {},
      schemaVersion: 1,
    },
    ...overrides,
  };
}

test("threadPreview prefers backend preview text", () => {
  assert.equal(
    threadPreview(thread({ preview: "First question" })),
    "First question",
  );
});

test("threadPreview falls back to title", () => {
  assert.equal(threadPreview(thread({})), "Named thread");
});

test("threadPreview falls back to thread id", () => {
  assert.equal(threadPreview(thread({ title: "" })), "thread-123");
});

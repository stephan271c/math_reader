import test from "node:test";
import assert from "node:assert/strict";

import {
  removeChatAnchorsForThreadFromCache,
  type ChatAnchorsByDocument,
} from "./chat-anchor-cache";
import type { DocumentChatAnchorRead } from "./backend-api";

function anchor(id: string, threadId: string): DocumentChatAnchorRead {
  return {
    id,
    document_id: "doc-1",
    thread_id: threadId,
    message_id: null,
    selected_text: null,
    pages: [],
    created_at: "2026-01-01T00:00:00Z",
    updated_at: "2026-01-01T00:00:00Z",
  };
}

test("removeChatAnchorsForThreadFromCache removes deleted thread anchors across document aliases", () => {
  const keep = anchor("anchor-keep", "thread-keep");
  const removeOne = anchor("anchor-remove-1", "thread-delete");
  const removeTwo = anchor("anchor-remove-2", "thread-delete");
  const cache: ChatAnchorsByDocument = {
    "backend-doc": [removeOne, keep],
    "viewer-doc": [removeTwo],
    "other-doc": [keep],
  };

  const next = removeChatAnchorsForThreadFromCache(cache, "thread-delete");

  assert.deepEqual(next["backend-doc"], [keep]);
  assert.deepEqual(next["viewer-doc"], []);
  assert.deepEqual(next["other-doc"], [keep]);
});

test("removeChatAnchorsForThreadFromCache preserves cache identity when unchanged", () => {
  const cache: ChatAnchorsByDocument = {
    "backend-doc": [anchor("anchor-keep", "thread-keep")],
  };

  assert.equal(
    removeChatAnchorsForThreadFromCache(cache, "thread-delete"),
    cache,
  );
});

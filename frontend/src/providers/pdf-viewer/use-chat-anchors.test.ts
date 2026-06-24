import test from "node:test";
import assert from "node:assert/strict";

import type { DocumentChatAnchorRead } from "@/lib/backend-api";
import { refreshChatAnchorsWhenCurrent } from "./use-chat-anchors";

function anchor(id: string): DocumentChatAnchorRead {
  return {
    created_at: "2026-01-01T00:00:00Z",
    document_id: "doc-1",
    id,
    message_id: null,
    pages: [],
    selected_text: null,
    thread_id: "thread-1",
    updated_at: "2026-01-01T00:00:00Z",
  };
}

test("chat anchor refresh skips loading anchors when ownership is already stale", async () => {
  let loadCount = 0;
  let applyCount = 0;

  await refreshChatAnchorsWhenCurrent({
    applyAnchors: () => {
      applyCount += 1;
    },
    backendDocumentId: "doc-1",
    isCurrent: () => false,
    listAnchors: async () => {
      loadCount += 1;
      return [anchor("anchor-1")];
    },
    onError: () => undefined,
  });

  assert.equal(loadCount, 0);
  assert.equal(applyCount, 0);
});

test("chat anchor refresh skips applying anchors when ownership changes while loading", async () => {
  let current = true;
  let applyCount = 0;
  const anchors = [anchor("anchor-1")];

  await refreshChatAnchorsWhenCurrent({
    applyAnchors: () => {
      applyCount += 1;
    },
    backendDocumentId: "doc-1",
    isCurrent: () => current,
    listAnchors: async () => {
      current = false;
      return anchors;
    },
    onError: () => undefined,
  });

  assert.equal(applyCount, 0);
});

test("chat anchor refresh skips stale load errors after ownership changes", async () => {
  let current = true;
  let errorCount = 0;

  await refreshChatAnchorsWhenCurrent({
    applyAnchors: () => undefined,
    backendDocumentId: "doc-1",
    isCurrent: () => current,
    listAnchors: async () => {
      current = false;
      throw new Error("old project failed late");
    },
    onError: () => {
      errorCount += 1;
    },
  });

  assert.equal(errorCount, 0);
});

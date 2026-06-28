import test from "node:test";
import assert from "node:assert/strict";
import { QueryClient } from "@tanstack/react-query";

import type { DocumentChatAnchorRead } from "./backend-api";
import {
  isDocumentChatAnchorsQueryKey,
  removeChatAnchorsForThreadFromCachedDocuments,
  removeChatAnchorsForThreadFromDocument,
} from "./chat-anchor-cache";
import { queryKeys } from "./query-keys";

function anchor(
  id: string,
  threadId: string,
  documentId = "doc-1",
): DocumentChatAnchorRead {
  return {
    id,
    document_id: documentId,
    thread_id: threadId,
    message_id: null,
    selected_text: null,
    pages: [],
    created_at: "2026-01-01T00:00:00Z",
    updated_at: "2026-01-01T00:00:00Z",
  };
}

test("removeChatAnchorsForThreadFromDocument removes deleted thread anchors from one document", () => {
  const keep = anchor("anchor-keep", "thread-keep");
  const remove = anchor("anchor-remove", "thread-delete");

  assert.deepEqual(
    removeChatAnchorsForThreadFromDocument([remove, keep], "thread-delete"),
    [keep],
  );
});

test("removeChatAnchorsForThreadFromDocument preserves cache identity when unchanged", () => {
  const anchors = [anchor("anchor-keep", "thread-keep")];

  assert.equal(
    removeChatAnchorsForThreadFromDocument(anchors, "thread-delete"),
    anchors,
  );
});

test("isDocumentChatAnchorsQueryKey only matches chat-anchor document queries for the api url", () => {
  assert.equal(
    isDocumentChatAnchorsQueryKey(
      queryKeys.documentChatAnchors("http://api.test", "doc-1"),
      "http://api.test",
    ),
    true,
  );
  assert.equal(
    isDocumentChatAnchorsQueryKey(
      queryKeys.documentStatementCatalog("http://api.test", "doc-1"),
      "http://api.test",
    ),
    false,
  );
  assert.equal(
    isDocumentChatAnchorsQueryKey(
      queryKeys.documentChatAnchors("http://other-api.test", "doc-1"),
      "http://api.test",
    ),
    false,
  );
});

test("removeChatAnchorsForThreadFromCachedDocuments patches only matching document anchor queries", () => {
  const queryClient = new QueryClient();
  const apiUrl = "http://api.test";
  const keep = anchor("anchor-keep", "thread-keep");
  const removeOne = anchor("anchor-remove-1", "thread-delete", "doc-1");
  const removeTwo = anchor("anchor-remove-2", "thread-delete", "doc-2");

  queryClient.setQueryData(queryKeys.documentChatAnchors(apiUrl, "doc-1"), [
    removeOne,
    keep,
  ]);
  queryClient.setQueryData(queryKeys.documentChatAnchors(apiUrl, "doc-2"), [
    removeTwo,
  ]);
  const unrelatedKey = ["backend", apiUrl, "documents", "doc-1", "metadata"];
  queryClient.setQueryData(unrelatedKey, { preserved: true });
  queryClient.setQueryData(
    queryKeys.documentChatAnchors("http://other-api.test", "doc-1"),
    [anchor("other-api-anchor", "thread-delete")],
  );

  removeChatAnchorsForThreadFromCachedDocuments(
    queryClient,
    apiUrl,
    "thread-delete",
  );

  assert.deepEqual(
    queryClient.getQueryData(queryKeys.documentChatAnchors(apiUrl, "doc-1")),
    [keep],
  );
  assert.deepEqual(
    queryClient.getQueryData(queryKeys.documentChatAnchors(apiUrl, "doc-2")),
    [],
  );
  assert.deepEqual(
    queryClient.getQueryData(unrelatedKey),
    { preserved: true },
  );
  assert.deepEqual(
    queryClient.getQueryData(
      queryKeys.documentChatAnchors("http://other-api.test", "doc-1"),
    ),
    [anchor("other-api-anchor", "thread-delete")],
  );
});

import test from "node:test";
import assert from "node:assert/strict";
import { QueryClient, QueryObserver } from "@tanstack/react-query";

import type { DocumentChatAnchorRead } from "@/lib/api/backend";
import { canonicalThreadId } from "@/lib/chat/canonical-thread-id";
import {
  invalidateChatAnchorMutationScope,
  removeChatAnchorsForThreadFromCachedDocuments,
  removeChatAnchorsForThreadFromDocument,
  upsertChatAnchorInDocument,
} from "@/lib/chat/threads/anchor-cache";
import { queryKeys } from "@/lib/query-keys";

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
    selection_index: null,
    pages: [],
    created_at: "2026-01-01T00:00:00Z",
    updated_at: "2026-01-01T00:00:00Z",
  };
}

test("upsertChatAnchorInDocument prepends new anchors", () => {
  const existing = anchor("anchor-existing", "thread-1");
  const next = anchor("anchor-next", "thread-1");

  assert.deepEqual(upsertChatAnchorInDocument([existing], next), [
    next,
    existing,
  ]);
});

test("upsertChatAnchorInDocument replaces anchors with the same id", () => {
  const oldAnchor = anchor("anchor-1", "thread-old");
  const keep = anchor("anchor-keep", "thread-keep");
  const nextAnchor = anchor("anchor-1", "thread-next");

  assert.deepEqual(upsertChatAnchorInDocument([oldAnchor, keep], nextAnchor), [
    nextAnchor,
    keep,
  ]);
});

test("removeChatAnchorsForThreadFromDocument removes deleted thread anchors from one document", () => {
  const keep = anchor("anchor-keep", "thread-keep");
  const remove = anchor("anchor-remove", "thread-delete");
  const deletedThreadId = canonicalThreadId("thread-delete");

  assert.deepEqual(
    removeChatAnchorsForThreadFromDocument([remove, keep], deletedThreadId),
    [keep],
  );
});

test("removeChatAnchorsForThreadFromDocument preserves cache identity when unchanged", () => {
  const anchors = [anchor("anchor-keep", "thread-keep")];
  const deletedThreadId = canonicalThreadId("thread-delete");

  assert.equal(
    removeChatAnchorsForThreadFromDocument(anchors, deletedThreadId),
    anchors,
  );
});

test("removeChatAnchorsForThreadFromCachedDocuments patches only matching document anchor queries", () => {
  const queryClient = new QueryClient();
  const apiUrl = "http://api.test";
  const keep = anchor("anchor-keep", "thread-keep");
  const removeOne = anchor("anchor-remove-1", "thread-delete", "doc-1");
  const removeTwo = anchor("anchor-remove-2", "thread-delete", "doc-2");
  const deletedThreadId = canonicalThreadId("thread-delete");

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
    deletedThreadId,
  );

  assert.deepEqual(
    queryClient.getQueryData(queryKeys.documentChatAnchors(apiUrl, "doc-1")),
    [keep],
  );
  assert.deepEqual(
    queryClient.getQueryData(queryKeys.documentChatAnchors(apiUrl, "doc-2")),
    [],
  );
  assert.deepEqual(queryClient.getQueryData(unrelatedKey), { preserved: true });
  assert.deepEqual(
    queryClient.getQueryData(
      queryKeys.documentChatAnchors("http://other-api.test", "doc-1"),
    ),
    [anchor("other-api-anchor", "thread-delete")],
  );
});

test("exact anchor mutation scope refetches only active affected document queries", async () => {
  const queryClient = new QueryClient({
    defaultOptions: { queries: { retry: false, staleTime: Infinity } },
  });
  const apiUrl = "http://api.test";
  const requests: string[] = [];
  const targets = [
    [apiUrl, "doc-1"],
    [apiUrl, "doc-2"],
    [apiUrl, "doc-unaffected"],
    ["http://other-api.test", "doc-1"],
  ] as const;
  const observers = targets.map(([targetApiUrl, documentId]) => {
    const observer = new QueryObserver<DocumentChatAnchorRead[]>(queryClient, {
      queryFn: async () => {
        requests.push(`${targetApiUrl}:${documentId}`);
        return [];
      },
      queryKey: queryKeys.documentChatAnchors(targetApiUrl, documentId),
    });
    return { observer, unsubscribe: observer.subscribe(() => undefined) };
  });

  try {
    await Promise.all(observers.map(({ observer }) => observer.refetch()));
    requests.length = 0;

    await invalidateChatAnchorMutationScope(queryClient, apiUrl, {
      documentIds: ["doc-1", "doc-2", "doc-1"],
      kind: "exact",
    });

    assert.deepEqual(requests, [`${apiUrl}:doc-1`, `${apiUrl}:doc-2`]);
  } finally {
    observers.forEach(({ unsubscribe }) => unsubscribe());
    queryClient.clear();
  }
});

test("empty and unknown anchor mutation scopes retain distinct invalidation behavior", async () => {
  const queryClient = new QueryClient({
    defaultOptions: { queries: { retry: false, staleTime: Infinity } },
  });
  const apiUrl = "http://api.test";
  const requests: string[] = [];
  const documentIds = ["doc-1", "doc-2"] as const;
  const observers = documentIds.map((documentId) => {
    const observer = new QueryObserver<DocumentChatAnchorRead[]>(queryClient, {
      queryFn: async () => {
        requests.push(documentId);
        return [];
      },
      queryKey: queryKeys.documentChatAnchors(apiUrl, documentId),
    });
    return { observer, unsubscribe: observer.subscribe(() => undefined) };
  });

  try {
    await Promise.all(observers.map(({ observer }) => observer.refetch()));
    requests.length = 0;

    await invalidateChatAnchorMutationScope(queryClient, apiUrl, {
      documentIds: [],
      kind: "exact",
    });
    assert.deepEqual(requests, []);

    await invalidateChatAnchorMutationScope(queryClient, apiUrl, {
      kind: "unknown",
    });
    assert.deepEqual(requests, ["doc-1", "doc-2"]);
  } finally {
    observers.forEach(({ unsubscribe }) => unsubscribe());
    queryClient.clear();
  }
});

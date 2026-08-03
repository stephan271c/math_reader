import test from "node:test";
import assert from "node:assert/strict";
import { QueryClient, QueryObserver } from "@tanstack/react-query";

import type {
  ChatAnchorOverlayPageRead,
  ChatAnchorOverlayRead,
} from "@/lib/api/backend";
import { canonicalThreadId } from "@/lib/chat/canonical-thread-id";
import {
  invalidateChatAnchorMutationScope,
  removeChatAnchorsForThreadFromCachedDocuments,
  removeChatAnchorsForThreadFromDocument,
} from "@/lib/chat/threads/anchor-cache";
import { queryKeys } from "@/lib/query-keys";

function anchor(id: string, threadId: string): ChatAnchorOverlayRead {
  return {
    id,
    thread_id: threadId,
    pages: [],
    preview: "Open conversation",
  };
}

function page(items: ChatAnchorOverlayRead[]): ChatAnchorOverlayPageRead {
  return { items, next_cursor: null };
}

test("removeChatAnchorsForThreadFromDocument removes deleted thread anchors from one document", () => {
  const keep = anchor("anchor-keep", "thread-keep");
  const remove = anchor("anchor-remove", "thread-delete");
  const deletedThreadId = canonicalThreadId("thread-delete");

  assert.deepEqual(
    removeChatAnchorsForThreadFromDocument(
      page([remove, keep]),
      deletedThreadId,
    ),
    page([keep]),
  );
});

test("removeChatAnchorsForThreadFromDocument preserves cache identity when unchanged", () => {
  const anchors = page([anchor("anchor-keep", "thread-keep")]);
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
  const removeOne = anchor("anchor-remove-1", "thread-delete");
  const removeTwo = anchor("anchor-remove-2", "thread-delete");
  const deletedThreadId = canonicalThreadId("thread-delete");

  const firstKey = queryKeys.documentChatAnchors(apiUrl, "doc-1", 0, 0);
  const secondKey = queryKeys.documentChatAnchors(apiUrl, "doc-2", 4, 4);
  const otherApiKey = queryKeys.documentChatAnchors(
    "http://other-api.test",
    "doc-1",
    0,
    0,
  );
  queryClient.setQueryData(firstKey, page([removeOne, keep]));
  queryClient.setQueryData(secondKey, page([removeTwo]));
  const unrelatedKey = ["backend", apiUrl, "documents", "doc-1", "metadata"];
  queryClient.setQueryData(unrelatedKey, { preserved: true });
  queryClient.setQueryData(
    otherApiKey,
    page([anchor("other-api-anchor", "thread-delete")]),
  );

  removeChatAnchorsForThreadFromCachedDocuments(
    queryClient,
    apiUrl,
    deletedThreadId,
  );

  assert.deepEqual(queryClient.getQueryData(firstKey), page([keep]));
  assert.deepEqual(queryClient.getQueryData(secondKey), page([]));
  assert.deepEqual(queryClient.getQueryData(unrelatedKey), { preserved: true });
  assert.deepEqual(
    queryClient.getQueryData(otherApiKey),
    page([anchor("other-api-anchor", "thread-delete")]),
  );
});

test("exact anchor mutation scope refetches only active affected document queries", async () => {
  const queryClient = new QueryClient({
    defaultOptions: { queries: { retry: false, staleTime: Infinity } },
  });
  const apiUrl = "http://api.test";
  const requests: string[] = [];
  const targets = [
    [apiUrl, "doc-1", 0, 0],
    [apiUrl, "doc-1", 1, 1],
    [apiUrl, "doc-2", 0, 0],
    [apiUrl, "doc-unaffected", 0, 0],
    ["http://other-api.test", "doc-1", 0, 0],
  ] as const;
  const observers = targets.map(
    ([targetApiUrl, documentId, pageStart, pageEnd]) => {
      const observer = new QueryObserver<ChatAnchorOverlayPageRead>(
        queryClient,
        {
          queryFn: async () => {
            requests.push(
              `${targetApiUrl}:${documentId}:${pageStart}-${pageEnd}`,
            );
            return page([]);
          },
          queryKey: queryKeys.documentChatAnchors(
            targetApiUrl,
            documentId,
            pageStart,
            pageEnd,
          ),
        },
      );
      return { observer, unsubscribe: observer.subscribe(() => undefined) };
    },
  );

  try {
    await Promise.all(observers.map(({ observer }) => observer.refetch()));
    requests.length = 0;

    await invalidateChatAnchorMutationScope(queryClient, apiUrl, {
      kind: "exact",
      targets: [
        { documentId: "doc-1", pageIndex: 0 },
        { documentId: "doc-2", pageIndex: 0 },
        { documentId: "doc-1", pageIndex: 0 },
      ],
    });

    assert.deepEqual(requests, [`${apiUrl}:doc-1:0-0`, `${apiUrl}:doc-2:0-0`]);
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
    const observer = new QueryObserver<ChatAnchorOverlayPageRead>(queryClient, {
      queryFn: async () => {
        requests.push(documentId);
        return page([]);
      },
      queryKey: queryKeys.documentChatAnchors(apiUrl, documentId, 0, 0),
    });
    return { observer, unsubscribe: observer.subscribe(() => undefined) };
  });

  try {
    await Promise.all(observers.map(({ observer }) => observer.refetch()));
    requests.length = 0;

    await invalidateChatAnchorMutationScope(queryClient, apiUrl, {
      kind: "exact",
      targets: [],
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

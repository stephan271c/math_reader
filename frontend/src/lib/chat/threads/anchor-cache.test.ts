import test, { type TestContext } from "node:test";
import assert from "node:assert/strict";
import { QueryClient, QueryObserver } from "@tanstack/react-query";

import type { ChatAnchorOverlayRead } from "@/lib/api/backend";
import { canonicalThreadId } from "@/lib/chat/canonical-thread-id";
import {
  invalidateChatAnchorMutationScope,
  mergeDocumentChatAnchorPages,
  removeChatAnchorsForThreadFromCachedDocuments,
  removeChatAnchorsForThreadFromDocument,
} from "@/lib/chat/threads/anchor-cache";
import { queryKeys } from "@/lib/query-keys";
import { documentChatAnchorRangeQueryOptions } from "@/hooks/use-server-state";

function anchor(id: string, threadId: string): ChatAnchorOverlayRead {
  return {
    id,
    thread_id: threadId,
    pages: [{ page_index: 0, rect: { x0: 1, y0: 2, x1: 3, y1: 4 } }],
    preview: "Open conversation",
  };
}

function pageAnchor(id: string): ChatAnchorOverlayRead {
  return {
    ...anchor(id, `thread-${id}`),
    pages: [{ page_index: 2, rect: { x0: 1, y0: 2, x1: 3, y1: 4 } }],
  };
}

function signalIsAborted(signal: AbortSignal | null): boolean {
  return signal?.aborted ?? false;
}

test("cursor pages keep one frozen target for a repeated stable anchor", () => {
  const shared = {
    id: "anchor-1",
    preview: "Selected theorem",
    thread_id: "thread-1",
  };

  assert.deepEqual(
    mergeDocumentChatAnchorPages([
      {
        items: [
          {
            ...shared,
            pages: [{ page_index: 2, rect: { x0: 1, y0: 2, x1: 3, y1: 4 } }],
          },
        ],
        next_cursor: null,
      },
      {
        items: [
          {
            ...shared,
            pages: [{ page_index: 3, rect: { x0: 5, y0: 6, x1: 7, y1: 8 } }],
          },
        ],
        next_cursor: null,
      },
    ]),
    [
      {
        ...shared,
        pages: [{ page_index: 2, rect: { x0: 1, y0: 2, x1: 3, y1: 4 } }],
      },
    ],
  );
});

async function assertSettlementRestartsInitialDrain(
  t: TestContext,
  scope: "exact" | "unknown",
) {
  const originalFetch = globalThis.fetch;
  const requestedCursors: Array<string | null> = [];
  let committed = false;
  let firstDrainSignal: AbortSignal | null = null;
  let markContinuationStarted: () => void = () => undefined;
  const continuationStarted = new Promise<void>((resolve) => {
    markContinuationStarted = resolve;
  });
  t.after(() => {
    globalThis.fetch = originalFetch;
  });
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    const cursor = new URL(request.url).searchParams.get("cursor");
    requestedCursors.push(cursor);
    if (!cursor) {
      return Response.json({
        items: committed
          ? [pageAnchor("old-anchor"), pageAnchor("new-anchor")]
          : [pageAnchor("old-anchor")],
        next_cursor: committed ? null : "old-page-2",
      });
    }

    firstDrainSignal = request.signal;
    markContinuationStarted();
    return new Promise<Response>((_resolve, reject) => {
      request.signal.addEventListener(
        "abort",
        () => reject(new DOMException("Aborted", "AbortError")),
        { once: true },
      );
    });
  };

  const apiUrl = "http://api.test";
  const documentId = "document-1";
  const queryClient = new QueryClient({
    defaultOptions: { queries: { retry: false, staleTime: Infinity } },
  });
  const observer = new QueryObserver<ChatAnchorOverlayRead[]>(
    queryClient,
    documentChatAnchorRangeQueryOptions(apiUrl, documentId, 2, 2),
  );
  const unsubscribe = observer.subscribe(() => undefined);

  try {
    await continuationStarted;
    committed = true;

    await invalidateChatAnchorMutationScope(
      queryClient,
      apiUrl,
      scope === "unknown"
        ? { kind: "unknown" }
        : {
            kind: "exact",
            targets: [{ documentId, pageIndex: 2 }],
          },
    );

    assert.equal(signalIsAborted(firstDrainSignal), true);
    assert.deepEqual(requestedCursors, [null, "old-page-2", null]);
    assert.deepEqual(
      queryClient
        .getQueryData<ChatAnchorOverlayRead[]>(
          queryKeys.documentChatAnchors(apiUrl, documentId, 2, 2),
        )
        ?.map((item) => item.id),
      ["old-anchor", "new-anchor"],
    );
  } finally {
    unsubscribe();
    queryClient.clear();
  }
}

test("removeChatAnchorsForThreadFromDocument removes deleted thread anchors from one document", () => {
  const keep = anchor("anchor-keep", "thread-keep");
  const remove = anchor("anchor-remove", "thread-delete");
  const anchors = [remove, keep];
  const deletedThreadId = canonicalThreadId("thread-delete");

  assert.deepEqual(
    removeChatAnchorsForThreadFromDocument(anchors, deletedThreadId),
    [keep],
  );
  assert.deepEqual(anchors, [remove, keep]);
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
  queryClient.setQueryData(firstKey, [removeOne, keep]);
  queryClient.setQueryData(secondKey, [removeTwo]);
  const unrelatedKey = ["backend", apiUrl, "documents", "doc-1", "metadata"];
  queryClient.setQueryData(unrelatedKey, { preserved: true });
  queryClient.setQueryData(otherApiKey, [
    anchor("other-api-anchor", "thread-delete"),
  ]);

  removeChatAnchorsForThreadFromCachedDocuments(
    queryClient,
    apiUrl,
    deletedThreadId,
  );

  assert.deepEqual(queryClient.getQueryData(firstKey), [keep]);
  assert.deepEqual(queryClient.getQueryData(secondKey), []);
  assert.deepEqual(queryClient.getQueryData(unrelatedKey), { preserved: true });
  assert.deepEqual(queryClient.getQueryData(otherApiKey), [
    anchor("other-api-anchor", "thread-delete"),
  ]);
});

test("exact anchor mutation scope refetches only active affected document queries", async () => {
  const queryClient = new QueryClient({
    defaultOptions: { queries: { retry: false, staleTime: Infinity } },
  });
  const apiUrl = "http://api.test";
  const requests: string[] = [];
  const targets = [
    [apiUrl, "doc-1", 0, 3],
    [apiUrl, "doc-1", 4, 6],
    [apiUrl, "doc-2", 0, 0],
    [apiUrl, "doc-unaffected", 0, 0],
    ["http://other-api.test", "doc-1", 0, 0],
  ] as const;
  const observers = targets.map(
    ([targetApiUrl, documentId, pageStart, pageEnd]) => {
      const observer = new QueryObserver<ChatAnchorOverlayRead[]>(queryClient, {
        queryFn: async () => {
          requests.push(
            `${targetApiUrl}:${documentId}:${pageStart}-${pageEnd}`,
          );
          return [];
        },
        queryKey: queryKeys.documentChatAnchors(
          targetApiUrl,
          documentId,
          pageStart,
          pageEnd,
        ),
      });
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

    assert.deepEqual(requests, [`${apiUrl}:doc-1:0-3`, `${apiUrl}:doc-2:0-0`]);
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
    const observer = new QueryObserver<ChatAnchorOverlayRead[]>(queryClient, {
      queryFn: async () => {
        requests.push(documentId);
        return [];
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

test("exact settlement aborts an initial drain and restarts from the first page", async (t) => {
  await assertSettlementRestartsInitialDrain(t, "exact");
});

test("unknown settlement aborts an initial drain and restarts from the first page", async (t) => {
  await assertSettlementRestartsInitialDrain(t, "unknown");
});

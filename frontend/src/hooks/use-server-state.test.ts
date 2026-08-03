import "@/test/dom-test-setup";

import test, { type TestContext } from "node:test";
import assert from "node:assert/strict";
import { createElement, useEffect, type ReactNode } from "react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { act, render, waitFor } from "@testing-library/react";

import type {
  ChatAnchorOverlayRead,
  ProjectDocumentSummaryRead,
} from "@/lib/api/backend";
import type { ProjectDocumentStatusRead } from "@/lib/api-client/types.gen";
import type { ChatThread, ChatThreadSummary } from "@/lib/chat/types";
import { canonicalThreadId } from "@/lib/chat/canonical-thread-id";
import { SELECTED_PROJECT_THREAD_HISTORY_PROFILE } from "@/lib/chat/threads/history-cache";
import type {
  ProjectThreadInfiniteData,
  ProjectThreadPaginationProfile,
} from "@/lib/chat/threads/pagination";
import { queryKeys } from "@/lib/query-keys";
import { PROJECT_FOLDER_THREAD_PREVIEW_PROFILE } from "@/sections/navigation/thread-pagination-profile";
import {
  fetchChatThreadDetail,
  activeProjectDocumentIds,
  documentChatAnchorRangeQueryOptions,
  isSelectedThreadQueryAuthoritative,
  mergeProjectDocumentPage,
  mergeDocumentChatAnchorPages,
  mergeDocumentChatAnchorCollections,
  newestCanonicalHistory,
  useChatThread,
  useDocumentChatAnchors,
  useDocumentChatAnchorsForRanges,
  useProjectDocuments,
  useProjects,
  useProjectThreadsInfinite,
  useThreadMessages,
} from "./use-server-state";
import { patchProjectDocumentStatuses } from "@/lib/workspace/project-document-cache";
import {
  projectDocumentsQueryOptions,
  projectsQueryOptions,
  projectThreadsInfiniteQueryOptions,
} from "@/lib/workspace/query-options";

function createTestQueryClient(): QueryClient {
  return new QueryClient({
    defaultOptions: {
      mutations: { gcTime: Infinity, retry: false },
      queries: { gcTime: Infinity, retry: false, staleTime: Infinity },
    },
  });
}

function QueryHarness({
  children,
  queryClient = createTestQueryClient(),
}: {
  children?: ReactNode;
  queryClient?: QueryClient;
}) {
  return createElement(QueryClientProvider, { client: queryClient }, children);
}

test("a late lower-revision history cannot replace a newer snapshot", () => {
  const newer = {
    canonicalRevision: 4,
    hasMoreOlder: false,
    messages: [],
    olderCursor: null,
  };
  const stale = {
    canonicalRevision: 3,
    hasMoreOlder: false,
    messages: [],
    olderCursor: null,
  };
  assert.equal(newestCanonicalHistory(newer, stale), newer);
  assert.equal(newestCanonicalHistory(stale, newer), newer);
});

function ProjectsProbe({ apiUrl }: { apiUrl: string }) {
  useProjects(apiUrl);
  return null;
}

function ProjectDocumentsProbe({
  apiUrl,
  projectId,
}: {
  apiUrl: string;
  projectId: string;
}) {
  useProjectDocuments(apiUrl, projectId);
  return null;
}

function ProjectDocumentStatusPollingProbe({
  apiUrl,
  projectId,
}: {
  apiUrl: string;
  projectId: string;
}) {
  useProjectDocuments(apiUrl, projectId, { pollStatuses: true });
  return null;
}

type ProjectDocumentsSnapshot = ReturnType<typeof useProjectDocuments>;

function ProjectDocumentsPaginationProbe({
  apiUrl,
  onSnapshot,
  projectId,
}: {
  apiUrl: string;
  onSnapshot: (snapshot: ProjectDocumentsSnapshot) => void;
  projectId: string;
}) {
  const snapshot = useProjectDocuments(apiUrl, projectId);
  useEffect(() => {
    onSnapshot(snapshot);
  }, [onSnapshot, snapshot]);
  return null;
}

function ThreadMessagesProbe({
  apiUrl,
  threadId,
}: {
  apiUrl: string;
  threadId: string;
}) {
  useThreadMessages(apiUrl, canonicalThreadId(threadId));
  return null;
}

function DocumentChatAnchorsProbe({
  apiUrl,
  documentId,
  onAnchors,
  pageEnd,
  pageStart,
}: {
  apiUrl: string;
  documentId: string;
  onAnchors?: (anchors: ChatAnchorOverlayRead[]) => void;
  pageEnd: number;
  pageStart: number;
}) {
  const anchors = useDocumentChatAnchors(
    apiUrl,
    documentId,
    pageStart,
    pageEnd,
  );
  useEffect(() => {
    onAnchors?.(anchors);
  }, [anchors, onAnchors]);
  return null;
}

function DocumentChatAnchorRangesProbe({
  apiUrl,
  documentId,
  onAnchors,
  ranges,
}: {
  apiUrl: string;
  documentId: string;
  onAnchors?: (anchors: ChatAnchorOverlayRead[]) => void;
  ranges: readonly Readonly<{ pageEnd: number; pageStart: number }>[];
}) {
  const anchors = useDocumentChatAnchorsForRanges(apiUrl, documentId, ranges);
  useEffect(() => {
    onAnchors?.(anchors);
  }, [anchors, onAnchors]);
  return null;
}

test("chat anchor page projections merge repeated anchors across exact pages", () => {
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
        pages: [
          { page_index: 2, rect: { x0: 1, y0: 2, x1: 3, y1: 4 } },
          { page_index: 3, rect: { x0: 5, y0: 6, x1: 7, y1: 8 } },
        ],
      },
    ],
  );
});

test("chat anchor local range collections de-duplicate anchors without losing page targets", () => {
  const shared = {
    id: "anchor-1",
    preview: "Selected theorem",
    thread_id: "thread-1",
  };
  assert.deepEqual(
    mergeDocumentChatAnchorCollections([
      [
        {
          ...shared,
          pages: [{ page_index: 0, rect: { x0: 1, y0: 2, x1: 3, y1: 4 } }],
        },
      ],
      [
        {
          ...shared,
          pages: [{ page_index: 8, rect: { x0: 5, y0: 6, x1: 7, y1: 8 } }],
        },
      ],
    ]),
    [
      {
        ...shared,
        pages: [
          { page_index: 0, rect: { x0: 1, y0: 2, x1: 3, y1: 4 } },
          { page_index: 8, rect: { x0: 5, y0: 6, x1: 7, y1: 8 } },
        ],
      },
    ],
  );
});

test("sparse chat anchor ranges issue exact bounded requests and merge their collections", async (t) => {
  const originalFetch = globalThis.fetch;
  const requestedRanges: string[] = [];
  t.after(() => {
    globalThis.fetch = originalFetch;
  });
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    const url = new URL(request.url);
    const pageStart = Number(url.searchParams.get("page_start"));
    const pageEnd = Number(url.searchParams.get("page_end"));
    requestedRanges.push(`${pageStart}-${pageEnd}`);
    return Response.json({
      items: [
        {
          id: "shared-anchor",
          pages: [
            {
              page_index: pageStart,
              rect: { x0: pageStart, y0: 1, x1: pageStart + 1, y1: 2 },
            },
          ],
          preview: "shared",
          thread_id: "thread-1",
        },
      ],
      next_cursor: null,
    });
  };

  const queryClient = createTestQueryClient();
  let anchors: ChatAnchorOverlayRead[] = [];
  render(
    createElement(
      QueryHarness,
      { queryClient },
      createElement(DocumentChatAnchorRangesProbe, {
        apiUrl: "http://api.test",
        documentId: "document-1",
        onAnchors: (nextAnchors) => {
          anchors = nextAnchors;
        },
        ranges: [
          { pageStart: 0, pageEnd: 0 },
          { pageStart: 2, pageEnd: 2 },
          { pageStart: 8, pageEnd: 8 },
        ],
      }),
    ),
  );

  await waitFor(() =>
    assert.deepEqual(requestedRanges.sort(), ["0-0", "2-2", "8-8"]),
  );
  await waitFor(() =>
    assert.deepEqual(
      anchors[0]?.pages.map((target) => target.page_index),
      [0, 2, 8],
    ),
  );
  assert.equal(
    requestedRanges.every((range) => {
      const [start, end] = range.split("-").map(Number);
      return end - start + 1 <= 8;
    }),
    true,
  );
  queryClient.clear();
});

test("chat anchor range changes issue one range request and reuse exact caches", async (t) => {
  const originalFetch = globalThis.fetch;
  const requestedRanges: string[] = [];
  t.after(() => {
    globalThis.fetch = originalFetch;
  });
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    const url = new URL(request.url);
    const pageStart = Number(url.searchParams.get("page_start"));
    const pageEnd = Number(url.searchParams.get("page_end"));
    assert.equal(url.searchParams.get("cursor"), null);
    requestedRanges.push(`${pageStart}-${pageEnd}`);
    return Response.json({ items: [], next_cursor: null });
  };

  const queryClient = createTestQueryClient();
  const props = {
    apiUrl: "http://api.test",
    documentId: "document-1",
    pageEnd: 5,
    pageStart: 3,
  };
  const view = render(
    createElement(
      QueryHarness,
      { queryClient },
      createElement(DocumentChatAnchorsProbe, props),
    ),
  );
  await waitFor(() => assert.deepEqual(requestedRanges, ["3-5"]));

  view.rerender(
    createElement(
      QueryHarness,
      { queryClient },
      createElement(DocumentChatAnchorsProbe, {
        ...props,
        pageEnd: 6,
        pageStart: 4,
      }),
    ),
  );
  await waitFor(() => assert.deepEqual(requestedRanges, ["3-5", "4-6"]));
  view.rerender(
    createElement(
      QueryHarness,
      { queryClient },
      createElement(DocumentChatAnchorsProbe, props),
    ),
  );
  await act(async () => undefined);
  assert.deepEqual(requestedRanges, ["3-5", "4-6"]);
  queryClient.clear();
});

test("chat anchor range queries drain 250 anchors through bounded pages", async (t) => {
  const originalFetch = globalThis.fetch;
  const requestedCursors: Array<string | null> = [];
  t.after(() => {
    globalThis.fetch = originalFetch;
  });
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    const url = new URL(request.url);
    const cursor = url.searchParams.get("cursor");
    requestedCursors.push(cursor);
    const pageOffset =
      cursor === "page-2" ? 100 : cursor === "page-3" ? 200 : 0;
    const itemCount = pageOffset === 200 ? 50 : 100;
    return Response.json({
      items: Array.from({ length: itemCount }, (_, index) => {
        const anchorId = `anchor-${pageOffset + index}`;
        return {
          id: anchorId,
          pages: [{ page_index: 4, rect: { x0: 1, y0: 2, x1: 3, y1: 4 } }],
          preview: anchorId,
          thread_id: `thread-${anchorId}`,
        };
      }),
      next_cursor:
        pageOffset === 0 ? "page-2" : pageOffset === 100 ? "page-3" : null,
    });
  };

  const queryClient = createTestQueryClient();
  let anchors: ChatAnchorOverlayRead[] = [];
  render(
    createElement(
      QueryHarness,
      { queryClient },
      createElement(DocumentChatAnchorsProbe, {
        apiUrl: "http://api.test",
        documentId: "document-1",
        onAnchors: (nextAnchors) => {
          anchors = nextAnchors;
        },
        pageEnd: 4,
        pageStart: 4,
      }),
    ),
  );

  await waitFor(() =>
    assert.deepEqual(requestedCursors, [null, "page-2", "page-3"]),
  );
  await waitFor(() => assert.deepEqual(anchors.length, 250));
  queryClient.clear();
});

test("chat anchor cursor loops fail explicitly", async (t) => {
  const originalFetch = globalThis.fetch;
  t.after(() => {
    globalThis.fetch = originalFetch;
  });
  globalThis.fetch = async () =>
    Response.json({ items: [], next_cursor: "repeated-cursor" });

  const queryClient = createTestQueryClient();
  await assert.rejects(
    queryClient.fetchQuery(
      documentChatAnchorRangeQueryOptions(
        "http://api.test",
        "document-1",
        2,
        6,
      ),
    ),
    /repeated cursor/,
  );
  queryClient.clear();
});

test("chat anchor range changes abort obsolete drains and never publish them", async (t) => {
  const originalFetch = globalThis.fetch;
  let obsoleteDrainAborted = false;
  let obsoleteContinuationRequested = false;
  let resolveObsoleteContinuation: (response: Response) => void = () =>
    undefined;
  const obsoleteContinuation = new Promise<Response>((resolve) => {
    resolveObsoleteContinuation = resolve;
  });
  t.after(() => {
    globalThis.fetch = originalFetch;
  });
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    const url = new URL(request.url);
    const pageStart = Number(url.searchParams.get("page_start"));
    const cursor = url.searchParams.get("cursor");
    if (pageStart === 0 && !cursor) {
      return Response.json({ items: [], next_cursor: "obsolete-page-2" });
    }
    if (pageStart === 0) {
      obsoleteContinuationRequested = true;
      request.signal.addEventListener("abort", () => {
        obsoleteDrainAborted = true;
      });
      return obsoleteContinuation;
    }
    return Response.json({
      items: [
        {
          id: "current-anchor",
          pages: [{ page_index: 5, rect: { x0: 1, y0: 2, x1: 3, y1: 4 } }],
          preview: "current",
          thread_id: "current-thread",
        },
      ],
      next_cursor: null,
    });
  };

  const queryClient = createTestQueryClient();
  let anchors: ChatAnchorOverlayRead[] = [];
  const probe = (pageStart: number) =>
    createElement(
      QueryHarness,
      { queryClient },
      createElement(DocumentChatAnchorsProbe, {
        apiUrl: "http://api.test",
        documentId: "document-1",
        onAnchors: (nextAnchors) => {
          anchors = nextAnchors;
        },
        pageEnd: pageStart,
        pageStart,
      }),
    );
  const view = render(probe(0));
  await waitFor(() => assert.equal(obsoleteContinuationRequested, true));

  view.rerender(probe(5));
  await waitFor(() => assert.equal(obsoleteDrainAborted, true));
  await waitFor(() =>
    assert.deepEqual(
      anchors.map((anchor) => anchor.id),
      ["current-anchor"],
    ),
  );

  await act(async () => {
    resolveObsoleteContinuation(
      Response.json({
        items: [
          {
            id: "obsolete-anchor",
            pages: [{ page_index: 0, rect: { x0: 1, y0: 2, x1: 3, y1: 4 } }],
            preview: "obsolete",
            thread_id: "obsolete-thread",
          },
        ],
        next_cursor: null,
      }),
    );
    await obsoleteContinuation;
  });
  assert.deepEqual(
    anchors.map((anchor) => anchor.id),
    ["current-anchor"],
  );
  queryClient.clear();
});

function ChatThreadProbe({
  apiUrl,
  onThread,
  threadId,
}: {
  apiUrl: string;
  onThread: (thread: ChatThread | undefined) => void;
  threadId: string;
}) {
  const query = useChatThread(apiUrl, canonicalThreadId(threadId));
  useEffect(() => {
    onThread(query.data);
  }, [onThread, query.data]);
  return null;
}

type ChatThreadQuerySnapshot = Pick<
  ReturnType<typeof useChatThread>,
  | "data"
  | "fetchStatus"
  | "isFetchedAfterMount"
  | "isPlaceholderData"
  | "status"
>;

function ChatThreadQueryProbe({
  apiUrl,
  onSnapshot,
  threadId,
}: {
  apiUrl: string;
  onSnapshot: (snapshot: ChatThreadQuerySnapshot) => void;
  threadId: string;
}) {
  const query = useChatThread(apiUrl, canonicalThreadId(threadId), {
    retry: false,
    staleTime: 0,
  });
  useEffect(() => {
    onSnapshot(query);
  }, [onSnapshot, query]);
  return null;
}

type ProjectThreadsInfiniteSnapshot = ReturnType<
  typeof useProjectThreadsInfinite
>;

function ProjectThreadsInfiniteProbe({
  apiUrl,
  onSnapshot,
  profile,
  projectId,
}: {
  apiUrl: string;
  onSnapshot: (snapshot: ProjectThreadsInfiniteSnapshot) => void;
  profile: ProjectThreadPaginationProfile;
  projectId: string;
}) {
  const snapshot = useProjectThreadsInfinite(apiUrl, projectId, profile);
  useEffect(() => {
    onSnapshot(snapshot);
  }, [onSnapshot, snapshot]);
  return null;
}

function threadFixture(index: number): ChatThread {
  return {
    id: canonicalThreadId(`thread-${index}`),
    project_id: "project-1",
    title: `Thread ${index}`,
    updated_at: "2026-01-01T00:00:00.000Z",
    workspaceState: {
      activeDocumentId: null,
      openDocumentIds: [],
      pageByDocumentId: {},
    },
  };
}

function threadSummaryFixture(index: number): ChatThreadSummary {
  const { workspaceState: _workspaceState, ...summary } = threadFixture(index);
  return summary;
}

test("selected-thread query authority requires a non-placeholder update after mount", () => {
  assert.equal(
    isSelectedThreadQueryAuthoritative({
      isFetchedAfterMount: false,
      isPlaceholderData: true,
    }),
    false,
  );
  assert.equal(
    isSelectedThreadQueryAuthoritative({
      isFetchedAfterMount: true,
      isPlaceholderData: true,
    }),
    false,
  );
  assert.equal(
    isSelectedThreadQueryAuthoritative({
      isFetchedAfterMount: false,
      isPlaceholderData: false,
    }),
    false,
  );
  assert.equal(
    isSelectedThreadQueryAuthoritative({
      isFetchedAfterMount: true,
      isPlaceholderData: false,
    }),
    true,
  );
});

test("useChatThread waits for full detail when only a list summary is cached", async (t) => {
  const originalFetch = globalThis.fetch;
  const queryClient = createTestQueryClient();
  const previewThread = { ...threadSummaryFixture(1), title: "List preview" };
  const canonicalThread = { ...threadFixture(1), title: "Canonical detail" };
  const snapshots: ChatThreadQuerySnapshot[] = [];
  let resolveFetch: (response: Response) => void = () => undefined;
  const fetchResult = new Promise<Response>((resolve) => {
    resolveFetch = resolve;
  });

  queryClient.setQueryData(
    queryKeys.projectThreads("http://api.test", "project-1"),
    [previewThread],
  );
  t.after(() => {
    globalThis.fetch = originalFetch;
  });
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    assert.equal(request.url, "http://api.test/api/v1/chat/threads/thread-1");
    return fetchResult;
  };

  render(
    createElement(
      QueryHarness,
      { queryClient },
      createElement(ChatThreadQueryProbe, {
        apiUrl: "http://api.test",
        onSnapshot: (snapshot) => snapshots.push(snapshot),
        threadId: "thread-1",
      }),
    ),
  );

  await waitFor(() => {
    const snapshot = snapshots.at(-1);
    assert.equal(snapshot?.data, undefined);
    assert.equal(snapshot?.isPlaceholderData, false);
    assert.equal(snapshot?.isFetchedAfterMount, false);
    assert.equal(
      snapshot && isSelectedThreadQueryAuthoritative(snapshot),
      false,
    );
  });

  resolveFetch(Response.json(canonicalThread));

  await waitFor(() => {
    const snapshot = snapshots.at(-1);
    assert.equal(snapshot?.data?.title, "Canonical detail");
    assert.equal(snapshot?.isPlaceholderData, false);
    assert.equal(snapshot?.isFetchedAfterMount, true);
    assert.equal(
      snapshot && isSelectedThreadQueryAuthoritative(snapshot),
      true,
    );
  });
});

test("useChatThread waits for an after-mount update when detail data is already cached", async (t) => {
  const originalFetch = globalThis.fetch;
  const queryClient = createTestQueryClient();
  const cachedThread = { ...threadFixture(2), title: "Cached detail" };
  const refreshedThread = { ...cachedThread, title: "Refreshed detail" };
  const snapshots: ChatThreadQuerySnapshot[] = [];
  let resolveFetch: (response: Response) => void = () => undefined;
  const fetchResult = new Promise<Response>((resolve) => {
    resolveFetch = resolve;
  });

  queryClient.setQueryData(
    queryKeys.chatThread("http://api.test", canonicalThreadId("thread-2")),
    cachedThread,
  );
  t.after(() => {
    globalThis.fetch = originalFetch;
  });
  globalThis.fetch = async () => fetchResult;

  render(
    createElement(
      QueryHarness,
      { queryClient },
      createElement(ChatThreadQueryProbe, {
        apiUrl: "http://api.test",
        onSnapshot: (snapshot) => snapshots.push(snapshot),
        threadId: "thread-2",
      }),
    ),
  );

  await waitFor(() => {
    const snapshot = snapshots.at(-1);
    assert.equal(snapshot?.data?.title, "Cached detail");
    assert.equal(snapshot?.fetchStatus, "fetching");
    assert.equal(snapshot?.isPlaceholderData, false);
    assert.equal(snapshot?.isFetchedAfterMount, false);
  });

  resolveFetch(Response.json(refreshedThread));

  await waitFor(() => {
    const snapshot = snapshots.at(-1);
    assert.equal(snapshot?.data?.title, "Refreshed detail");
    assert.equal(snapshot?.isFetchedAfterMount, true);
    assert.equal(
      snapshot && isSelectedThreadQueryAuthoritative(snapshot),
      true,
    );
  });
});

test("imperative thread detail fetch refreshes stale data and deduplicates", async (t) => {
  const originalFetch = globalThis.fetch;
  const queryClient = createTestQueryClient();
  const queryKey = queryKeys.chatThread(
    "http://api.test",
    canonicalThreadId("thread-3"),
  );
  const staleThread = { ...threadFixture(3), title: "Stale detail" };
  const freshThread = { ...staleThread, title: "Fresh detail" };
  let fetchCount = 0;
  let resolveFetch: (response: Response) => void = () => undefined;
  const fetchResult = new Promise<Response>((resolve) => {
    resolveFetch = resolve;
  });

  queryClient.setQueryData(queryKey, staleThread);
  await queryClient.invalidateQueries({
    exact: true,
    queryKey,
    refetchType: "none",
  });
  t.after(() => {
    globalThis.fetch = originalFetch;
    queryClient.clear();
  });
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    assert.equal(request.url, "http://api.test/api/v1/chat/threads/thread-3");
    fetchCount += 1;
    return fetchResult;
  };

  const first = fetchChatThreadDetail(
    queryClient,
    "http://api.test",
    canonicalThreadId("thread-3"),
  );
  const second = fetchChatThreadDetail(
    queryClient,
    "http://api.test",
    canonicalThreadId("thread-3"),
  );
  await waitFor(() => assert.equal(fetchCount, 1));
  resolveFetch(Response.json(freshThread));

  const [firstResult, secondResult] = await Promise.all([first, second]);
  assert.deepEqual(firstResult, freshThread);
  assert.deepEqual(secondResult, freshThread);
  assert.equal(
    queryClient.getQueryData<ChatThread>(queryKey)?.title,
    "Fresh detail",
  );
  assert.equal(fetchCount, 1);
});

test("useProjectThreadsInfinite folder profile fetches 6 then appends 10 from rendered offset", async (t) => {
  await assertProjectThreadsInfiniteProfile(t, {
    appendLimit: 11,
    expectedFinalThreadCount: 15,
    expectedInitialThreadCount: 5,
    initialLimit: 6,
    profile: PROJECT_FOLDER_THREAD_PREVIEW_PROFILE,
  });
});

test("useProjectThreadsInfinite selected history profile fetches 51 then appends 10 from rendered offset", async (t) => {
  await assertProjectThreadsInfiniteProfile(t, {
    appendLimit: 11,
    expectedFinalThreadCount: 60,
    expectedInitialThreadCount: 50,
    initialLimit: 51,
    profile: SELECTED_PROJECT_THREAD_HISTORY_PROFILE,
  });
});

test("useProjectThreadsInfinite stops when the server returns no over-fetch row", async (t) => {
  const originalFetch = globalThis.fetch;
  const requestUrls: URL[] = [];
  const latestSnapshot: { current: ProjectThreadsInfiniteSnapshot | null } = {
    current: null,
  };
  const { initialLimit, initialVisibleCount } =
    PROJECT_FOLDER_THREAD_PREVIEW_PROFILE.pagination;

  t.after(() => {
    globalThis.fetch = originalFetch;
  });
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    const url = new URL(request.url);
    requestUrls.push(url);
    return Response.json(
      Array.from({ length: initialVisibleCount }, (_, index) =>
        threadSummaryFixture(index),
      ),
    );
  };

  const view = render(
    createElement(
      QueryHarness,
      null,
      createElement(ProjectThreadsInfiniteProbe, {
        apiUrl: "http://api.test",
        onSnapshot: (snapshot) => {
          latestSnapshot.current = snapshot;
        },
        profile: PROJECT_FOLDER_THREAD_PREVIEW_PROFILE,
        projectId: "project-1",
      }),
    ),
  );

  try {
    await waitFor(() => {
      assert.equal(latestSnapshot.current?.threads.length, initialVisibleCount);
      assert.equal(latestSnapshot.current?.hasMore, false);
    });
    assert.equal(requestUrls[0].searchParams.get("offset"), "0");
    assert.equal(
      requestUrls[0].searchParams.get("limit"),
      String(initialLimit),
    );

    await act(async () => {
      latestSnapshot.current?.loadMore();
    });

    assert.equal(requestUrls.length, 1);
  } finally {
    view.unmount();
  }
});

test("useProjectThreadsInfinite updates rendered rows after same-page cache changes", async (t) => {
  const originalFetch = globalThis.fetch;
  const queryClient = createTestQueryClient();
  const latestSnapshot: { current: ProjectThreadsInfiniteSnapshot | null } = {
    current: null,
  };

  t.after(() => {
    globalThis.fetch = originalFetch;
  });
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    const url = new URL(request.url);
    const offset = Number(url.searchParams.get("offset") ?? "0");
    const limit = Number(url.searchParams.get("limit") ?? "0");
    return Response.json(
      Array.from({ length: limit }, (_, index) =>
        threadSummaryFixture(offset + index),
      ),
    );
  };

  const view = render(
    createElement(
      QueryHarness,
      { queryClient },
      createElement(ProjectThreadsInfiniteProbe, {
        apiUrl: "http://api.test",
        onSnapshot: (snapshot) => {
          latestSnapshot.current = snapshot;
        },
        profile: PROJECT_FOLDER_THREAD_PREVIEW_PROFILE,
        projectId: "project-1",
      }),
    ),
  );

  try {
    await waitFor(() => {
      assert.deepEqual(
        latestSnapshot.current?.threads.map((thread) => thread.id),
        ["thread-0", "thread-1", "thread-2", "thread-3", "thread-4"],
      );
    });

    await act(async () => {
      queryClient.setQueryData<ProjectThreadInfiniteData>(
        queryKeys.projectThreadsInfinite(
          "http://api.test",
          "project-1",
          PROJECT_FOLDER_THREAD_PREVIEW_PROFILE.key,
        ),
        (data) => {
          assert.ok(data);
          return {
            ...data,
            pages: [
              Array.from({ length: 6 }, (_, index) =>
                threadSummaryFixture(100 + index),
              ),
            ],
          };
        },
      );
    });

    await waitFor(() => {
      assert.deepEqual(
        latestSnapshot.current?.threads.map((thread) => thread.id),
        ["thread-100", "thread-101", "thread-102", "thread-103", "thread-104"],
      );
    });
  } finally {
    view.unmount();
  }
});

test("thread query hooks pass TanStack Query cancellation signals to fetch", async (t) => {
  const originalFetch = globalThis.fetch;
  const requestSignals: AbortSignal[] = [];

  t.after(() => {
    globalThis.fetch = originalFetch;
  });
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    requestSignals.push(request.signal);
    return new Promise<Response>(() => {});
  };

  const view = render(
    createElement(
      QueryHarness,
      null,
      createElement(
        TestFragment,
        null,
        createElement(ProjectThreadsInfiniteProbe, {
          apiUrl: "http://api.test",
          onSnapshot: () => undefined,
          profile: PROJECT_FOLDER_THREAD_PREVIEW_PROFILE,
          projectId: "project-1",
        }),
        createElement(ThreadMessagesProbe, {
          apiUrl: "http://api.test",
          threadId: "thread-1",
        }),
        createElement(ChatThreadProbe, {
          apiUrl: "http://api.test",
          onThread: () => undefined,
          threadId: "thread-1",
        }),
      ),
    ),
  );

  await waitFor(() => {
    assert.equal(requestSignals.length, 3);
    assert.equal(
      requestSignals.every((signal) => signal.aborted),
      false,
    );
  });

  view.unmount();

  await waitFor(() => {
    assert.equal(
      requestSignals.every((signal) => signal.aborted),
      true,
    );
  });
});

test("shared workspace factories and hooks use browser defaults and cancellation signals", async (t) => {
  const originalFetch = globalThis.fetch;
  const requests: Request[] = [];

  t.after(() => {
    globalThis.fetch = originalFetch;
  });
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    requests.push(request);
    return new Promise<Response>(() => {});
  };

  const view = render(
    createElement(
      QueryHarness,
      null,
      createElement(
        TestFragment,
        null,
        createElement(ProjectsProbe, { apiUrl: "http://api.test" }),
        createElement(ProjectDocumentsProbe, {
          apiUrl: "http://api.test",
          projectId: "project-1",
        }),
        createElement(ProjectThreadsInfiniteProbe, {
          apiUrl: "http://api.test",
          onSnapshot: () => undefined,
          profile: SELECTED_PROJECT_THREAD_HISTORY_PROFILE,
          projectId: "project-1",
        }),
      ),
    ),
  );

  await waitFor(() => assert.equal(requests.length, 3));
  assert.deepEqual(
    requests.map((request) => request.cache),
    ["default", "default", "default"],
  );
  assert.equal(
    requests.every((request) => !request.signal.aborted),
    true,
  );

  view.unmount();

  await waitFor(() =>
    assert.equal(
      requests.every((request) => request.signal.aborted),
      true,
    ),
  );
});

test("shared workspace factories apply server cache mode and bound the first document page", async (t) => {
  const originalFetch = globalThis.fetch;
  const requests: Request[] = [];

  t.after(() => {
    globalThis.fetch = originalFetch;
  });
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    requests.push(request);
    return request.url.includes("/documents")
      ? Response.json({ items: [], next_cursor: null })
      : Response.json([]);
  };

  const queryClient = createTestQueryClient();
  await queryClient.prefetchQuery(
    projectsQueryOptions("http://api.test", { cache: "no-store" }),
  );
  await queryClient.prefetchQuery(
    projectDocumentsQueryOptions("http://api.test", "project-1", {
      cache: "no-store",
    }),
  );
  await queryClient.prefetchInfiniteQuery(
    projectThreadsInfiniteQueryOptions(
      "http://api.test",
      "project-1",
      SELECTED_PROJECT_THREAD_HISTORY_PROFILE,
      { cache: "no-store" },
    ),
  );

  assert.deepEqual(
    requests.map((request) => request.cache),
    ["no-store", "no-store", "no-store"],
  );
  const documentRequest = requests.find((request) =>
    request.url.includes("/documents"),
  );
  assert.ok(documentRequest);
  assert.equal(new URL(documentRequest.url).searchParams.get("limit"), "50");
  assert.equal(
    projectDocumentsQueryOptions("http://api.test", "project-1")
      .refetchInterval,
    undefined,
  );
  queryClient.clear();
});

function summaryFixture(
  id: string,
  status: ProjectDocumentSummaryRead["status"] = "indexed",
  ragIndexingState?: ProjectDocumentSummaryRead["rag_indexing_state"],
): ProjectDocumentSummaryRead {
  return {
    id,
    processing_progress: null,
    ...(ragIndexingState === undefined
      ? {}
      : { rag_indexing_state: ragIndexingState }),
    status,
    title: id,
  };
}

test("active document status polling IDs are deduplicated and capped at 100", () => {
  const documents = Array.from({ length: 102 }, (_, index) =>
    summaryFixture(`document-${index}`, "statements_pending"),
  );
  documents.splice(4, 0, documents[3]);
  documents.splice(5, 0, summaryFixture("stable", "indexed"));
  assert.deepEqual(
    activeProjectDocumentIds(documents),
    Array.from({ length: 100 }, (_, index) => `document-${index}`),
  );
});

test("status patches update only matching mutable summary fields", () => {
  const first = summaryFixture("document-1", "statements_pending");
  const second = summaryFixture("document-2", "indexed");
  const status = {
    id: first.id,
    processing_progress: {
      completed: 4,
      phase: "statement_extraction",
      total: 10,
      unit: "chunks",
    },
    rag_indexing_state: null,
    status: "statements_pending",
  } satisfies ProjectDocumentStatusRead;
  const patched = patchProjectDocumentStatuses([first, second], [status]);
  assert.ok(patched);
  assert.equal(patched[0].title, first.title);
  assert.deepEqual(patched[0].processing_progress, status.processing_progress);
  assert.equal(patched[1], second);
});

test("page merging updates duplicates and appends only new summaries", () => {
  const first = summaryFixture("document-1");
  const second = summaryFixture("document-2");
  const updatedSecond = { ...second, title: "Updated second" };
  const third = summaryFixture("document-3");
  assert.deepEqual(
    mergeProjectDocumentPage([first, second], [updatedSecond, third]),
    [first, updatedSecond, third],
  );
});

test("cursor pages stay ahead of hydration-only summary tails", () => {
  const firstPage = summaryFixture("document-1");
  const hydratedTarget = summaryFixture("document-target");
  const secondPage = summaryFixture("document-2");
  assert.deepEqual(
    mergeProjectDocumentPage(
      [firstPage, hydratedTarget],
      [secondPage],
      [hydratedTarget.id],
    ),
    [firstPage, secondPage, hydratedTarget],
  );
  assert.deepEqual(
    mergeProjectDocumentPage(
      [firstPage, secondPage, hydratedTarget],
      [{ ...hydratedTarget, title: "Server page target" }],
      [hydratedTarget.id],
    ).map((document) => document.title),
    [firstPage.title, secondPage.title, "Server page target"],
  );
});

test("refreshing the first document page preserves a loaded continuation tail", async (t) => {
  const originalFetch = globalThis.fetch;
  const first = summaryFixture("document-1");
  const tail = summaryFixture("document-tail");
  const refreshed = { ...first, title: "Refreshed" };
  let requestCount = 0;
  t.after(() => {
    globalThis.fetch = originalFetch;
  });
  globalThis.fetch = async () => {
    requestCount += 1;
    return Response.json({
      items: requestCount === 1 ? [first] : [refreshed],
      next_cursor: "document-1",
    });
  };
  const queryClient = createTestQueryClient();
  const options = projectDocumentsQueryOptions("http://api.test", "project-1");
  await queryClient.fetchQuery(options);
  queryClient.setQueryData(options.queryKey, [first, tail]);
  queryClient.setQueryData(
    queryKeys.projectDocumentHydrationIds("http://api.test", "project-1"),
    [first.id, tail.id],
  );
  await queryClient.fetchQuery({ ...options, staleTime: 0 });
  assert.deepEqual(queryClient.getQueryData(options.queryKey), [
    refreshed,
    tail,
  ]);
  assert.deepEqual(
    queryClient.getQueryData(
      queryKeys.projectDocumentHydrationIds("http://api.test", "project-1"),
    ),
    [tail.id],
  );
  queryClient.clear();
});

test("load more preserves its cursor across failure and advances after retry", async (t) => {
  const originalFetch = globalThis.fetch;
  const first = summaryFixture("document-1");
  const second = summaryFixture("document-2");
  const cursors: Array<string | null> = [];
  let continuationAttempts = 0;
  let snapshot: ProjectDocumentsSnapshot | undefined;
  t.after(() => {
    globalThis.fetch = originalFetch;
  });
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    const cursor = new URL(request.url).searchParams.get("cursor");
    cursors.push(cursor);
    if (!cursor) {
      return Response.json({ items: [first], next_cursor: first.id });
    }
    continuationAttempts += 1;
    if (continuationAttempts === 1) {
      return Response.json({ detail: "temporary failure" }, { status: 503 });
    }
    return Response.json({ items: [second], next_cursor: null });
  };
  const queryClient = createTestQueryClient();
  const onSnapshot = (nextSnapshot: ProjectDocumentsSnapshot) => {
    snapshot = nextSnapshot;
  };
  const view = render(
    createElement(
      QueryHarness,
      { queryClient },
      createElement(ProjectDocumentsPaginationProbe, {
        apiUrl: "http://api.test",
        onSnapshot,
        projectId: "project-1",
      }),
    ),
  );
  await waitFor(() => assert.equal(snapshot?.hasMore, true));
  await act(async () => {
    await snapshot?.loadMore();
  });
  await waitFor(() => assert.ok(snapshot?.loadMoreError));
  assert.equal(snapshot?.hasMore, true);
  await act(async () => {
    await snapshot?.loadMore();
  });
  await waitFor(() => assert.equal(snapshot?.hasMore, false));
  assert.equal(snapshot?.loadMoreError, null);
  assert.deepEqual(
    snapshot?.data?.map((document) => document.id),
    [first.id, second.id],
  );
  assert.deepEqual(cursors, [null, first.id, first.id]);
  view.unmount();
  queryClient.clear();
});

test("the polling owner sends one status request with at most 100 active IDs", async (t) => {
  const originalFetch = globalThis.fetch;
  const activeDocuments = Array.from({ length: 102 }, (_, index) =>
    summaryFixture(`document-${index}`, "statements_pending"),
  );
  const statusBodies: unknown[] = [];
  t.after(() => {
    globalThis.fetch = originalFetch;
  });
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    if (request.method === "POST") {
      statusBodies.push(await request.json());
      return Response.json([]);
    }
    return Response.json({ items: activeDocuments, next_cursor: null });
  };
  const queryClient = createTestQueryClient();
  const view = render(
    createElement(
      QueryHarness,
      { queryClient },
      createElement(ProjectDocumentStatusPollingProbe, {
        apiUrl: "http://api.test",
        projectId: "project-1",
      }),
    ),
  );
  await waitFor(() => assert.equal(statusBodies.length, 1));
  assert.deepEqual(statusBodies[0], {
    document_ids: activeDocuments.slice(0, 100).map((document) => document.id),
  });
  view.unmount();
  queryClient.clear();
});

test("status polling patches completion into the canonical cache and stops observing the ID", async (t) => {
  const originalFetch = globalThis.fetch;
  const activeDocument = summaryFixture(
    "document-active",
    "statements_pending",
  );
  let statusRequests = 0;
  t.after(() => {
    globalThis.fetch = originalFetch;
  });
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    if (request.method === "POST") {
      statusRequests += 1;
      return Response.json([
        {
          id: activeDocument.id,
          processing_progress: null,
          rag_indexing_state: null,
          status: "indexed",
        },
      ]);
    }
    return Response.json({ items: [activeDocument], next_cursor: null });
  };
  const queryClient = createTestQueryClient();
  const view = render(
    createElement(
      QueryHarness,
      { queryClient },
      createElement(ProjectDocumentStatusPollingProbe, {
        apiUrl: "http://api.test",
        projectId: "project-1",
      }),
    ),
  );
  await waitFor(() => {
    const cached = queryClient.getQueryData<ProjectDocumentSummaryRead[]>(
      queryKeys.projectDocuments("http://api.test", "project-1"),
    );
    assert.ok(cached);
    assert.equal(cached[0].status, "indexed");
    assert.deepEqual(activeProjectDocumentIds(cached), []);
  });
  assert.equal(statusRequests, 1);
  view.unmount();
  queryClient.clear();
});

test("useChatThread falls back to single-thread fetch when thread is absent from loaded lists", async (t) => {
  const originalFetch = globalThis.fetch;
  const threads: Array<ChatThread | undefined> = [];

  t.after(() => {
    globalThis.fetch = originalFetch;
  });
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    const url = new URL(request.url);
    assert.equal(url.pathname, "/api/v1/chat/threads/thread-direct");
    return Response.json({
      ...threadFixture(100),
      id: "thread-direct",
      project_id: "project-from-thread",
      workspaceState: {
        activeDocumentId: "doc-from-thread",
        openDocumentIds: ["doc-from-thread"],
        pageByDocumentId: { "doc-from-thread": 4 },
      },
    });
  };

  render(
    createElement(
      QueryHarness,
      null,
      createElement(ChatThreadProbe, {
        apiUrl: "http://api.test",
        onThread: (thread) => threads.push(thread),
        threadId: "thread-direct",
      }),
    ),
  );

  await waitFor(() => {
    assert.equal(threads.at(-1)?.id, "thread-direct");
    assert.equal(threads.at(-1)?.project_id, "project-from-thread");
    assert.deepEqual(threads.at(-1)?.workspaceState.openDocumentIds, [
      "doc-from-thread",
    ]);
  });
});

async function assertProjectThreadsInfiniteProfile(
  t: TestContext,
  {
    appendLimit,
    expectedFinalThreadCount,
    expectedInitialThreadCount,
    initialLimit,
    profile,
  }: {
    appendLimit: number;
    expectedFinalThreadCount: number;
    expectedInitialThreadCount: number;
    initialLimit: number;
    profile: ProjectThreadPaginationProfile;
  },
) {
  const originalFetch = globalThis.fetch;
  const queryClient = createTestQueryClient();
  const requestUrls: URL[] = [];
  const latestSnapshot: { current: ProjectThreadsInfiniteSnapshot | null } = {
    current: null,
  };
  const queryKey = queryKeys.projectThreadsInfinite(
    "http://api.test",
    "project-1",
    profile.key,
  );

  t.after(() => {
    globalThis.fetch = originalFetch;
  });
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    const url = new URL(request.url);
    requestUrls.push(url);
    const offset = Number(url.searchParams.get("offset") ?? "0");
    const limit = Number(url.searchParams.get("limit") ?? "0");
    return Response.json(
      Array.from({ length: limit }, (_, index) =>
        threadSummaryFixture(offset + index),
      ),
    );
  };

  const view = render(
    createElement(
      QueryHarness,
      { queryClient },
      createElement(ProjectThreadsInfiniteProbe, {
        apiUrl: "http://api.test",
        onSnapshot: (snapshot) => {
          latestSnapshot.current = snapshot;
        },
        profile,
        projectId: "project-1",
      }),
    ),
  );

  try {
    await waitFor(() => {
      assert.equal(
        latestSnapshot.current?.threads.length,
        expectedInitialThreadCount,
      );
    });

    assert.equal(requestUrls[0].searchParams.get("offset"), "0");
    assert.equal(
      requestUrls[0].searchParams.get("limit"),
      String(initialLimit),
    );
    assert.equal(latestSnapshot.current?.hasMore, true);
    assert.deepEqual(
      queryClient.getQueryData<ProjectThreadInfiniteData>(queryKey)?.pageParams,
      [{ limit: initialLimit, offset: 0 }],
    );
    assert.deepEqual(
      Object.keys(
        queryClient.getQueryData<ProjectThreadInfiniteData>(queryKey)
          ?.pageParams[0] ?? {},
      ).sort(),
      ["limit", "offset"],
    );

    await act(async () => {
      latestSnapshot.current?.loadMore();
    });

    await waitFor(() => {
      assert.equal(
        latestSnapshot.current?.threads.length,
        expectedFinalThreadCount,
      );
    });

    assert.equal(
      requestUrls[1].searchParams.get("offset"),
      String(expectedInitialThreadCount),
    );
    assert.equal(requestUrls[1].searchParams.get("limit"), String(appendLimit));
    assert.deepEqual(
      queryClient.getQueryData<ProjectThreadInfiniteData>(queryKey)?.pageParams,
      [
        { limit: initialLimit, offset: 0 },
        { limit: appendLimit, offset: expectedInitialThreadCount },
      ],
    );
    for (const pageParam of queryClient.getQueryData<ProjectThreadInfiniteData>(
      queryKey,
    )?.pageParams ?? []) {
      assert.deepEqual(Object.keys(pageParam).sort(), ["limit", "offset"]);
    }
  } finally {
    view.unmount();
  }
}

function TestFragment({ children }: { children: ReactNode }) {
  return createElement("div", null, children);
}

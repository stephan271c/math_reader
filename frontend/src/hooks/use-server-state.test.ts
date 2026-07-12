import "@/test/dom-test-setup";

import test, { type TestContext } from "node:test";
import assert from "node:assert/strict";
import { createElement, useEffect, type ReactNode } from "react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { act, render, waitFor } from "@testing-library/react";

import type { DocumentRead } from "@/lib/backend-api";
import type { ChatThread } from "@/lib/chat-types";
import { SELECTED_PROJECT_THREAD_HISTORY_PROFILE } from "@/lib/project-thread-history-cache";
import type {
  ProjectThreadInfiniteData,
  ProjectThreadPaginationProfile,
} from "@/lib/project-thread-pagination";
import { queryKeys } from "@/lib/query-keys";
import { PROJECT_FOLDER_THREAD_PREVIEW_PROFILE } from "@/sections/navigation/thread-pagination-profile";
import {
  isSelectedThreadQueryAuthoritative,
  useChatThread,
  useProjectDocuments,
  useProjects,
  useProjectThreads,
  useProjectThreadsInfinite,
  useThreadMessages,
  useUpdateChatThreadWorkspaceState,
} from "./use-server-state";
import {
  projectDocumentsQueryOptions,
  projectsQueryOptions,
  projectThreadsInfiniteQueryOptions,
} from "@/lib/workspace-query-options";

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

function ProjectThreadsProbe({
  apiUrl,
  projectId,
}: {
  apiUrl: string;
  projectId: string;
}) {
  useProjectThreads(apiUrl, projectId);
  return null;
}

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

function ThreadMessagesProbe({
  apiUrl,
  threadId,
}: {
  apiUrl: string;
  threadId: string;
}) {
  useThreadMessages(apiUrl, threadId);
  return null;
}

function ChatThreadProbe({
  apiUrl,
  onThread,
  threadId,
}: {
  apiUrl: string;
  onThread: (thread: ChatThread | undefined) => void;
  threadId: string;
}) {
  const query = useChatThread(apiUrl, threadId);
  useEffect(() => {
    onThread(query.data);
  }, [onThread, query.data]);
  return null;
}

type ThreadWorkspaceUpdater = ReturnType<
  typeof useUpdateChatThreadWorkspaceState
>;

function ThreadWorkspaceUpdaterProbe({
  onUpdater,
}: {
  onUpdater: (updater: ThreadWorkspaceUpdater) => void;
}) {
  const updater = useUpdateChatThreadWorkspaceState();
  useEffect(() => {
    onUpdater(updater);
  }, [onUpdater, updater]);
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
  const query = useChatThread(apiUrl, threadId, {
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
    created_at: "2026-01-01T00:00:00.000Z",
    id: `thread-${index}`,
    preview: `Thread ${index}`,
    project_id: "project-1",
    title: `Thread ${index}`,
    updated_at: "2026-01-01T00:00:00.000Z",
    workspaceState: {
      activeDocumentId: null,
      openDocumentIds: [],
      pageByDocumentId: {},
      schemaVersion: 1,
    },
  };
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

test("thread workspace update forwards its signal and installs cache only when explicitly requested", async (t) => {
  const originalFetch = globalThis.fetch;
  const queryClient = createTestQueryClient();
  const controller = new AbortController();
  const captured: { request: Request | null } = { request: null };
  let updater: ThreadWorkspaceUpdater | null = null;
  const staleWorkspace = {
    activeDocumentId: null,
    openDocumentIds: [],
    pageByDocumentId: {},
    schemaVersion: 1 as const,
  };
  const updatedWorkspace = {
    activeDocumentId: "doc-1",
    openDocumentIds: ["doc-1"],
    pageByDocumentId: { "doc-1": 4 },
    schemaVersion: 1 as const,
  };
  queryClient.setQueryData(
    queryKeys.chatThread("http://api.test", "thread-1"),
    { ...threadFixture(1), workspaceState: staleWorkspace },
  );
  t.after(() => {
    globalThis.fetch = originalFetch;
  });
  globalThis.fetch = async (input, init) => {
    captured.request =
      input instanceof Request ? input : new Request(input, init);
    return Response.json(updatedWorkspace);
  };

  render(
    createElement(
      QueryHarness,
      { queryClient },
      createElement(ThreadWorkspaceUpdaterProbe, {
        onUpdater: (value) => {
          updater = value;
        },
      }),
    ),
  );
  await waitFor(() => assert.notEqual(updater, null));
  const workspaceState = await updater!.updateThreadWorkspaceState({
    apiUrl: "http://api.test",
    signal: controller.signal,
    threadId: "thread-1",
    workspaceState: {
      activeDocumentId: "doc-1",
      openDocumentIds: ["doc-1"],
      pageByDocumentId: { "doc-1": 4 },
    },
  });

  assert.equal(captured.request?.signal.aborted, false);
  controller.abort();
  assert.equal(captured.request?.signal.aborted, true);
  assert.deepEqual(
    queryClient.getQueryData<ChatThread>(
      queryKeys.chatThread("http://api.test", "thread-1"),
    )?.workspaceState,
    staleWorkspace,
  );

  updater!.installThreadWorkspaceState({
    apiUrl: "http://api.test",
    threadId: "thread-1",
    workspaceState,
  });
  assert.deepEqual(
    queryClient.getQueryData<ChatThread>(
      queryKeys.chatThread("http://api.test", "thread-1"),
    )?.workspaceState,
    updatedWorkspace,
  );
});

test("useChatThread treats list data as preview until the detail request succeeds", async (t) => {
  const originalFetch = globalThis.fetch;
  const queryClient = createTestQueryClient();
  const previewThread = { ...threadFixture(1), title: "List preview" };
  const canonicalThread = { ...previewThread, title: "Canonical detail" };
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
    assert.equal(snapshot?.data?.title, "List preview");
    assert.equal(snapshot?.isPlaceholderData, true);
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
    queryKeys.chatThread("http://api.test", "thread-2"),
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

test("useProjectThreads is disabled without apiUrl or projectId", async (t) => {
  const originalFetch = globalThis.fetch;
  let fetchCalls = 0;

  t.after(() => {
    globalThis.fetch = originalFetch;
  });
  globalThis.fetch = async () => {
    fetchCalls += 1;
    return Response.json([]);
  };

  render(
    createElement(
      QueryHarness,
      null,
      createElement(
        TestFragment,
        null,
        createElement(ProjectThreadsProbe, {
          apiUrl: "",
          projectId: "project-1",
        }),
        createElement(ProjectThreadsProbe, {
          apiUrl: "http://api.test",
          projectId: "",
        }),
      ),
    ),
  );

  await new Promise((resolve) => setTimeout(resolve, 20));
  assert.equal(fetchCalls, 0);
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
        threadFixture(index),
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
        threadFixture(offset + index),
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
                threadFixture(100 + index),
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
        createElement(ProjectThreadsProbe, {
          apiUrl: "http://api.test",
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

test("shared workspace factories apply server cache mode and document polling", async (t) => {
  const originalFetch = globalThis.fetch;
  const requests: Request[] = [];
  const processingDocument = {
    status: "statements_pending",
  } as DocumentRead;
  const indexedDocument = { status: "indexed" } as DocumentRead;

  t.after(() => {
    globalThis.fetch = originalFetch;
  });
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    requests.push(request);
    return Response.json([]);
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

  const refetchInterval = projectDocumentsQueryOptions(
    "http://api.test",
    "project-1",
  ).refetchInterval;
  assert.equal(typeof refetchInterval, "function");
  if (typeof refetchInterval !== "function") {
    throw new Error("Expected document refetch interval callback");
  }
  assert.equal(
    refetchInterval({ state: { data: [processingDocument] } } as never),
    5000,
  );
  assert.equal(
    refetchInterval({ state: { data: [indexedDocument] } } as never),
    false,
  );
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
        schemaVersion: 1,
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
        threadFixture(offset + index),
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

import "@/test/dom-test-setup";

import test, { type TestContext } from "node:test";
import assert from "node:assert/strict";
import { createElement, useEffect, type ReactNode } from "react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { act, render, waitFor } from "@testing-library/react";

import type { ChatThread } from "@/lib/chat-types";
import type {
  ProjectThreadInfiniteData,
  ProjectThreadPaginationProfile,
} from "@/lib/project-thread-pagination";
import { queryKeys } from "@/lib/query-keys";
import {
  useChatThread,
  useProjectThreads,
  useProjectThreadsInfinite,
  useThreadMessages,
} from "./use-server-state";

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
    profile: "folderPreview",
  });
});

test("useProjectThreadsInfinite selected history profile fetches 51 then appends 10 from rendered offset", async (t) => {
  await assertProjectThreadsInfiniteProfile(t, {
    appendLimit: 11,
    expectedFinalThreadCount: 60,
    expectedInitialThreadCount: 50,
    initialLimit: 51,
    profile: "selectedHistory",
  });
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
        profile: "folderPreview",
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
          "folderPreview",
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
      ),
    ),
  );

  await waitFor(() => {
    assert.equal(requestSignals.length, 2);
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
  const requestUrls: URL[] = [];
  const latestSnapshot: { current: ProjectThreadsInfiniteSnapshot | null } = {
    current: null,
  };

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
      null,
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
  } finally {
    view.unmount();
  }
}

function TestFragment({ children }: { children: ReactNode }) {
  return createElement("div", null, children);
}

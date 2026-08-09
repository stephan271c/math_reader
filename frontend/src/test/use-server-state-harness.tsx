import "@/test/dom-test-setup";

/* eslint-disable react-refresh/only-export-components -- shared test probes and fixtures. */

import type { TestContext } from "node:test";
import assert from "node:assert/strict";
import { createElement, useEffect, type ReactNode } from "react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { act, render, waitFor } from "@testing-library/react";

import type {
  ChatAnchorOverlayRead,
  ProjectDocumentSummaryRead,
} from "@/lib/api/backend";
import type { ChatThread, ChatThreadSummary } from "@/lib/chat/types";
import { canonicalThreadId } from "@/lib/chat/canonical-thread-id";
import type {
  ProjectThreadInfiniteData,
  ProjectThreadPaginationProfile,
} from "@/lib/chat/threads/pagination";
import { queryKeys } from "@/lib/query-keys";
import {
  useChatThread,
  useDocumentChatAnchors,
  useProjectDocuments,
  useProjects,
  useProjectThreadsInfinite,
  useThreadMessages,
} from "@/hooks/use-server-state";
export function createTestQueryClient(): QueryClient {
  return new QueryClient({
    defaultOptions: {
      mutations: { gcTime: Infinity, retry: false },
      queries: { gcTime: Infinity, retry: false, staleTime: Infinity },
    },
  });
}

export function QueryHarness({
  children,
  queryClient = createTestQueryClient(),
}: {
  children?: ReactNode;
  queryClient?: QueryClient;
}) {
  return createElement(QueryClientProvider, { client: queryClient }, children);
}

export function ProjectsProbe({ apiUrl }: { apiUrl: string }) {
  useProjects(apiUrl);
  return null;
}

export function ProjectDocumentsProbe({
  apiUrl,
  projectId,
}: {
  apiUrl: string;
  projectId: string;
}) {
  useProjectDocuments(apiUrl, projectId);
  return null;
}

export function ProjectDocumentStatusPollingProbe({
  apiUrl,
  projectId,
}: {
  apiUrl: string;
  projectId: string;
}) {
  useProjectDocuments(apiUrl, projectId, { pollStatuses: true });
  return null;
}

export type ProjectDocumentsSnapshot = ReturnType<typeof useProjectDocuments>;

export function ProjectDocumentsPaginationProbe({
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

export function ThreadMessagesProbe({
  apiUrl,
  threadId,
}: {
  apiUrl: string;
  threadId: string;
}) {
  useThreadMessages(apiUrl, canonicalThreadId(threadId));
  return null;
}

export function DocumentChatAnchorsProbe({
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
export function ChatThreadProbe({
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

export type ChatThreadQuerySnapshot = Pick<
  ReturnType<typeof useChatThread>,
  | "data"
  | "fetchStatus"
  | "isFetchedAfterMount"
  | "isPlaceholderData"
  | "status"
>;

export function ChatThreadQueryProbe({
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

export type ProjectThreadsInfiniteSnapshot = ReturnType<
  typeof useProjectThreadsInfinite
>;

export function ProjectThreadsInfiniteProbe({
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

export function threadFixture(index: number): ChatThread {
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

export function threadSummaryFixture(index: number): ChatThreadSummary {
  const { workspaceState: _workspaceState, ...summary } = threadFixture(index);
  return summary;
}

export function summaryFixture(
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

export async function assertProjectThreadsInfiniteProfile(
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

export function TestFragment({ children }: { children: ReactNode }) {
  return createElement("div", null, children);
}

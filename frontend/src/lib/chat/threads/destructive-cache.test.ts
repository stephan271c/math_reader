import test from "node:test";
import assert from "node:assert/strict";
import { isDeepStrictEqual } from "node:util";
import { QueryClient, QueryObserver } from "@tanstack/react-query";

import type { ChatAnchorOverlayRead } from "@/lib/api/backend";
import { canonicalThreadId } from "@/lib/chat/canonical-thread-id";
import type { ProjectThreadInfiniteData } from "@/lib/chat/threads/pagination";
import type { ChatThread } from "@/lib/chat/types";
import {
  removeDeletedProjectFromCache,
  removeDeletedThreadFromCache,
} from "@/lib/chat/threads/destructive-cache";
import { queryKeys } from "@/lib/query-keys";

const apiUrl = "http://api.test";
const otherApiUrl = "http://other-api.test";
const now = "2026-06-22T12:00:00.000Z";

function threadFixture(id: string, projectId = "project-1"): ChatThread {
  return {
    id: canonicalThreadId(id),
    project_id: projectId,
    title: id,
    updated_at: now,
    workspaceState: {
      activeDocumentId: null,
      openDocumentIds: [],
      pageByDocumentId: {},
    },
  };
}

function anchorFixture(
  id: string,
  _documentId: string,
  threadId: string,
): ChatAnchorOverlayRead {
  return {
    id,
    pages: [{ page_index: 0, rect: { x0: 1, y0: 2, x1: 3, y1: 4 } }],
    preview: "Open conversation",
    thread_id: threadId,
  };
}

test("deleted-thread cleanup removes every scoped representation", () => {
  const queryClient = new QueryClient();
  const deletedThread = threadFixture("thread-1");
  const siblingThread = threadFixture("thread-2");
  const otherProjectThread = threadFixture("thread-3", "project-2");
  const detailKey = queryKeys.chatThread(apiUrl, deletedThread.id);
  const siblingDetailKey = queryKeys.chatThread(apiUrl, siblingThread.id);
  const listKey = queryKeys.projectThreads(apiUrl, deletedThread.project_id);
  const infiniteKey = queryKeys.projectThreadsInfinite(
    apiUrl,
    deletedThread.project_id,
    "folderPreview",
  );
  const otherProjectListKey = queryKeys.projectThreads(apiUrl, "project-2");
  const otherApiListKey = queryKeys.projectThreads(
    otherApiUrl,
    deletedThread.project_id,
  );
  const messagesKey = queryKeys.threadMessages(apiUrl, deletedThread.id);
  const siblingMessagesKey = queryKeys.threadMessages(apiUrl, siblingThread.id);
  const otherApiMessagesKey = queryKeys.threadMessages(
    otherApiUrl,
    deletedThread.id,
  );
  const firstAnchorsKey = queryKeys.documentChatAnchors(apiUrl, "doc-1", 0, 0);
  const secondAnchorsKey = queryKeys.documentChatAnchors(apiUrl, "doc-2", 1, 1);
  const otherApiAnchorsKey = queryKeys.documentChatAnchors(
    otherApiUrl,
    "doc-1",
    0,
    0,
  );
  const infiniteData: ProjectThreadInfiniteData = {
    pageParams: [
      { limit: 2, offset: 0 },
      { limit: 2, offset: 2 },
    ],
    pages: [[deletedThread, siblingThread], [deletedThread]],
  };

  queryClient.setQueryData(detailKey, deletedThread);
  queryClient.setQueryData(siblingDetailKey, siblingThread);
  queryClient.setQueryData(listKey, [deletedThread, siblingThread]);
  queryClient.setQueryData(infiniteKey, infiniteData);
  queryClient.setQueryData(otherProjectListKey, [otherProjectThread]);
  queryClient.setQueryData(otherApiListKey, [deletedThread]);
  queryClient.setQueryData(messagesKey, [{ id: "message-remove" }]);
  queryClient.setQueryData(siblingMessagesKey, [{ id: "message-keep" }]);
  queryClient.setQueryData(otherApiMessagesKey, [{ id: "message-other-api" }]);
  queryClient.setQueryData(firstAnchorsKey, [
    anchorFixture("anchor-remove-1", "doc-1", deletedThread.id),
    anchorFixture("anchor-keep-1", "doc-1", siblingThread.id),
  ]);
  queryClient.setQueryData(secondAnchorsKey, [
    anchorFixture("anchor-remove-2", "doc-2", deletedThread.id),
    anchorFixture("anchor-keep-2", "doc-2", siblingThread.id),
  ]);
  queryClient.setQueryData(otherApiAnchorsKey, [
    anchorFixture("anchor-other-api", "doc-1", deletedThread.id),
  ]);

  removeDeletedThreadFromCache(queryClient, {
    apiUrl,
    projectId: deletedThread.project_id,
    threadId: deletedThread.id,
  });

  assert.equal(queryClient.getQueryData(detailKey), undefined);
  assert.deepEqual(queryClient.getQueryData(listKey), [siblingThread]);
  assert.deepEqual(queryClient.getQueryData(infiniteKey), {
    ...infiniteData,
    pages: [[siblingThread], []],
  });
  assert.equal(queryClient.getQueryData(messagesKey), undefined);
  assert.deepEqual(queryClient.getQueryData(firstAnchorsKey), [
    anchorFixture("anchor-keep-1", "doc-1", siblingThread.id),
  ]);
  assert.deepEqual(queryClient.getQueryData(secondAnchorsKey), [
    anchorFixture("anchor-keep-2", "doc-2", siblingThread.id),
  ]);
  assert.deepEqual(queryClient.getQueryData(siblingDetailKey), siblingThread);
  assert.deepEqual(queryClient.getQueryData(otherProjectListKey), [
    otherProjectThread,
  ]);
  assert.deepEqual(queryClient.getQueryData(otherApiListKey), [deletedThread]);
  assert.deepEqual(queryClient.getQueryData(siblingMessagesKey), [
    { id: "message-keep" },
  ]);
  assert.deepEqual(queryClient.getQueryData(otherApiMessagesKey), [
    { id: "message-other-api" },
  ]);
  assert.deepEqual(queryClient.getQueryData(otherApiAnchorsKey), [
    anchorFixture("anchor-other-api", "doc-1", deletedThread.id),
  ]);
});

test("project deletion empties and removes every captured thread highlight family", (t) => {
  const queryClient = new QueryClient();
  const listedThread = threadFixture("thread-listed");
  const infiniteThread = threadFixture("thread-infinite");
  const directThread = threadFixture("thread-direct");
  const highlightOnlyThread = threadFixture("thread-highlight-only");
  const otherProjectThread = threadFixture("thread-other", "project-2");
  const projectDocumentsKey = queryKeys.projectDocuments(apiUrl, "project-1");
  const projectDocumentsPaginationKey = queryKeys.projectDocumentsPagination(
    apiUrl,
    "project-1",
  );
  const projectDocumentStatusesKey = queryKeys.projectDocumentStatuses(
    apiUrl,
    "project-1",
    ["document-1"],
  );
  const projectDocumentSummariesKey = queryKeys.projectDocumentSummaries(
    apiUrl,
    "project-1",
    ["document-2"],
  );
  const projectDocumentHydrationIdsKey = queryKeys.projectDocumentHydrationIds(
    apiUrl,
    "project-1",
  );
  const listKey = queryKeys.projectThreads(apiUrl, "project-1");
  const infiniteKey = queryKeys.projectThreadsInfinite(
    apiUrl,
    "project-1",
    "folderPreview",
  );
  const otherProjectListKey = queryKeys.projectThreads(apiUrl, "project-2");
  const otherApiListKey = queryKeys.projectThreads(otherApiUrl, "project-1");
  const removedThreads = [listedThread, infiniteThread, directThread];
  const removedHighlightKeys = [...removedThreads, highlightOnlyThread].map(
    (thread) =>
      queryKeys.threadSelectionHighlights(
        apiUrl,
        "project-1",
        thread.id,
        `document-${thread.id}`,
        0,
        8,
      ),
  );
  const otherProjectHighlightKey = queryKeys.threadSelectionHighlights(
    apiUrl,
    "project-2",
    otherProjectThread.id,
    "document-other",
    0,
    8,
  );
  const otherApiHighlightKey = queryKeys.threadSelectionHighlights(
    otherApiUrl,
    "project-1",
    listedThread.id,
    "document-other-api",
    0,
    8,
  );
  const removedAnchorKey = queryKeys.documentChatAnchors(
    apiUrl,
    "document-1",
    0,
    8,
  );
  const removedCitationKey = queryKeys.documentStatementCitationTarget(
    apiUrl,
    "document-1",
    3,
  );
  const otherProjectAnchorKey = queryKeys.documentChatAnchors(
    apiUrl,
    "document-other-project",
    0,
    8,
  );
  const otherProjectCitationKey = queryKeys.documentStatementCitationTarget(
    apiUrl,
    "document-other-project",
    3,
  );
  const otherApiAnchorKey = queryKeys.documentChatAnchors(
    otherApiUrl,
    "document-1",
    0,
    8,
  );
  const otherApiCitationKey = queryKeys.documentStatementCitationTarget(
    otherApiUrl,
    "document-1",
    3,
  );

  queryClient.setQueryData(projectDocumentsKey, [{ id: "document-1" }]);
  queryClient.setQueryData(projectDocumentsPaginationKey, "document-1");
  queryClient.setQueryData(projectDocumentStatusesKey, [
    { id: "document-1", status: "indexed" },
  ]);
  queryClient.setQueryData(projectDocumentSummariesKey, [
    { id: "document-2", status: "indexed", title: "Document 2" },
  ]);
  queryClient.setQueryData(projectDocumentHydrationIdsKey, ["document-2"]);
  queryClient.setQueryData(listKey, [listedThread]);
  queryClient.setQueryData(infiniteKey, {
    pageParams: [{ limit: 1, offset: 0 }],
    pages: [[infiniteThread]],
  } satisfies ProjectThreadInfiniteData);
  queryClient.setQueryData(otherProjectListKey, [otherProjectThread]);
  queryClient.setQueryData(otherApiListKey, [listedThread]);
  queryClient.setQueryData(removedAnchorKey, [
    anchorFixture("anchor-document-1", "document-1", listedThread.id),
  ]);
  queryClient.setQueryData(removedCitationKey, {
    document_id: "document-1",
    statement_index: 3,
  });
  queryClient.setQueryData(otherProjectAnchorKey, [
    anchorFixture(
      "anchor-other-project",
      "document-other-project",
      otherProjectThread.id,
    ),
  ]);
  queryClient.setQueryData(otherProjectCitationKey, {
    document_id: "document-other-project",
    statement_index: 3,
  });
  queryClient.setQueryData(otherApiAnchorKey, [
    anchorFixture("anchor-other-api", "document-1", listedThread.id),
  ]);
  queryClient.setQueryData(otherApiCitationKey, {
    document_id: "document-1",
    statement_index: 3,
  });

  const removedHighlightResults = removedHighlightKeys.map((queryKey) => {
    queryClient.setQueryData(queryKey, ["geometry"]);
    const results: (string[] | undefined)[] = [];
    const observer = new QueryObserver<string[]>(queryClient, {
      queryKey,
      queryFn: () => new Promise<string[]>(() => undefined),
      staleTime: Number.POSITIVE_INFINITY,
    });
    const unsubscribe = observer.subscribe((result) => {
      results.push(result.data);
    });
    t.after(unsubscribe);
    return results;
  });
  const highlightOnlyLifecycle: string[] = [];
  t.after(
    queryClient.getQueryCache().subscribe((event) => {
      if (
        event.type === "removed" &&
        isDeepStrictEqual(event.query.queryKey, removedHighlightKeys.at(-1))
      ) {
        highlightOnlyLifecycle.push("removed");
      }
    }),
  );
  const highlightOnlyResults = removedHighlightResults.at(-1)!;
  const highlightOnlyResultCount = highlightOnlyResults.length;
  const highlightOnlyObserver = new QueryObserver<string[]>(queryClient, {
    queryKey: removedHighlightKeys.at(-1)!,
    queryFn: () => new Promise<string[]>(() => undefined),
    staleTime: Number.POSITIVE_INFINITY,
  });
  t.after(
    highlightOnlyObserver.subscribe((result) => {
      if (isDeepStrictEqual(result.data, [])) {
        highlightOnlyLifecycle.push("empty");
      }
    }),
  );
  queryClient.setQueryData(otherProjectHighlightKey, ["other-geometry"]);
  queryClient.setQueryData(otherApiHighlightKey, ["other-api-geometry"]);
  const otherProjectHighlightResults: (string[] | undefined)[] = [];
  const otherProjectObserver = new QueryObserver<string[]>(queryClient, {
    queryKey: otherProjectHighlightKey,
    queryFn: () => new Promise<string[]>(() => undefined),
    staleTime: Number.POSITIVE_INFINITY,
  });
  t.after(
    otherProjectObserver.subscribe((result) => {
      otherProjectHighlightResults.push(result.data);
    }),
  );
  const otherApiHighlightResults: (string[] | undefined)[] = [];
  const otherApiObserver = new QueryObserver<string[]>(queryClient, {
    queryKey: otherApiHighlightKey,
    queryFn: () => new Promise<string[]>(() => undefined),
    staleTime: Number.POSITIVE_INFINITY,
  });
  t.after(
    otherApiObserver.subscribe((result) => {
      otherApiHighlightResults.push(result.data);
    }),
  );

  for (const thread of removedThreads) {
    queryClient.setQueryData(queryKeys.chatThread(apiUrl, thread.id), thread);
    queryClient.setQueryData(queryKeys.threadMessages(apiUrl, thread.id), [
      { id: `message-${thread.id}` },
    ]);
  }
  queryClient.setQueryData(
    queryKeys.chatThread(apiUrl, otherProjectThread.id),
    otherProjectThread,
  );
  queryClient.setQueryData(
    queryKeys.threadMessages(apiUrl, otherProjectThread.id),
    [{ id: "message-other-project" }],
  );
  queryClient.setQueryData(
    queryKeys.chatThread(otherApiUrl, listedThread.id),
    listedThread,
  );
  queryClient.setQueryData(
    queryKeys.threadMessages(otherApiUrl, listedThread.id),
    [{ id: "message-other-api" }],
  );

  removeDeletedProjectFromCache(queryClient, {
    apiUrl,
    projectId: "project-1",
  });

  assert.equal(queryClient.getQueryData(projectDocumentsKey), undefined);
  assert.equal(
    queryClient.getQueryData(projectDocumentsPaginationKey),
    undefined,
  );
  assert.equal(queryClient.getQueryData(projectDocumentStatusesKey), undefined);
  assert.equal(
    queryClient.getQueryData(projectDocumentSummariesKey),
    undefined,
  );
  assert.equal(
    queryClient.getQueryData(projectDocumentHydrationIdsKey),
    undefined,
  );
  assert.equal(queryClient.getQueryData(listKey), undefined);
  assert.equal(queryClient.getQueryData(infiniteKey), undefined);
  for (const thread of removedThreads) {
    assert.equal(
      queryClient.getQueryData(queryKeys.chatThread(apiUrl, thread.id)),
      undefined,
    );
    assert.equal(
      queryClient.getQueryData(queryKeys.threadMessages(apiUrl, thread.id)),
      undefined,
    );
  }
  removedHighlightKeys.forEach((queryKey, index) => {
    assert.ok(
      removedHighlightResults[index]?.some((data) =>
        isDeepStrictEqual(data, []),
      ),
    );
    assert.equal(queryClient.getQueryState(queryKey), undefined);
  });
  assert.equal(highlightOnlyResults.length, highlightOnlyResultCount + 1);
  assert.deepEqual(highlightOnlyLifecycle, ["empty", "removed"]);
  assert.equal(queryClient.getQueryData(removedAnchorKey), undefined);
  assert.equal(queryClient.getQueryData(removedCitationKey), undefined);

  assert.deepEqual(queryClient.getQueryData(otherProjectListKey), [
    otherProjectThread,
  ]);
  assert.deepEqual(
    queryClient.getQueryData(
      queryKeys.chatThread(apiUrl, otherProjectThread.id),
    ),
    otherProjectThread,
  );
  assert.deepEqual(
    queryClient.getQueryData(
      queryKeys.threadMessages(apiUrl, otherProjectThread.id),
    ),
    [{ id: "message-other-project" }],
  );
  assert.deepEqual(queryClient.getQueryData(otherApiListKey), [listedThread]);
  assert.deepEqual(
    queryClient.getQueryData(
      queryKeys.chatThread(otherApiUrl, listedThread.id),
    ),
    listedThread,
  );
  assert.deepEqual(
    queryClient.getQueryData(
      queryKeys.threadMessages(otherApiUrl, listedThread.id),
    ),
    [{ id: "message-other-api" }],
  );
  assert.deepEqual(queryClient.getQueryData(otherProjectHighlightKey), [
    "other-geometry",
  ]);
  assert.equal(
    otherProjectHighlightResults.some((data) => isDeepStrictEqual(data, [])),
    false,
  );
  assert.deepEqual(queryClient.getQueryData(otherApiHighlightKey), [
    "other-api-geometry",
  ]);
  assert.equal(
    otherApiHighlightResults.some((data) => isDeepStrictEqual(data, [])),
    false,
  );
  assert.deepEqual(queryClient.getQueryData(otherProjectAnchorKey), [
    anchorFixture(
      "anchor-other-project",
      "document-other-project",
      otherProjectThread.id,
    ),
  ]);
  assert.deepEqual(queryClient.getQueryData(otherProjectCitationKey), {
    document_id: "document-other-project",
    statement_index: 3,
  });
  assert.deepEqual(queryClient.getQueryData(otherApiAnchorKey), [
    anchorFixture("anchor-other-api", "document-1", listedThread.id),
  ]);
  assert.deepEqual(queryClient.getQueryData(otherApiCitationKey), {
    document_id: "document-1",
    statement_index: 3,
  });
});

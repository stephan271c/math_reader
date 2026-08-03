import test from "node:test";
import assert from "node:assert/strict";
import { isDeepStrictEqual } from "node:util";
import { QueryClient } from "@tanstack/react-query";

import type {
  ChatAnchorOverlayPageRead,
  ChatAnchorOverlayRead,
} from "@/lib/api/backend";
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
    pages: [],
    preview: "Open conversation",
    thread_id: threadId,
  };
}

function anchorPage(items: ChatAnchorOverlayRead[]): ChatAnchorOverlayPageRead {
  return { items, next_cursor: null };
}

test("deleted-thread cleanup removes every scoped representation and owns detail removal once", (t) => {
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
  queryClient.setQueryData(
    firstAnchorsKey,
    anchorPage([
      anchorFixture("anchor-remove-1", "doc-1", deletedThread.id),
      anchorFixture("anchor-keep-1", "doc-1", siblingThread.id),
    ]),
  );
  queryClient.setQueryData(
    secondAnchorsKey,
    anchorPage([
      anchorFixture("anchor-remove-2", "doc-2", deletedThread.id),
      anchorFixture("anchor-keep-2", "doc-2", siblingThread.id),
    ]),
  );
  queryClient.setQueryData(
    otherApiAnchorsKey,
    anchorPage([anchorFixture("anchor-other-api", "doc-1", deletedThread.id)]),
  );

  const removals: Parameters<QueryClient["removeQueries"]>[0][] = [];
  const removeQueries = queryClient.removeQueries.bind(queryClient);
  t.mock.method(
    queryClient,
    "removeQueries",
    (filters: Parameters<QueryClient["removeQueries"]>[0]) => {
      removals.push(filters);
      return removeQueries(filters);
    },
  );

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
  assert.deepEqual(
    queryClient.getQueryData(firstAnchorsKey),
    anchorPage([anchorFixture("anchor-keep-1", "doc-1", siblingThread.id)]),
  );
  assert.deepEqual(
    queryClient.getQueryData(secondAnchorsKey),
    anchorPage([anchorFixture("anchor-keep-2", "doc-2", siblingThread.id)]),
  );
  assert.equal(
    removals.filter(
      (filters) =>
        filters?.exact === true &&
        isDeepStrictEqual(filters.queryKey, detailKey),
    ).length,
    1,
  );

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
  assert.deepEqual(
    queryClient.getQueryData(otherApiAnchorsKey),
    anchorPage([anchorFixture("anchor-other-api", "doc-1", deletedThread.id)]),
  );
});

test("project deletion removes list-discovered and direct-only thread details", () => {
  const queryClient = new QueryClient();
  const listedThread = threadFixture("thread-listed");
  const infiniteThread = threadFixture("thread-infinite");
  const directThread = threadFixture("thread-direct");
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
});

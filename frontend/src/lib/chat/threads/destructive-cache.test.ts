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
  const detailKey = queryKeys.chatThread(deletedThread.id);
  const siblingDetailKey = queryKeys.chatThread(siblingThread.id);
  const listKey = queryKeys.projectThreads(deletedThread.project_id);
  const infiniteKey = queryKeys.projectThreadsInfinite(
    deletedThread.project_id,
    "folderPreview",
  );
  const otherProjectListKey = queryKeys.projectThreads("project-2");
  const messagesKey = queryKeys.threadMessages(deletedThread.id);
  const siblingMessagesKey = queryKeys.threadMessages(siblingThread.id);
  const firstAnchorsKey = queryKeys.documentChatAnchors("doc-1", 0, 0);
  const secondAnchorsKey = queryKeys.documentChatAnchors("doc-2", 1, 1);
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
  queryClient.setQueryData(messagesKey, [{ id: "message-remove" }]);
  queryClient.setQueryData(siblingMessagesKey, [{ id: "message-keep" }]);
  queryClient.setQueryData(firstAnchorsKey, [
    anchorFixture("anchor-remove-1", "doc-1", deletedThread.id),
    anchorFixture("anchor-keep-1", "doc-1", siblingThread.id),
  ]);
  queryClient.setQueryData(secondAnchorsKey, [
    anchorFixture("anchor-remove-2", "doc-2", deletedThread.id),
    anchorFixture("anchor-keep-2", "doc-2", siblingThread.id),
  ]);

  removeDeletedThreadFromCache(queryClient, {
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
  assert.deepEqual(queryClient.getQueryData(siblingMessagesKey), [
    { id: "message-keep" },
  ]);
});

test("project deletion empties and removes every captured thread highlight family", (t) => {
  const queryClient = new QueryClient();
  const listedThread = threadFixture("thread-listed");
  const infiniteThread = threadFixture("thread-infinite");
  const directThread = threadFixture("thread-direct");
  const highlightOnlyThread = threadFixture("thread-highlight-only");
  const otherProjectThread = threadFixture("thread-other", "project-2");
  const projectDocumentsKey = queryKeys.projectDocuments("project-1");
  const projectDocumentsPaginationKey =
    queryKeys.projectDocumentsPagination("project-1");
  const projectDocumentStatusesKey = queryKeys.projectDocumentStatuses(
    "project-1",
    ["document-1"],
  );
  const projectDocumentSummariesKey = queryKeys.projectDocumentSummaries(
    "project-1",
    ["document-2"],
  );
  const projectDocumentHydrationIdsKey =
    queryKeys.projectDocumentHydrationIds("project-1");
  const listKey = queryKeys.projectThreads("project-1");
  const infiniteKey = queryKeys.projectThreadsInfinite(
    "project-1",
    "folderPreview",
  );
  const otherProjectListKey = queryKeys.projectThreads("project-2");
  const removedThreads = [listedThread, infiniteThread, directThread];
  const removedHighlightKeys = [...removedThreads, highlightOnlyThread].map(
    (thread) =>
      queryKeys.threadSelectionHighlights(
        "project-1",
        thread.id,
        `document-${thread.id}`,
        0,
        8,
      ),
  );
  const otherProjectHighlightKey = queryKeys.threadSelectionHighlights(
    "project-2",
    otherProjectThread.id,
    "document-other",
    0,
    8,
  );
  const additionalDocumentHighlightKey = queryKeys.threadSelectionHighlights(
    "project-1",
    listedThread.id,
    "document-additional",
    0,
    8,
  );
  const removedAnchorKey = queryKeys.documentChatAnchors("document-1", 0, 8);
  const removedCitationKey = queryKeys.documentStatementCitationTarget(
    "document-1",
    3,
  );
  const otherProjectAnchorKey = queryKeys.documentChatAnchors(
    "document-other-project",
    0,
    8,
  );
  const otherProjectCitationKey = queryKeys.documentStatementCitationTarget(
    "document-other-project",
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
  queryClient.setQueryData(additionalDocumentHighlightKey, [
    "additional-geometry",
  ]);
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
  const additionalDocumentHighlightResults: (string[] | undefined)[] = [];
  const additionalDocumentHighlightObserver = new QueryObserver<string[]>(
    queryClient,
    {
      queryKey: additionalDocumentHighlightKey,
      queryFn: () => new Promise<string[]>(() => undefined),
      staleTime: Number.POSITIVE_INFINITY,
    },
  );
  t.after(
    additionalDocumentHighlightObserver.subscribe((result) => {
      additionalDocumentHighlightResults.push(result.data);
    }),
  );

  for (const thread of removedThreads) {
    queryClient.setQueryData(queryKeys.chatThread(thread.id), thread);
    queryClient.setQueryData(queryKeys.threadMessages(thread.id), [
      { id: `message-${thread.id}` },
    ]);
  }
  queryClient.setQueryData(
    queryKeys.chatThread(otherProjectThread.id),
    otherProjectThread,
  );
  queryClient.setQueryData(queryKeys.threadMessages(otherProjectThread.id), [
    { id: "message-other-project" },
  ]);

  removeDeletedProjectFromCache(queryClient, {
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
      queryClient.getQueryData(queryKeys.chatThread(thread.id)),
      undefined,
    );
    assert.equal(
      queryClient.getQueryData(queryKeys.threadMessages(thread.id)),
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
    queryClient.getQueryData(queryKeys.chatThread(otherProjectThread.id)),
    otherProjectThread,
  );
  assert.deepEqual(
    queryClient.getQueryData(queryKeys.threadMessages(otherProjectThread.id)),
    [{ id: "message-other-project" }],
  );
  assert.deepEqual(queryClient.getQueryData(otherProjectHighlightKey), [
    "other-geometry",
  ]);
  assert.equal(
    otherProjectHighlightResults.some((data) => isDeepStrictEqual(data, [])),
    false,
  );
  assert.equal(
    queryClient.getQueryData(additionalDocumentHighlightKey),
    undefined,
  );
  assert.equal(
    additionalDocumentHighlightResults.some((data) =>
      isDeepStrictEqual(data, []),
    ),
    true,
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
});

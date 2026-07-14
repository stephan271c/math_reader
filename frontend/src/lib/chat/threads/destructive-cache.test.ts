import test from "node:test";
import assert from "node:assert/strict";
import { QueryClient } from "@tanstack/react-query";

import type { ChatThread } from "@/lib/chat/types";
import { removeDeletedThreadFromCache } from "@/lib/chat/threads/destructive-cache";
import { queryKeys } from "@/lib/query-keys";

const apiUrl = "http://api.test";

function threadFixture(): ChatThread {
  return {
    created_at: "2026-06-22T12:00:00.000Z",
    id: "thread-1",
    preview: "Thread 1",
    project_id: "project-1",
    title: "Thread 1",
    updated_at: "2026-06-22T12:00:00.000Z",
    workspaceState: {
      activeDocumentId: null,
      openDocumentIds: [],
      pageByDocumentId: {},
      schemaVersion: 1,
    },
  };
}

test("removeDeletedThreadFromCache evicts the deleted thread detail", () => {
  const queryClient = new QueryClient();
  const thread = threadFixture();
  queryClient.setQueryData(queryKeys.chatThread(apiUrl, thread.id), thread);
  queryClient.setQueryData(
    queryKeys.projectThreads(apiUrl, thread.project_id),
    [thread],
  );

  removeDeletedThreadFromCache(queryClient, {
    apiUrl,
    projectId: thread.project_id,
    threadId: thread.id,
  });

  assert.equal(
    queryClient.getQueryData(queryKeys.chatThread(apiUrl, thread.id)),
    undefined,
  );
  assert.deepEqual(
    queryClient.getQueryData(
      queryKeys.projectThreads(apiUrl, thread.project_id),
    ),
    [],
  );
});

import test from "node:test";
import assert from "node:assert/strict";
import { QueryClient } from "@tanstack/react-query";

import { canonicalThreadId } from "@/lib/chat/canonical-thread-id";
import { queryKeys } from "@/lib/query-keys";
import { invalidateThreadSelectionHighlightMutationScope } from "./selection-highlight-cache";

test("exact highlight freshness cancels before invalidating only intersecting ranges", async () => {
  const queryClient = new QueryClient();
  const threadId = canonicalThreadId("thread-1");
  const overlapping = queryKeys.threadSelectionHighlights(
    "http://api.test",
    "project-1",
    threadId,
    "document-1",
    0,
    8,
  );
  const disjoint = queryKeys.threadSelectionHighlights(
    "http://api.test",
    "project-1",
    threadId,
    "document-1",
    9,
    17,
  );
  const foreignThread = queryKeys.threadSelectionHighlights(
    "http://api.test",
    "project-1",
    canonicalThreadId("thread-2"),
    "document-1",
    0,
    8,
  );
  for (const key of [overlapping, disjoint, foreignThread]) {
    queryClient.setQueryData(key, []);
  }
  const operations: string[] = [];
  const cancel = queryClient.cancelQueries.bind(queryClient);
  const invalidate = queryClient.invalidateQueries.bind(queryClient);
  queryClient.cancelQueries = async (filters) => {
    operations.push("cancel");
    return cancel(filters);
  };
  queryClient.invalidateQueries = async (filters, options) => {
    operations.push("invalidate");
    return invalidate(filters, options);
  };

  await invalidateThreadSelectionHighlightMutationScope(queryClient, {
    apiUrl: "http://api.test",
    projectId: "project-1",
    scope: {
      kind: "exact",
      targets: [{ documentId: "document-1", pageIndex: 4 }],
    },
    threadId,
  });

  assert.deepEqual(operations, ["cancel", "invalidate"]);
  assert.equal(queryClient.getQueryState(overlapping)?.isInvalidated, true);
  assert.equal(queryClient.getQueryState(disjoint)?.isInvalidated, false);
  assert.equal(queryClient.getQueryState(foreignThread)?.isInvalidated, false);
});

test("unknown edit freshness clears then invalidates the selected thread root only", async () => {
  const queryClient = new QueryClient();
  const threadId = canonicalThreadId("thread-1");
  const selected = queryKeys.threadSelectionHighlights(
    "http://api.test",
    "project-1",
    threadId,
    "document-1",
    0,
    8,
  );
  const foreignProject = queryKeys.threadSelectionHighlights(
    "http://api.test",
    "project-2",
    threadId,
    "document-1",
    0,
    8,
  );
  queryClient.setQueryData(selected, [{ page_index: 1 }]);
  queryClient.setQueryData(foreignProject, [{ page_index: 2 }]);

  await invalidateThreadSelectionHighlightMutationScope(queryClient, {
    apiUrl: "http://api.test",
    projectId: "project-1",
    scope: { kind: "unknown" },
    threadId,
  });

  assert.equal(queryClient.getQueryState(selected)?.isInvalidated, true);
  assert.equal(queryClient.getQueryState(foreignProject)?.isInvalidated, false);
  assert.deepEqual(queryClient.getQueryData(selected), []);
  assert.deepEqual(queryClient.getQueryData(foreignProject), [
    { page_index: 2 },
  ]);
});

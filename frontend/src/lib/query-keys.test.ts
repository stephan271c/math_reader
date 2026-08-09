import assert from "node:assert/strict";
import test from "node:test";

import { QueryClient } from "@tanstack/react-query";

import { SELECTED_PROJECT_THREAD_HISTORY_PROFILE_KEY } from "@/lib/chat/threads/history-cache";
import { PROJECT_FOLDER_THREAD_PREVIEW_PROFILE_KEY } from "@/sections/navigation/thread-pagination-profile";
import { queryKeys } from "./query-keys";

test("document query lookup and invalidation stay inside one backend and project", async () => {
  const queryClient = new QueryClient();
  const projectKey = queryKeys.projectDocuments(
    "http://api-a.test",
    "project-1",
  );
  const scopedKeys = [
    projectKey,
    queryKeys.projectDocumentsPagination("http://api-a.test", "project-1"),
    queryKeys.projectDocumentStatuses("http://api-a.test", "project-1", [
      "doc-1",
    ]),
  ];
  const foreignKeys = [
    queryKeys.projectDocuments("http://api-b.test", "project-1"),
    queryKeys.projectDocuments("http://api-a.test", "project-2"),
  ];

  for (const [index, queryKey] of [...scopedKeys, ...foreignKeys].entries()) {
    queryClient.setQueryData(queryKey, { index });
  }

  await queryClient.invalidateQueries({
    queryKey: projectKey,
    refetchType: "none",
  });

  for (const queryKey of scopedKeys) {
    assert.equal(queryClient.getQueryState(queryKey)?.isInvalidated, true);
  }
  for (const queryKey of foreignKeys) {
    assert.equal(queryClient.getQueryState(queryKey)?.isInvalidated, false);
  }
});

test("thread pagination profiles address independent caches", () => {
  const queryClient = new QueryClient();
  const previewKey = queryKeys.projectThreadsInfinite(
    "http://api-a.test",
    "project-1",
    PROJECT_FOLDER_THREAD_PREVIEW_PROFILE_KEY,
  );
  const historyKey = queryKeys.projectThreadsInfinite(
    "http://api-a.test",
    "project-1",
    SELECTED_PROJECT_THREAD_HISTORY_PROFILE_KEY,
  );

  queryClient.setQueryData(previewKey, { pages: ["preview"] });
  queryClient.setQueryData(historyKey, { pages: ["history"] });

  assert.deepEqual(queryClient.getQueryData(previewKey), {
    pages: ["preview"],
  });
  assert.deepEqual(queryClient.getQueryData(historyKey), {
    pages: ["history"],
  });
  assert.deepEqual(
    queryClient.getQueryData(
      queryKeys.projectThreadsInfinite(
        "http://api-a.test",
        "project-1",
        PROJECT_FOLDER_THREAD_PREVIEW_PROFILE_KEY,
      ),
    ),
    { pages: ["preview"] },
  );
});

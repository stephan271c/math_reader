import assert from "node:assert/strict";
import test from "node:test";

import { QueryClient } from "@tanstack/react-query";

import { SELECTED_PROJECT_THREAD_HISTORY_PROFILE_KEY } from "@/lib/chat/threads/history-cache";
import { projectsQueryOptions } from "@/lib/workspace/query-options";
import { PROJECT_FOLDER_THREAD_PREVIEW_PROFILE_KEY } from "@/sections/navigation/thread-pagination-profile";
import { mutationKeys, queryKeys } from "./query-keys";

test("query and mutation keys contain logical identities but no backend origin", () => {
  const keys = [
    queryKeys.projects(),
    queryKeys.projectDocuments("project-1"),
    queryKeys.projectThreadsInfinite(
      "project-1",
      PROJECT_FOLDER_THREAD_PREVIEW_PROFILE_KEY,
    ),
    mutationKeys.uploadDocument(),
  ];

  for (const key of keys) {
    assert.equal(JSON.stringify(key).includes("http"), false);
  }
  assert.deepEqual(queryKeys.projects(), ["backend", "projects"]);
});

test("server and browser transports hydrate the same logical project cache", () => {
  const browserOptions = projectsQueryOptions("https://public.example.test");
  const serverOptions = projectsQueryOptions("https://public.example.test", {
    transportApiUrl: "http://backend:8000",
  });

  assert.deepEqual(serverOptions.queryKey, browserOptions.queryKey);
  assert.deepEqual(serverOptions.queryKey, queryKeys.projects());
});

test("document invalidation stays inside one project", async () => {
  const queryClient = new QueryClient();
  const projectKey = queryKeys.projectDocuments("project-1");
  const scopedKeys = [
    projectKey,
    queryKeys.projectDocumentsPagination("project-1"),
    queryKeys.projectDocumentStatuses("project-1", ["doc-1"]),
  ];
  const foreignKey = queryKeys.projectDocuments("project-2");

  for (const [index, queryKey] of [...scopedKeys, foreignKey].entries()) {
    queryClient.setQueryData(queryKey, { index });
  }

  await queryClient.invalidateQueries({
    queryKey: projectKey,
    refetchType: "none",
  });

  for (const queryKey of scopedKeys) {
    assert.equal(queryClient.getQueryState(queryKey)?.isInvalidated, true);
  }
  assert.equal(queryClient.getQueryState(foreignKey)?.isInvalidated, false);
});

test("thread pagination profiles address independent caches", () => {
  const queryClient = new QueryClient();
  const previewKey = queryKeys.projectThreadsInfinite(
    "project-1",
    PROJECT_FOLDER_THREAD_PREVIEW_PROFILE_KEY,
  );
  const historyKey = queryKeys.projectThreadsInfinite(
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
        "project-1",
        PROJECT_FOLDER_THREAD_PREVIEW_PROFILE_KEY,
      ),
    ),
    { pages: ["preview"] },
  );
});

import test from "node:test";
import assert from "node:assert/strict";
import { readdirSync, readFileSync, statSync } from "node:fs";
import { join, relative, sep } from "node:path";
import { QueryClient } from "@tanstack/react-query";

import type { ChatThread } from "@/lib/chat-types";
import {
  SELECTED_PROJECT_THREAD_HISTORY_PAGINATION,
  SELECTED_PROJECT_THREAD_HISTORY_PROFILE_KEY,
  selectedProjectThreadHistoryInfiniteData,
  selectedProjectThreadHistoryInfiniteKey,
} from "@/lib/project-thread-history-cache";
import { renderedProjectThreadsFromInfiniteData } from "@/lib/project-thread-pagination";
import { queryKeys } from "@/lib/query-keys";

const apiUrl = "http://api.test";
const now = "2026-06-27T12:00:00.000Z";

const RAW_SELECTED_HISTORY_KEY_PATTERN =
  /queryKeys\.projectThreadsInfinite\([\s\S]{0,400}\bSELECTED_PROJECT_THREAD_HISTORY_PROFILE_KEY\b/g;

const RAW_SELECTED_HISTORY_KEY_OWNER =
  "lib/project-thread-history-cache.ts";

function threadFixture(id: string, projectId: string): ChatThread {
  return {
    created_at: now,
    id,
    preview: id,
    project_id: projectId,
    title: id,
    updated_at: now,
    workspaceState: {
      activeDocumentId: null,
      openDocumentIds: [],
      pageByDocumentId: {},
      schemaVersion: 1,
    },
  };
}

function sourceFiles(root: string): string[] {
  return readdirSync(root).flatMap((entry) => {
    const path = join(root, entry);
    const stat = statSync(path);
    if (stat.isDirectory()) {
      return sourceFiles(path);
    }
    if (!/\.(ts|tsx)$/.test(entry)) {
      return [];
    }
    if (
      entry.includes(".test.") ||
      entry.endsWith("test-utils.ts") ||
      entry.endsWith("test-utils.tsx")
    ) {
      return [];
    }
    return [path];
  });
}

test("selected project thread history helpers own the canonical cache contract", () => {
  const queryClient = new QueryClient();
  const selectedKey = selectedProjectThreadHistoryInfiniteKey(
    apiUrl,
    "project-1",
  );
  const selectedData = selectedProjectThreadHistoryInfiniteData([
    threadFixture("thread-selected", "project-1"),
  ]);

  queryClient.setQueryData(selectedKey, selectedData);

  assert.deepEqual(
    queryClient.getQueryData(selectedKey),
    selectedProjectThreadHistoryInfiniteData([
      threadFixture("thread-selected", "project-1"),
    ]),
  );
  assert.deepEqual(
    renderedProjectThreadsFromInfiniteData(
      SELECTED_PROJECT_THREAD_HISTORY_PAGINATION,
      queryClient.getQueryData(selectedKey),
    ).map((thread) => thread.id),
    ["thread-selected"],
  );
  assert.deepEqual(selectedKey, [
    "backend",
    apiUrl,
    "projects",
    "project-1",
    "threads",
    "infinite",
    SELECTED_PROJECT_THREAD_HISTORY_PROFILE_KEY,
  ]);
});

test("selected-shaped data under another profile is not selected history", () => {
  const queryClient = new QueryClient();
  const selectedKey = selectedProjectThreadHistoryInfiniteKey(
    apiUrl,
    "project-1",
  );
  const otherProfileKey = queryKeys.projectThreadsInfinite(
    apiUrl,
    "project-1",
    "nonCanonicalSelectedShape",
  );
  const otherProfileData = selectedProjectThreadHistoryInfiniteData([
    threadFixture("thread-other-profile", "project-1"),
  ]);
  const selectedData = selectedProjectThreadHistoryInfiniteData([
    threadFixture("thread-selected", "project-1"),
  ]);

  queryClient.setQueryData(otherProfileKey, otherProfileData);

  assert.equal(queryClient.getQueryData(selectedKey), undefined);

  queryClient.setQueryData(selectedKey, selectedData);

  assert.deepEqual(
    renderedProjectThreadsFromInfiniteData(
      SELECTED_PROJECT_THREAD_HISTORY_PAGINATION,
      queryClient.getQueryData(selectedKey),
    ).map((thread) => thread.id),
    ["thread-selected"],
  );
  assert.deepEqual(queryClient.getQueryData(otherProfileKey), otherProfileData);
});

test("selected history raw query-key construction stays behind the helper boundary", () => {
  // This is a secondary leak detector. Behavior coverage above proves the
  // helper-owned cache contract; this only catches production call sites that
  // bypass the named selected-history helper with the raw profile key.
  const srcRoot = join(process.cwd(), "src");
  const violations = sourceFiles(srcRoot).flatMap((file) => {
    const relativePath = relative(srcRoot, file).split(sep).join("/");
    if (relativePath === RAW_SELECTED_HISTORY_KEY_OWNER) {
      return [];
    }

    const source = readFileSync(file, "utf8");
    const matches = source.match(RAW_SELECTED_HISTORY_KEY_PATTERN) ?? [];
    return matches.map(() => relativePath);
  });

  assert.deepEqual(violations, []);
});

import "@/test/dom-test-setup";

import test from "node:test";
import assert from "node:assert/strict";
import { readdirSync, readFileSync, statSync } from "node:fs";
import { join, relative, sep } from "node:path";
import { createElement, useEffect, type ReactNode } from "react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, waitFor } from "@testing-library/react";

import type { ChatThread } from "@/lib/chat-types";
import type { InitialWorkspaceData } from "@/lib/initial-workspace-data";
import {
  SELECTED_PROJECT_THREAD_HISTORY_PAGINATION,
  SELECTED_PROJECT_THREAD_HISTORY_PROFILE,
  SELECTED_PROJECT_THREAD_HISTORY_PROFILE_KEY,
  selectedProjectThreadHistoryInfiniteData,
  selectedProjectThreadHistoryInfiniteKey,
} from "@/lib/project-thread-history-cache";
import { renderedProjectThreadsFromInfiniteData } from "@/lib/project-thread-pagination";
import { queryKeys } from "@/lib/query-keys";
import { seedInitialWorkspaceQueryData } from "@/providers/query-client-provider";
import { useProjectThreadsInfinite } from "@/hooks/use-server-state";

const apiUrl = "http://api.test";
const now = "2026-06-27T12:00:00.000Z";

const RAW_SELECTED_HISTORY_KEY_PATTERN =
  /queryKeys\.projectThreadsInfinite\([\s\S]{0,400}(?:\bSELECTED_PROJECT_THREAD_HISTORY_PROFILE_KEY\b|["']selectedHistory["'])/g;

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

function createTestQueryClient(): QueryClient {
  return new QueryClient({
    defaultOptions: {
      mutations: { gcTime: Infinity, retry: false },
      queries: { gcTime: Infinity, retry: false, staleTime: Infinity },
    },
  });
}

function initialWorkspaceData(threads: ChatThread[] | undefined) {
  return {
    activeProjectId: "project-1",
    apiUrl,
    assistantId: "assistant-1",
    hasProjectIdQuery: true,
    projectDocuments: [],
    projects: [],
    requestedProjectId: "project-1",
    threads,
  } satisfies InitialWorkspaceData;
}

type SelectedHistorySnapshot = ReturnType<typeof useProjectThreadsInfinite>;

function QueryHarness({
  children,
  queryClient,
}: {
  children?: ReactNode;
  queryClient: QueryClient;
}) {
  return createElement(QueryClientProvider, { client: queryClient }, children);
}

function SelectedHistoryProbe({
  onSnapshot,
}: {
  onSnapshot: (snapshot: SelectedHistorySnapshot) => void;
}) {
  const snapshot = useProjectThreadsInfinite(
    apiUrl,
    "project-1",
    SELECTED_PROJECT_THREAD_HISTORY_PROFILE,
    { enabled: false },
  );

  useEffect(() => {
    onSnapshot(snapshot);
  }, [onSnapshot, snapshot]);

  return null;
}

async function renderSelectedHistoryFromCache(
  queryClient: QueryClient,
): Promise<SelectedHistorySnapshot> {
  let latestSnapshot: SelectedHistorySnapshot | null = null;
  const view = render(
    createElement(
      QueryHarness,
      { queryClient },
      createElement(SelectedHistoryProbe, {
        onSnapshot: (snapshot) => {
          latestSnapshot = snapshot;
        },
      }),
    ),
  );

  await waitFor(() => {
    assert.ok(latestSnapshot);
  });
  view.unmount();
  const snapshot = latestSnapshot;
  assert.ok(snapshot);
  return snapshot;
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

test("initial workspace seeding is read by the selected-history query path", async () => {
  const queryClient = createTestQueryClient();
  const threads = [threadFixture("thread-selected", "project-1")];

  seedInitialWorkspaceQueryData(queryClient, initialWorkspaceData(threads));
  const snapshot = await renderSelectedHistoryFromCache(queryClient);

  assert.deepEqual(snapshot.threads.map((thread) => thread.id), [
    "thread-selected",
  ]);
  assert.deepEqual(
    renderedProjectThreadsFromInfiniteData(
      SELECTED_PROJECT_THREAD_HISTORY_PAGINATION,
      queryClient.getQueryData(
        selectedProjectThreadHistoryInfiniteKey(apiUrl, "project-1"),
      ),
    ).map((thread) => thread.id),
    ["thread-selected"],
  );
  assert.deepEqual(
    selectedProjectThreadHistoryInfiniteKey(apiUrl, "project-1"),
    [
      "backend",
      apiUrl,
      "projects",
      "project-1",
      "threads",
      "infinite",
      SELECTED_PROJECT_THREAD_HISTORY_PROFILE_KEY,
    ],
  );
});

test("selected-shaped data under another profile is ignored by the selected-history query path", async () => {
  const queryClient = createTestQueryClient();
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

  queryClient.setQueryData(otherProfileKey, otherProfileData);

  const emptySnapshot = await renderSelectedHistoryFromCache(queryClient);
  assert.deepEqual(emptySnapshot.threads, []);
  assert.equal(queryClient.getQueryData(selectedKey), undefined);

  seedInitialWorkspaceQueryData(
    queryClient,
    initialWorkspaceData([threadFixture("thread-selected", "project-1")]),
  );
  const selectedSnapshot = await renderSelectedHistoryFromCache(queryClient);

  assert.deepEqual(
    selectedSnapshot.threads.map((thread) => thread.id),
    ["thread-selected"],
  );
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

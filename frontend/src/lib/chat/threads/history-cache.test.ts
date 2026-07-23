import "@/test/dom-test-setup";

import test from "node:test";
import assert from "node:assert/strict";
import { readdirSync, readFileSync, statSync } from "node:fs";
import { join, relative, sep } from "node:path";
import { createElement, useEffect, type ReactNode } from "react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, waitFor } from "@testing-library/react";

import { canonicalThreadId } from "@/lib/chat/canonical-thread-id";
import type { ChatThread, PdfChatMessage } from "@/lib/chat/types";
import {
  reconcileCleanChatHistory,
  SELECTED_PROJECT_THREAD_HISTORY_PAGINATION,
  SELECTED_PROJECT_THREAD_HISTORY_PROFILE,
  SELECTED_PROJECT_THREAD_HISTORY_PROFILE_KEY,
  selectedProjectThreadHistoryInfiniteData,
  selectedProjectThreadHistoryInfiniteKey,
} from "@/lib/chat/threads/history-cache";
import { renderedProjectThreadsFromInfiniteData } from "@/lib/chat/threads/pagination";
import { queryKeys } from "@/lib/query-keys";
import { useProjectThreadsInfinite } from "@/hooks/use-server-state";
import {
  installWorkspaceQueryFixture,
  type WorkspaceQueryFixture,
} from "@/test/workspace-query-fixture";

const apiUrl = "http://api.test";
const now = "2026-06-27T12:00:00.000Z";

const RAW_SELECTED_HISTORY_KEY_PATTERN =
  /queryKeys\.projectThreadsInfinite\([\s\S]{0,400}(?:\bSELECTED_PROJECT_THREAD_HISTORY_PROFILE_KEY\b|["']selectedHistory["'])/g;

const RAW_SELECTED_HISTORY_KEY_OWNER = "lib/chat/threads/history-cache.ts";

function threadFixture(id: string, projectId: string): ChatThread {
  return {
    created_at: now,
    id: canonicalThreadId(id),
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

function messageFixture(
  id: string,
  role: "assistant" | "user",
  text: string,
): PdfChatMessage {
  return {
    id,
    role,
    metadata: { backend_message_id: id },
    parts: [
      {
        type: "text",
        text,
        ...(role === "assistant" ? { state: "done" as const } : {}),
      },
    ],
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
    projectDocuments: [],
    projects: [],
    threads,
  } satisfies WorkspaceQueryFixture;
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

test("an initial workspace fixture is read by the selected-history query path", async () => {
  const queryClient = createTestQueryClient();
  const threads = [threadFixture("thread-selected", "project-1")];

  installWorkspaceQueryFixture(queryClient, initialWorkspaceData(threads));
  const snapshot = await renderSelectedHistoryFromCache(queryClient);

  assert.deepEqual(
    snapshot.threads.map((thread) => thread.id),
    ["thread-selected"],
  );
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

  installWorkspaceQueryFixture(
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

test("clean settlement appends only the bounded canonical tail", async () => {
  const queryClient = createTestQueryClient();
  const threadId = canonicalThreadId("11111111-1111-4111-8111-111111111111");
  const existing = [
    messageFixture("human-1", "user", "Question"),
    messageFixture("assistant-1", "assistant", "Answer"),
  ];
  const tail = [
    messageFixture("human-2", "user", "Follow-up"),
    messageFixture("assistant-2", "assistant", "Follow-up answer"),
  ];
  queryClient.setQueryData(
    queryKeys.threadMessages(apiUrl, threadId),
    existing,
  );
  const requests: unknown[][] = [];

  const reconciled = await reconcileCleanChatHistory(
    queryClient,
    apiUrl,
    threadId,
    {
      completedAssistantMessageId: "assistant-2",
      fromMessageId: "human-2",
      requireExistingMessage: false,
    },
    {
      fetchTail: async (...args) => {
        requests.push(args);
        return tail;
      },
    },
  );

  assert.deepEqual(requests, [[apiUrl, threadId, "human-2"]]);
  assert.deepEqual(reconciled, [...existing, ...tail]);
  assert.deepEqual(
    queryClient.getQueryData(queryKeys.threadMessages(apiUrl, threadId)),
    [...existing, ...tail],
  );
});

test("clean edit or regeneration replaces the cached canonical tail", async () => {
  const queryClient = createTestQueryClient();
  const threadId = canonicalThreadId("22222222-2222-4222-8222-222222222222");
  const retainedPrefix = [
    messageFixture("human-1", "user", "Question"),
    messageFixture("assistant-1", "assistant", "Answer"),
  ];
  queryClient.setQueryData(queryKeys.threadMessages(apiUrl, threadId), [
    ...retainedPrefix,
    messageFixture("human-2", "user", "Old follow-up"),
    messageFixture("assistant-old", "assistant", "Old answer"),
  ]);
  const canonicalTail = [
    messageFixture("human-2", "user", "Edited follow-up"),
    messageFixture("assistant-new", "assistant", "Replacement answer"),
  ];

  const reconciled = await reconcileCleanChatHistory(
    queryClient,
    apiUrl,
    threadId,
    {
      completedAssistantMessageId: "assistant-new",
      fromMessageId: "human-2",
      requireExistingMessage: true,
    },
    { fetchTail: async () => canonicalTail },
  );

  assert.deepEqual(reconciled, [...retainedPrefix, ...canonicalTail]);
  assert.equal(
    reconciled.filter((message) => message.id === "assistant-new").length,
    1,
  );
  assert.equal(
    reconciled.some((message) => message.id === "assistant-old"),
    false,
  );
});

test("an invalid clean-settlement tail leaves canonical cache untouched", async () => {
  const queryClient = createTestQueryClient();
  const threadId = canonicalThreadId("33333333-3333-4333-8333-333333333333");
  const existing = [messageFixture("human-1", "user", "Question")];
  queryClient.setQueryData(
    queryKeys.threadMessages(apiUrl, threadId),
    existing,
  );

  await assert.rejects(
    reconcileCleanChatHistory(
      queryClient,
      apiUrl,
      threadId,
      {
        completedAssistantMessageId: "assistant-2",
        fromMessageId: "human-1",
        requireExistingMessage: true,
      },
      {
        fetchTail: async () => [messageFixture("wrong-start", "user", "Wrong")],
      },
    ),
    /did not match the completed stream/,
  );
  assert.deepEqual(
    queryClient.getQueryData(queryKeys.threadMessages(apiUrl, threadId)),
    existing,
  );
});

test("an older clean tail cannot overwrite canonical recovery", async () => {
  const queryClient = createTestQueryClient();
  const threadId = canonicalThreadId("55555555-5555-4555-8555-555555555555");
  const key = queryKeys.threadMessages(apiUrl, threadId);
  queryClient.setQueryData(key, [
    messageFixture("human-1", "user", "Question"),
  ]);

  let resolveTail!: (tail: PdfChatMessage[]) => void;
  const deferredTail = new Promise<PdfChatMessage[]>((resolve) => {
    resolveTail = resolve;
  });
  const pending = reconcileCleanChatHistory(
    queryClient,
    apiUrl,
    threadId,
    {
      completedAssistantMessageId: "assistant-stale",
      fromMessageId: "human-stale",
      requireExistingMessage: false,
    },
    { fetchTail: async () => deferredTail },
  );
  const recovered = [
    messageFixture("human-recovered", "user", "Recovered question"),
    messageFixture("assistant-recovered", "assistant", "Recovered answer"),
  ];
  queryClient.setQueryData(key, recovered);
  resolveTail([
    messageFixture("human-stale", "user", "Stale question"),
    messageFixture("assistant-stale", "assistant", "Stale answer"),
  ]);

  await assert.rejects(pending, /no longer current/);
  assert.deepEqual(queryClient.getQueryData(key), recovered);
});

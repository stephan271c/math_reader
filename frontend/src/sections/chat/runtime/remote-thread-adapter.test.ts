import assert from "node:assert/strict";
import test from "node:test";
import { QueryClient } from "@tanstack/react-query";

import type { ChatThread, ChatThreadSummary } from "@/lib/chat/types";
import { queryKeys } from "@/lib/query-keys";
import type { ThreadWorkspacePayload } from "@/lib/workspace/thread-state";
import type { VisibleWorkspaceScope } from "@/lib/workspace/visible-scope";
import {
  apiUrl,
  projectA,
  projectB,
  threadA,
  threadB,
  threadFixture,
  threadSummaryFixture,
} from "./chat-runtime-http-test-support";
import {
  createRemoteThreadAdapter,
  type RemoteThreadOperations,
} from "./remote-thread-adapter";
import { ThreadOwnershipDirectory } from "./thread-ownership";

const workspacePayload = {
  activeDocumentId: "document-a",
  openDocumentIds: ["document-a"],
  pageByDocumentId: { "document-a": 3 },
};
const thread: ChatThread = {
  ...threadFixture(threadA, projectA),
  title: "New chat",
  workspaceState: { ...workspacePayload },
};

function fixture(
  options: Readonly<{
    captureWorkspace?: () => ThreadWorkspacePayload | null;
    captureScope?: VisibleWorkspaceScope;
    create?: RemoteThreadOperations["create"];
    delete?: RemoteThreadOperations["delete"];
    directory?: (after?: string) => Promise<{
      nextCursor?: string;
      threads: ChatThreadSummary[];
    }>;
    events?: string[];
    projectId?: string;
    rename?: RemoteThreadOperations["rename"];
  }> = {},
) {
  const events = options.events ?? [];
  const ownerships = new ThreadOwnershipDirectory();
  const queryClient = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  });
  let creationTokenSequence = 0;
  const claims: Array<
    Readonly<{
      canonicalId: string | null;
      localThreadId: string;
      projectId: string;
    }>
  > = [];
  const adapter = createRemoteThreadAdapter({
    captureWorkspace: () => {
      const payload = options.captureWorkspace
        ? options.captureWorkspace()
        : workspacePayload;
      return payload
        ? {
            payload,
            scope: options.captureScope ?? {
              apiUrl,
              projectId: options.projectId ?? projectA,
              threadId: null,
            },
          }
        : null;
    },
    claimOwnership: (localThreadId, owner, canonicalId) => {
      claims.push({
        canonicalId,
        localThreadId,
        projectId: owner.projectId,
      });
      return ownerships.claim(localThreadId, owner, canonicalId);
    },
    createCreationToken: () =>
      `stable-creation-token-${++creationTokenSequence}`,
    cleanupActions: {
      detachProjectReaders() {},
      detachThreadReader(target) {
        events.push(`detach:${target.projectId}:${target.threadId}`);
      },
    },
    directory: {
      list:
        options.directory ??
        (async () => ({
          threads: [],
        })),
    },
    operations: {
      create: async (...args) => {
        events.push("create");
        return options.create?.(...args) ?? thread;
      },
      delete: async (...args) => {
        events.push(`delete:${args[1]}:${args[2]}`);
        await options.delete?.(...args);
      },
      rename: async (...args) => {
        events.push(`rename:${args[1]}`);
        return options.rename?.(...args) ?? { ...thread, title: args[2] };
      },
    },
    ownerships,
    queryClient,
    readNavigationIntent: () => ({
      apiUrl,
      generation: 7,
      projectId: options.projectId ?? projectA,
      threadId: null,
    }),
    scope: { apiUrl, projectId: options.projectId ?? projectA },
  });
  return { adapter, claims, events, ownerships, queryClient };
}

function seedThreadCaches(
  queryClient: QueryClient,
  targetThread: ChatThread,
): void {
  queryClient.setQueryData(
    queryKeys.projectThreads(apiUrl, targetThread.project_id),
    [threadSummaryFixture(targetThread)],
  );
  queryClient.setQueryData(
    queryKeys.chatThread(apiUrl, targetThread.id),
    targetThread,
  );
}

test("list projects pagination and claims each returned thread in its backend scope", async () => {
  const calls: Array<string | undefined> = [];
  const projectAThread = threadFixture(threadA, projectA);
  const projectBThread = threadFixture(threadB, projectB);
  const { adapter, claims } = fixture({
    directory: async (after) => {
      calls.push(after);
      return {
        nextCursor: "next-page",
        threads: [
          threadSummaryFixture(projectAThread),
          threadSummaryFixture(projectBThread),
        ],
      };
    },
  });

  const page = await adapter.list({ after: "current-page" });

  assert.deepEqual(calls, ["current-page"]);
  assert.equal(page.nextCursor, "next-page");
  assert.deepEqual(
    page.threads.map(({ remoteId, title, custom }) => ({
      custom,
      remoteId,
      title,
    })),
    [
      {
        custom: { projectId: projectA },
        remoteId: threadA,
        title: threadA,
      },
      {
        custom: { projectId: projectB },
        remoteId: threadB,
        title: threadB,
      },
    ],
  );
  assert.deepEqual(claims, [
    { canonicalId: threadA, localThreadId: threadA, projectId: projectA },
    { canonicalId: threadB, localThreadId: threadB, projectId: projectB },
  ]);
});

test("list without a project is empty without consulting the directory", async () => {
  let directoryCalls = 0;
  const { adapter } = fixture({
    directory: async () => {
      directoryCalls += 1;
      return { threads: [threadSummaryFixture(thread)] };
    },
    projectId: "",
  });

  assert.deepEqual(await adapter.list(), { threads: [] });
  assert.equal(directoryCalls, 0);
});

test("initialization promotes one immutable owner and publishes exact caches", async () => {
  const { adapter, ownerships, queryClient } = fixture();
  queryClient.setQueryData(queryKeys.projectThreads(apiUrl, projectA), []);

  const initialized = await adapter.initialize("local-draft");

  assert.equal(initialized.remoteId, threadA);
  assert.equal(ownerships.get("local-draft")?.lifecycle.state, "ready");
  assert.equal(
    queryClient.getQueryData<ChatThread>(queryKeys.chatThread(apiUrl, threadA))
      ?.id,
    threadA,
  );
  assert.deepEqual(
    queryClient
      .getQueryData<ChatThreadSummary[]>(
        queryKeys.projectThreads(apiUrl, projectA),
      )
      ?.map(({ id }) => id),
    [threadA],
  );
});

test("initialization still rejects a raced missing workspace capture", async () => {
  const { adapter, events } = fixture({ captureWorkspace: () => null });

  await assert.rejects(
    () => adapter.initialize("local-draft"),
    /The reader workspace is not ready for chat\./,
  );
  assert.deepEqual(events, []);
});

test("initialization rejects a capture from a different visible scope", async () => {
  const { adapter, events } = fixture({
    captureScope: { apiUrl, projectId: projectB, threadId: null },
  });

  await assert.rejects(
    () => adapter.initialize("local-draft"),
    /The reader workspace is not ready for chat\./,
  );
  assert.deepEqual(events, []);
});

test("initialization promotes identity before cancelling stale list reads", async (t) => {
  const events: string[] = [];
  const { adapter, ownerships, queryClient } = fixture({ events });
  t.mock.method(queryClient, "cancelQueries", async (filters: unknown) => {
    events.push("cancel-lists");
    const ownership = ownerships.get("local-draft");
    assert.equal(ownership?.lifecycle.state, "ready");
    assert.deepEqual(filters, {
      queryKey: queryKeys.projectThreadsRoot(apiUrl, projectA),
    });
  });

  const initialized = await adapter.initialize("local-draft");

  assert.equal(initialized.remoteId, threadA);
  assert.deepEqual(events, ["create", "cancel-lists"]);
});

test("list does not register a second runtime for a promoted local draft", async () => {
  const { adapter, claims, ownerships } = fixture({
    directory: async () => ({
      threads: [threadSummaryFixture(thread)],
    }),
  });
  await adapter.initialize("local-draft");

  const page = await adapter.list();

  assert.deepEqual(page, { nextCursor: undefined, threads: [] });
  assert.equal(ownerships.size, 1);
  assert.equal(
    ownerships.getCanonical({ apiUrl, projectId: projectA }, threadA)
      ?.localThreadId,
    "local-draft",
  );
  assert.deepEqual(claims, [
    {
      canonicalId: null,
      localThreadId: "local-draft",
      projectId: projectA,
    },
  ]);
});

test("list waits only through promotion before claiming a committed thread", async (t) => {
  let releaseDirectory!: () => void;
  const directoryGate = new Promise<void>((resolve) => {
    releaseDirectory = resolve;
  });
  let markDirectoryStarted!: () => void;
  const directoryStarted = new Promise<void>((resolve) => {
    markDirectoryStarted = resolve;
  });
  let markDirectoryReturned!: () => void;
  const directoryReturned = new Promise<void>((resolve) => {
    markDirectoryReturned = resolve;
  });
  let resolveCreate!: (created: ChatThread) => void;
  const createResponse = new Promise<ChatThread>((resolve) => {
    resolveCreate = resolve;
  });
  let markCreateStarted!: () => void;
  const createStarted = new Promise<void>((resolve) => {
    markCreateStarted = resolve;
  });
  const cancellationStarted = Promise.withResolvers<void>();
  const releaseCancellation = Promise.withResolvers<void>();
  const { adapter, claims, ownerships, queryClient } = fixture({
    create: async () => {
      markCreateStarted();
      return createResponse;
    },
    directory: async () => {
      markDirectoryStarted();
      await directoryGate;
      markDirectoryReturned();
      return { threads: [threadSummaryFixture(thread)] };
    },
  });
  t.mock.method(queryClient, "cancelQueries", async () => {
    cancellationStarted.resolve();
    await releaseCancellation.promise;
  });

  const listPromise = adapter.list();
  await directoryStarted;
  const initializationPromise = adapter.initialize("local-draft");
  await createStarted;

  let listSettled = false;
  void listPromise.then(() => {
    listSettled = true;
  });
  releaseDirectory();
  await directoryReturned;
  await Promise.resolve();

  assert.equal(listSettled, false);
  assert.equal(ownerships.size, 1);
  assert.equal(ownerships.get("local-draft")?.lifecycle.state, "initializing");
  assert.deepEqual(claims, [
    {
      canonicalId: null,
      localThreadId: "local-draft",
      projectId: projectA,
    },
  ]);

  resolveCreate(thread);
  await cancellationStarted.promise;
  const page = await listPromise;

  assert.equal(listSettled, true);
  assert.deepEqual(page, { nextCursor: undefined, threads: [] });
  assert.equal(ownerships.size, 1);
  assert.equal(
    ownerships.getCanonical({ apiUrl, projectId: projectA }, threadA)
      ?.localThreadId,
    "local-draft",
  );
  assert.deepEqual(claims, [
    {
      canonicalId: null,
      localThreadId: "local-draft",
      projectId: projectA,
    },
  ]);

  releaseCancellation.resolve();
  assert.equal((await initializationPromise).remoteId, threadA);
});

test("failed initialization releases an overlapping list", async () => {
  const directoryStarted = Promise.withResolvers<void>();
  const releaseDirectory = Promise.withResolvers<void>();
  const directoryReturned = Promise.withResolvers<void>();
  const createStarted = Promise.withResolvers<void>();
  const createResponse = Promise.withResolvers<ChatThread>();
  const { adapter, ownerships } = fixture({
    create: async () => {
      createStarted.resolve();
      return createResponse.promise;
    },
    directory: async () => {
      directoryStarted.resolve();
      await releaseDirectory.promise;
      directoryReturned.resolve();
      return { threads: [] };
    },
  });

  const listPromise = adapter.list();
  await directoryStarted.promise;
  const initializationPromise = adapter.initialize("local-draft");
  await createStarted.promise;
  let listSettled = false;
  void listPromise.then(() => {
    listSettled = true;
  });

  releaseDirectory.resolve();
  await directoryReturned.promise;
  await Promise.resolve();
  assert.equal(listSettled, false);

  createResponse.reject(new Error("create failed"));
  await assert.rejects(initializationPromise, /create failed/);
  assert.deepEqual(await listPromise, {
    nextCursor: undefined,
    threads: [],
  });
  assert.equal(ownerships.size, 1);
  assert.equal(ownerships.get("local-draft")?.lifecycle.state, "initializing");
});

test("failed initialization keeps one token, intent, and workspace for retry", async () => {
  let attempts = 0;
  let captures = 0;
  const payloads: unknown[] = [];
  const tokens: string[] = [];
  const { adapter, ownerships } = fixture({
    captureWorkspace: () => ({
      activeDocumentId: `document-${++captures}`,
      openDocumentIds: [`document-${captures}`],
      pageByDocumentId: { [`document-${captures}`]: captures },
    }),
    create: async (_apiUrl, _projectId, creationToken, payload) => {
      tokens.push(creationToken);
      payloads.push(payload);
      attempts += 1;
      if (attempts === 1) throw new Error("temporary failure");
      return thread;
    },
  });

  await assert.rejects(adapter.initialize("local-draft"), /temporary failure/);
  const pending = ownerships.get("local-draft")?.lifecycle;
  assert.equal(pending?.state, "initializing");
  if (pending?.state !== "initializing") {
    throw new Error("Expected retry state");
  }
  assert.equal(pending.navigationIntent.generation, 7);
  assert.deepEqual(pending.workspaceState, {
    activeDocumentId: "document-1",
    openDocumentIds: ["document-1"],
    pageByDocumentId: { "document-1": 1 },
  });

  assert.equal((await adapter.initialize("local-draft")).remoteId, threadA);
  assert.equal(attempts, 2);
  assert.equal(captures, 1);
  assert.deepEqual(tokens, [
    "stable-creation-token-1",
    "stable-creation-token-1",
  ]);
  assert.deepEqual(payloads[1], payloads[0]);
});

test("fetch hydrates detail and registers the backend project owner", async (t) => {
  const fetched = threadFixture(threadB, projectB);
  const requests: string[] = [];
  const originalFetch = globalThis.fetch;
  globalThis.fetch = async (input) => {
    const request = input instanceof Request ? input : new Request(input);
    requests.push(request.url);
    return Response.json(fetched);
  };
  t.after(() => {
    globalThis.fetch = originalFetch;
  });
  const { adapter, claims, ownerships, queryClient } = fixture();

  const projected = await adapter.fetch(threadB);

  assert.deepEqual(requests, [`${apiUrl}/api/v1/chat/threads/${threadB}`]);
  assert.deepEqual(projected.custom, { projectId: projectB });
  assert.equal(ownerships.findCanonical(threadB)?.projectId, projectB);
  assert.deepEqual(claims, [
    { canonicalId: threadB, localThreadId: threadB, projectId: projectB },
  ]);
  assert.equal(
    queryClient.getQueryData<ChatThread>(queryKeys.chatThread(apiUrl, threadB))
      ?.id,
    threadB,
  );
});

test("transient fetch and unknown mutations fail before backend access", async (t) => {
  let fetchCalls = 0;
  const originalFetch = globalThis.fetch;
  globalThis.fetch = async () => {
    fetchCalls += 1;
    throw new Error("Unexpected backend access");
  };
  t.after(() => {
    globalThis.fetch = originalFetch;
  });
  let operationCalls = 0;
  const { adapter } = fixture({
    delete: async () => {
      operationCalls += 1;
    },
    rename: async () => {
      operationCalls += 1;
      return thread;
    },
  });

  await assert.rejects(
    adapter.fetch("__LOCALID_local-draft"),
    /initialization did not settle/,
  );
  await assert.rejects(
    adapter.rename(threadA, "Missing"),
    /canonical owner is registered/,
  );
  await assert.rejects(
    adapter.delete(threadA),
    /canonical owner is registered/,
  );
  assert.equal(fetchCalls, 0);
  assert.equal(operationCalls, 0);
});

test("rename uses the registered stale-scope owner and publishes only that scope", async () => {
  const renamed = { ...threadFixture(threadB, projectB), title: "Renamed B" };
  const { adapter, events, ownerships, queryClient } = fixture({
    rename: async (targetApiUrl, targetThreadId, title) => {
      assert.equal(targetApiUrl, apiUrl);
      assert.equal(targetThreadId, threadB);
      assert.equal(title, "Renamed B");
      return renamed;
    },
  });
  ownerships.claim(threadB, { apiUrl, projectId: projectB }, threadB);
  seedThreadCaches(queryClient, threadFixture(threadB, projectB));
  queryClient.setQueryData(queryKeys.projectThreads(apiUrl, projectA), []);

  await adapter.rename(threadB, "Renamed B");

  assert.deepEqual(events, [`rename:${threadB}`]);
  assert.equal(
    queryClient.getQueryData<ChatThread>(queryKeys.chatThread(apiUrl, threadB))
      ?.title,
    "Renamed B",
  );
  assert.deepEqual(
    queryClient.getQueryData(queryKeys.projectThreads(apiUrl, projectA)),
    [],
  );
  assert.deepEqual(
    queryClient
      .getQueryData<ChatThreadSummary[]>(
        queryKeys.projectThreads(apiUrl, projectB),
      )
      ?.map(({ id, title }) => ({ id, title })),
    [{ id: threadB, title: "Renamed B" }],
  );
});

test("confirmed deletion performs exact cleanup after backend success", async () => {
  const events: string[] = [];
  const deleted = threadFixture(threadB, projectB);
  const survivor = threadFixture(threadA, projectA);
  const { adapter, ownerships, queryClient } = fixture({ events });
  ownerships.claim(threadB, { apiUrl, projectId: projectB }, threadB);
  seedThreadCaches(queryClient, deleted);
  seedThreadCaches(queryClient, survivor);
  queryClient.setQueryData(queryKeys.threadMessages(apiUrl, threadB), [
    { id: "message-b" },
  ]);
  queryClient.setQueryData(
    queryKeys.documentChatAnchors(apiUrl, "document-b", 0, 0),
    {
      items: [
        { id: "anchor-b", thread_id: threadB },
        { id: "anchor-a", thread_id: threadA },
      ],
      next_cursor: null,
    },
  );

  await adapter.delete(threadB);

  assert.deepEqual(events, [
    `delete:${projectB}:${threadB}`,
    `detach:${projectB}:${threadB}`,
  ]);
  assert.equal(ownerships.get(threadB), undefined);
  assert.equal(
    queryClient.getQueryData(queryKeys.chatThread(apiUrl, threadB)),
    undefined,
  );
  assert.equal(
    queryClient.getQueryData(queryKeys.threadMessages(apiUrl, threadB)),
    undefined,
  );
  assert.deepEqual(
    queryClient.getQueryData(queryKeys.projectThreads(apiUrl, projectB)),
    [],
  );
  assert.deepEqual(
    queryClient.getQueryData<{ items: Array<{ id: string }> }>(
      queryKeys.documentChatAnchors(apiUrl, "document-b", 0, 0),
    ),
    { items: [{ id: "anchor-a", thread_id: threadA }], next_cursor: null },
  );
  assert.equal(
    queryClient.getQueryData<ChatThread>(queryKeys.chatThread(apiUrl, threadA))
      ?.id,
    threadA,
  );
});

test("failed deletion retains ownership and cache for an exact retry", async () => {
  let attempts = 0;
  const { adapter, events, ownerships, queryClient } = fixture({
    delete: async () => {
      attempts += 1;
      if (attempts === 1) throw new Error("temporary delete failure");
    },
  });
  ownerships.claim(threadA, { apiUrl, projectId: projectA }, threadA);
  seedThreadCaches(queryClient, thread);

  await assert.rejects(adapter.delete(threadA), /temporary delete failure/);
  assert.equal(ownerships.findCanonical(threadA)?.projectId, projectA);
  assert.equal(
    queryClient.getQueryData<ChatThread>(queryKeys.chatThread(apiUrl, threadA))
      ?.id,
    threadA,
  );

  await adapter.delete(threadA);
  assert.equal(attempts, 2);
  assert.deepEqual(events, [
    `delete:${projectA}:${threadA}`,
    `delete:${projectA}:${threadA}`,
    `detach:${projectA}:${threadA}`,
  ]);
});

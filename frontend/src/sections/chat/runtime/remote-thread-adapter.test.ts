import assert from "node:assert/strict";
import test from "node:test";
import { QueryClient } from "@tanstack/react-query";

import type { ChatThread, ChatThreadSummary } from "@/lib/chat/types";
import { queryKeys } from "@/lib/query-keys";
import type { ThreadWorkspacePayload } from "@/lib/workspace/thread-state";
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
  preview: "",
  title: "New chat",
  workspaceState: { ...workspacePayload, schemaVersion: 1 },
};

function fixture(
  options: Readonly<{
    captureWorkspace?: () => ThreadWorkspacePayload;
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
    captureWorkspace: () => ({
      payload: options.captureWorkspace?.() ?? workspacePayload,
      scope: {
        apiUrl,
        projectId: options.projectId ?? projectA,
        threadId: null,
      },
    }),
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
    destructiveActions: {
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
    queryKeys.documentChatAnchors(apiUrl, "document-b"),
    [
      { id: "anchor-b", thread_id: threadB },
      { id: "anchor-a", thread_id: threadA },
    ],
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
    queryClient.getQueryData<Array<{ id: string }>>(
      queryKeys.documentChatAnchors(apiUrl, "document-b"),
    ),
    [{ id: "anchor-a", thread_id: threadA }],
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

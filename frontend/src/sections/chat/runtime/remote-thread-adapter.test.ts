import assert from "node:assert/strict";
import test from "node:test";
import { QueryClient } from "@tanstack/react-query";

import { canonicalThreadId } from "@/lib/chat/canonical-thread-id";
import type { ChatThread } from "@/lib/chat/types";
import { queryKeys } from "@/lib/query-keys";
import type { ThreadWorkspacePayload } from "@/lib/workspace/thread-state";
import {
  createRemoteThreadAdapter,
  type RemoteThreadOperations,
} from "./remote-thread-adapter";
import { ThreadOwnershipDirectory } from "./thread-ownership";

const threadId = canonicalThreadId("11111111-1111-4111-8111-111111111111");
const apiUrl = "http://api.test";
const projectId = "project-a";
const workspacePayload = {
  activeDocumentId: "document-a",
  openDocumentIds: ["document-a"],
  pageByDocumentId: { "document-a": 3 },
};
const workspaceState = {
  ...workspacePayload,
  schemaVersion: 1 as const,
};
const thread: ChatThread = {
  created_at: "2026-07-26T12:00:00.000Z",
  id: threadId,
  preview: "",
  project_id: projectId,
  title: "New chat",
  updated_at: "2026-07-26T12:00:00.000Z",
  workspaceState,
};

function fixture(options: {
  captureWorkspace?: () => ThreadWorkspacePayload;
  create?: RemoteThreadOperations["create"];
  events?: string[];
}) {
  const events = options.events ?? [];
  const ownerships = new ThreadOwnershipDirectory();
  const queryClient = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  });
  const adapter = createRemoteThreadAdapter({
    captureWorkspace: () => ({
      payload: options.captureWorkspace?.() ?? workspacePayload,
      scope: { apiUrl, projectId, threadId: null },
    }),
    claimOwnership: (localThreadId, owner, canonicalId) =>
      ownerships.claim(localThreadId, owner, canonicalId),
    createCreationToken: () => "stable-creation-token",
    destructiveActions: {
      detachProjectReaders() {},
      detachThreadReader() {
        events.push("detach");
      },
    },
    directory: { list: async () => ({ threads: [] }) },
    operations: {
      create: async (...args) => {
        events.push("create");
        return options.create?.(...args) ?? thread;
      },
      delete: async () => {
        events.push("delete");
      },
      rename: async (_apiUrl, _threadId, title) => ({ ...thread, title }),
    },
    ownerships,
    queryClient,
    readNavigationIntent: () => ({
      apiUrl,
      generation: 7,
      projectId,
      threadId: null,
    }),
    scope: { apiUrl, projectId },
  });
  return { adapter, events, ownerships, queryClient };
}

test("initialization promotes one immutable owner and publishes exact detail", async () => {
  const { adapter, ownerships, queryClient } = fixture({});

  const initialized = await adapter.initialize("local-draft");

  assert.equal(initialized.remoteId, threadId);
  assert.equal(ownerships.get("local-draft")?.lifecycle.state, "ready");
  assert.equal(
    queryClient.getQueryData<ChatThread>(queryKeys.chatThread(apiUrl, threadId))
      ?.id,
    threadId,
  );
});

test("failed initialization keeps its token and navigation intent for retry", async () => {
  let attempts = 0;
  let captures = 0;
  const payloads: unknown[] = [];
  const { adapter, ownerships } = fixture({
    captureWorkspace: () => ({
      activeDocumentId: `document-${++captures}`,
      openDocumentIds: [`document-${captures}`],
      pageByDocumentId: { [`document-${captures}`]: captures },
    }),
    create: async (_apiUrl, _projectId, _creationToken, payload) => {
      assert.notEqual(typeof payload, "string");
      if (typeof payload === "string") throw new Error("Expected payload");
      payloads.push(payload);
      attempts += 1;
      if (attempts === 1) throw new Error("temporary failure");
      return thread;
    },
  });

  await assert.rejects(adapter.initialize("local-draft"), /temporary failure/);
  const pending = ownerships.get("local-draft")?.lifecycle;
  assert.equal(pending?.state, "initializing");
  if (pending?.state !== "initializing")
    throw new Error("Expected retry state");
  assert.equal(pending.creationToken, "stable-creation-token");
  assert.equal(pending.navigationIntent.generation, 7);
  assert.deepEqual(pending.workspaceState, {
    activeDocumentId: "document-1",
    openDocumentIds: ["document-1"],
    pageByDocumentId: { "document-1": 1 },
  });

  assert.equal((await adapter.initialize("local-draft")).remoteId, threadId);
  assert.equal(attempts, 2);
  assert.equal(captures, 1);
  assert.deepEqual(payloads[1], payloads[0]);
});

test("confirmed deletion detaches before dropping ownership and cache", async () => {
  const events: string[] = [];
  const { adapter, ownerships, queryClient } = fixture({ events });
  ownerships.claim(threadId, { apiUrl, projectId }, threadId);
  queryClient.setQueryData(queryKeys.chatThread(apiUrl, threadId), thread);

  await adapter.delete(threadId);

  assert.deepEqual(events, ["delete", "detach"]);
  assert.equal(ownerships.get(threadId), undefined);
  assert.equal(
    queryClient.getQueryData(queryKeys.chatThread(apiUrl, threadId)),
    undefined,
  );
});

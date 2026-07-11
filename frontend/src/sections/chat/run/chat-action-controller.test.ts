import assert from "node:assert/strict";
import test from "node:test";
import { QueryClient } from "@tanstack/react-query";

import type { ChatUiMessageStream } from "@/lib/chat-api";
import type { ChatRunContext } from "@/lib/chat-scope";
import type { ChatThread, Message } from "@/lib/chat-types";
import { queryKeys } from "@/lib/query-keys";
import {
  createChatActionController,
  type ChatActionApiPort,
  type ChatActionController,
  type ChatActionControllerPorts,
} from "@/sections/chat/run/chat-action-controller";
import { createChatRunRegistryStore } from "@/sections/chat/run/chat-run-registry-store";
import type { ChatRunScope } from "@/sections/chat/run/chat-run-transport";

type Deferred<T> = Readonly<{
  promise: Promise<T>;
  reject: (error: unknown) => void;
  resolve: (value: T) => void;
}>;

function deferred<T>(): Deferred<T> {
  let resolve!: (value: T) => void;
  let reject!: (error: unknown) => void;
  const promise = new Promise<T>((resolvePromise, rejectPromise) => {
    resolve = resolvePromise;
    reject = rejectPromise;
  });
  return { promise, reject, resolve };
}

function context(projectId = "project-1"): ChatRunContext {
  return {
    agentApiKey: null,
    agentBaseUrl: null,
    agentModel: null,
    agentProvider: null,
    agentReasoningEffort: null,
    currentPdfDocumentId: null,
    currentPdfName: null,
    currentPdfPage: null,
    project_id: projectId,
    selection: null,
  };
}

function humanMessage(id: string, text: string): Message {
  return { id, parts: [{ type: "text", text }], role: "user" };
}

function thread(id: string, projectId = "project-1"): ChatThread {
  return {
    created_at: "2026-07-11T00:00:00.000Z",
    id,
    preview: id,
    project_id: projectId,
    title: id,
    updated_at: "2026-07-11T00:00:00.000Z",
    workspaceState: {
      activeDocumentId: null,
      openDocumentIds: [],
      pageByDocumentId: {},
      schemaVersion: 1,
    },
  };
}

function emptyStream(): ChatUiMessageStream {
  return {
    messages: (async function* () {
      return;
    })(),
  };
}

async function flush(): Promise<void> {
  await new Promise<void>((resolve) => setImmediate(resolve));
}

function createHarness({
  api = {},
  initialScope = {
    apiUrl: "http://api.test",
    projectId: "project-1",
    threadId: null,
  },
}: {
  api?: Partial<ChatActionApiPort>;
  initialScope?: ChatRunScope;
} = {}) {
  const events: string[] = [];
  const registry = createChatRunRegistryStore();
  const queryClient = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  });
  const defaultApi: ChatActionApiPort = {
    createThread: async () => thread("created-thread"),
    editMessage: async () => emptyStream(),
    forkThread: async () => thread("forked-thread"),
    rerunMessage: async () => emptyStream(),
    submitMessage: async () => emptyStream(),
  };
  const controllerRef: { current: ChatActionController | null } = {
    current: null,
  };
  const ports: ChatActionControllerPorts = {
    api: { ...defaultApi, ...api },
    cache: {
      cacheThread: (_scope, value) => events.push(`cache:${value.id}`),
      getThreadMessages: (scope) =>
        queryClient.getQueryData<Message[]>(
          queryKeys.threadMessages(scope.apiUrl, scope.threadId),
        ) ?? [],
      invalidateAnchors: (_apiUrl, documentId) =>
        events.push(`anchors:${documentId}`),
      invalidateThreadMessages: (scope) =>
        events.push(`stale:${scope.threadId}`),
      patchThreadMessages: (scope, update) => {
        queryClient.setQueryData<Message[]>(
          queryKeys.threadMessages(scope.apiUrl, scope.threadId),
          (messages = []) => update(messages),
        );
      },
      refreshProjectThreads: (scope) =>
        events.push(`refresh:${scope.projectId}`),
      seedCreatedThread: (_scope, value) => events.push(`seed:${value.id}`),
    },
    captureWorkspaceHandoff: () => null,
    logError: (message) => events.push(`log:${message}`),
    queryClient,
    registry,
    requestThreadNavigation: (scope, threadId) => {
      events.push(`navigate:${threadId}`);
      controllerRef.current?.updateRouteScope({ ...scope, threadId });
    },
  };
  const controller = createChatActionController({ initialScope, ports });
  controllerRef.current = controller;
  return { controller, events, queryClient, registry };
}

test("no-thread admission is synchronous and same-scope reset makes late success stale", async () => {
  const create = deferred<ChatThread>();
  const { controller, events } = createHarness({
    api: { createThread: () => create.promise },
  });
  controller.updateDraft("first prompt");

  assert.equal(
    controller.trySubmit(humanMessage("human-1", "first prompt"), context())
      .accepted,
    true,
  );
  assert.equal(
    controller.trySubmit(humanMessage("human-2", "second prompt"), context())
      .accepted,
    false,
  );
  controller.resetForNewChat();
  assert.equal(controller.getSnapshot().pendingNewThreadScope, null);
  assert.equal(controller.getSnapshot().draft, "");
  assert.notEqual(controller.getSnapshot().focusRequest, null);

  create.resolve(thread("late-thread"));
  await flush();
  assert.deepEqual(events, ["refresh:project-1"]);
});

test("current create seeds, navigates, and enters the ordinary concrete-thread run", async () => {
  const create = deferred<ChatThread>();
  const { controller, events, queryClient } = createHarness({
    api: { createThread: () => create.promise },
  });
  controller.updateDraft("first prompt");
  controller.trySubmit(humanMessage("human-1", "first prompt"), context());

  create.resolve(thread("thread-1"));
  await flush();
  assert.deepEqual(events.slice(0, 3), [
    "seed:thread-1",
    "refresh:project-1",
    "navigate:thread-1",
  ]);
  assert.deepEqual(
    queryClient
      .getQueryData<
        Message[]
      >(queryKeys.threadMessages("http://api.test", "thread-1"))
      ?.map((message) => message.id),
    ["human-1"],
  );
  assert.equal(controller.getSnapshot().pendingNewThreadScope, null);
});

test("a current create failure restores only an unchanged draft revision", async () => {
  const firstCreate = deferred<ChatThread>();
  const { controller } = createHarness({
    api: { createThread: () => firstCreate.promise },
  });
  controller.updateDraft("submitted");
  controller.trySubmit(humanMessage("human-1", "submitted"), context());
  firstCreate.reject(new Error("create failed"));
  await flush();
  assert.equal(controller.getSnapshot().draft, "submitted");
  assert.equal(
    controller.getSnapshot().scopedError?.error.message,
    "create failed",
  );

  const secondCreate = deferred<ChatThread>();
  const second = createHarness({
    api: { createThread: () => secondCreate.promise },
  });
  second.controller.updateDraft("submitted");
  second.controller.trySubmit(humanMessage("human-2", "submitted"), context());
  second.controller.updateDraft("newer text");
  secondCreate.reject(new Error("create failed"));
  await flush();
  assert.equal(second.controller.getSnapshot().draft, "newer text");

  const staleCreate = deferred<ChatThread>();
  const stale = createHarness({
    api: { createThread: () => staleCreate.promise },
  });
  stale.controller.updateDraft("retired text");
  stale.controller.trySubmit(
    humanMessage("human-3", "retired text"),
    context(),
  );
  stale.controller.resetForNewChat();
  staleCreate.reject(new Error("stale create failed"));
  await flush();
  assert.equal(stale.controller.getSnapshot().draft, "");
  assert.equal(stale.controller.getSnapshot().scopedError, null);
});

test("Stop restores an unchanged submitted draft but never overwrites a newer edit", () => {
  const stream = deferred<ChatUiMessageStream>();
  const first = createHarness({
    api: { submitMessage: () => stream.promise },
    initialScope: {
      apiUrl: "http://api.test",
      projectId: "project-1",
      threadId: "thread-1",
    },
  });
  first.controller.updateDraft("submitted");
  first.controller.trySubmit(humanMessage("human-1", "submitted"), context());
  assert.equal(first.controller.stopVisibleThread(), true);
  assert.equal(first.controller.getSnapshot().draft, "submitted");

  const secondStream = deferred<ChatUiMessageStream>();
  const second = createHarness({
    api: { submitMessage: () => secondStream.promise },
    initialScope: {
      apiUrl: "http://api.test",
      projectId: "project-1",
      threadId: "thread-2",
    },
  });
  second.controller.updateDraft("submitted");
  second.controller.trySubmit(humanMessage("human-2", "submitted"), context());
  second.controller.updateDraft("newer text");
  assert.equal(second.controller.stopVisibleThread(), true);
  assert.equal(second.controller.getSnapshot().draft, "newer text");
});

test("route-stale fork success seeds cache and list without navigating", async () => {
  const fork = deferred<ChatThread>();
  const { controller, events } = createHarness({
    api: { forkThread: () => fork.promise },
    initialScope: {
      apiUrl: "http://api.test",
      projectId: "project-1",
      threadId: "source-thread",
    },
  });
  assert.equal(controller.tryFork("assistant-1").accepted, true);
  controller.updateRouteScope({
    apiUrl: "http://api.test",
    projectId: "project-1",
    threadId: "other-thread",
  });
  fork.resolve(thread("forked-thread"));
  await flush();
  assert.deepEqual(events, ["cache:forked-thread", "refresh:project-1"]);
});

test("fork failure is visible only while its source route remains current", async () => {
  const currentFork = deferred<ChatThread>();
  const first = createHarness({
    api: { forkThread: () => currentFork.promise },
    initialScope: {
      apiUrl: "http://api.test",
      projectId: "project-1",
      threadId: "source-thread",
    },
  });
  first.controller.tryFork("assistant-1");
  currentFork.reject(new Error("fork failed"));
  await flush();
  assert.equal(
    first.controller.getSnapshot().scopedError?.error.message,
    "fork failed",
  );

  const staleFork = deferred<ChatThread>();
  const second = createHarness({
    api: { forkThread: () => staleFork.promise },
    initialScope: {
      apiUrl: "http://api.test",
      projectId: "project-1",
      threadId: "source-thread",
    },
  });
  second.controller.tryFork("assistant-1");
  second.controller.updateRouteScope({
    apiUrl: "http://api.test",
    projectId: "project-1",
    threadId: "other-thread",
  });
  staleFork.reject(new Error("stale fork failed"));
  await flush();
  assert.equal(second.controller.getSnapshot().scopedError, null);
});

test("edit and rerun retain old history until canonical settlement", async (t) => {
  const originalFetch = globalThis.fetch;
  t.after(() => {
    globalThis.fetch = originalFetch;
  });
  let canonical = [
    {
      content: "edited question",
      created_at: "2026-07-11T00:00:00.000Z",
      id: "human-1",
      metadata_json: null,
      role: "user",
      thread_id: "thread-1",
      updated_at: "2026-07-11T00:00:00.000Z",
    },
    {
      content: "edited answer",
      created_at: "2026-07-11T00:00:00.000Z",
      id: "assistant-2",
      metadata_json: null,
      role: "assistant",
      thread_id: "thread-1",
      updated_at: "2026-07-11T00:00:00.000Z",
    },
  ];
  globalThis.fetch = async () => Response.json(canonical);
  const { controller, queryClient } = createHarness({
    initialScope: {
      apiUrl: "http://api.test",
      projectId: "project-1",
      threadId: "thread-1",
    },
  });
  const messageKey = queryKeys.threadMessages("http://api.test", "thread-1");
  queryClient.setQueryData<Message[]>(messageKey, [
    humanMessage("human-1", "old question"),
    {
      id: "assistant-1",
      parts: [{ type: "text", text: "old answer", state: "done" }],
      role: "assistant",
    },
  ]);

  assert.equal(
    controller.tryEdit("human-1", "edited question", context()).accepted,
    true,
  );
  assert.equal(
    queryClient.getQueryData<Message[]>(messageKey)?.[1]?.id,
    "assistant-1",
  );
  await flush();
  assert.deepEqual(
    queryClient
      .getQueryData<Message[]>(messageKey)
      ?.map((message) => message.id),
    ["human-1", "assistant-2"],
  );

  canonical = [
    canonical[0],
    { ...canonical[1], content: "rerun answer", id: "assistant-3" },
  ];
  assert.equal(controller.tryRerun("assistant-2", context()).accepted, true);
  assert.equal(
    queryClient.getQueryData<Message[]>(messageKey)?.[1]?.id,
    "assistant-2",
  );
  await flush();
  assert.equal(
    queryClient.getQueryData<Message[]>(messageKey)?.[1]?.id,
    "assistant-3",
  );
});

test("current stream failure stales canonical messages and exposes one scoped error", async () => {
  const { controller, events } = createHarness({
    api: {
      submitMessage: async () => Promise.reject(new Error("stream failed")),
    },
    initialScope: {
      apiUrl: "http://api.test",
      projectId: "project-1",
      threadId: "thread-1",
    },
  });
  controller.trySubmit(humanMessage("human-1", "submitted"), context());
  await flush();
  assert.equal(
    controller.getSnapshot().scopedError?.error.message,
    "stream failed",
  );
  assert.deepEqual(events, ["log:Chat request failed", "stale:thread-1"]);
});

test("dispose retires controller-started transport and suppresses its late effects", async () => {
  const stream = deferred<ChatUiMessageStream>();
  const { controller, events, registry } = createHarness({
    api: { submitMessage: () => stream.promise },
    initialScope: {
      apiUrl: "http://api.test",
      projectId: "project-1",
      threadId: "thread-1",
    },
  });
  controller.trySubmit(humanMessage("human-1", "submitted"), context());
  assert.deepEqual(registry.getSnapshot().activeThreadIds, ["thread-1"]);
  controller.updateRouteScope({
    apiUrl: "http://api.test",
    projectId: "project-1",
    threadId: "thread-2",
  });
  assert.deepEqual(registry.getSnapshot().activeThreadIds, ["thread-1"]);
  controller.dispose();
  assert.deepEqual(registry.getSnapshot().activeThreadIds, []);
  stream.resolve(emptyStream());
  await flush();
  assert.deepEqual(events, []);
});

test("dispose suppresses late create and fork completion effects", async () => {
  const create = deferred<ChatThread>();
  const creating = createHarness({
    api: { createThread: () => create.promise },
  });
  creating.controller.trySubmit(
    humanMessage("human-1", "submitted"),
    context(),
  );
  creating.controller.dispose();
  create.resolve(thread("created-thread"));

  const fork = deferred<ChatThread>();
  const forking = createHarness({
    api: { forkThread: () => fork.promise },
    initialScope: {
      apiUrl: "http://api.test",
      projectId: "project-1",
      threadId: "source-thread",
    },
  });
  forking.controller.tryFork("assistant-1");
  forking.controller.dispose();
  fork.resolve(thread("forked-thread"));
  await flush();

  assert.deepEqual(creating.events, []);
  assert.deepEqual(forking.events, []);
});

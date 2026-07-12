import assert from "node:assert/strict";
import test from "node:test";
import { QueryClient } from "@tanstack/react-query";

import {
  listChatThreadMessagesForApi,
  type ChatUiMessageStream,
} from "@/lib/chat-api";
import type { ActiveSelectionRequest } from "@/lib/api-client/types.gen";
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

function assistantMessage(id: string, text: string): Message {
  return {
    id,
    parts: [{ state: "done", text, type: "text" }],
    role: "assistant",
  };
}

function selectionWithTransientFields(): ActiveSelectionRequest {
  return {
    debug_metrics: { raw_text_length: 13 },
    document_id: "document-1",
    document_title: null,
    pages: [
      {
        page_index: 0,
        rects: [{ x0: 1, x1: 3, y0: 2, y1: 4 }],
      },
    ],
    raw_pdf_text: null,
    selection_expansion: {
      expanded_offsets: { end: 12, start: 1 },
      expanded_statement_indices: [2],
      original_offsets: { end: 8, start: 1 },
      threshold: 0.5,
    },
    sentence_indices: null,
    source_offsets: null,
    statements: null,
    text: "selected text",
  };
}

function selectedHumanMessage(
  id: string,
  text: string,
  selection: ActiveSelectionRequest,
): Message {
  return {
    ...humanMessage(id, text),
    metadata: { selection },
  };
}

function persistedSelection(): ActiveSelectionRequest {
  return {
    document_id: "document-1",
    pages: [
      {
        page_index: 0,
        rects: [{ x0: 1, x1: 3, y0: 2, y1: 4 }],
      },
    ],
    selection_expansion: {
      expanded_offsets: { end: 12, start: 1 },
      expanded_statement_indices: [2],
      original_offsets: { end: 8, start: 1 },
      threshold: 0.5,
    },
    text: "selected text",
  };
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
  const cancelledScopes: string[] = [];
  const registry = createChatRunRegistryStore();
  const queryClient = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  });
  const defaultApi: ChatActionApiPort = {
    createThread: async () => thread("created-thread"),
    editMessage: async () => emptyStream(),
    forkThread: async () => thread("forked-thread"),
    listMessages: (scope, signal) =>
      listChatThreadMessagesForApi(scope.apiUrl, scope.threadId, {
        cache: "no-store",
        signal,
      }),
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
      cancelThreadMessages: (scope) => cancelledScopes.push(scope.threadId),
      getThreadMessages: (scope) =>
        queryClient.getQueryData<Message[]>(
          queryKeys.threadMessages(scope.apiUrl, scope.threadId),
        ),
      invalidateAnchors: (_apiUrl, documentId) =>
        events.push(`anchors:${documentId}`),
      invalidateThreadMessages: (scope) => {
        events.push(`stale:${scope.threadId}`);
        void queryClient.invalidateQueries({
          exact: true,
          queryKey: queryKeys.threadMessages(scope.apiUrl, scope.threadId),
          refetchType: "none",
        });
      },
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
    registry,
    requestThreadNavigation: (scope, threadId) => {
      events.push(`navigate:${threadId}`);
      controllerRef.current?.updateRouteScope({ ...scope, threadId });
    },
  };
  const controller = createChatActionController({ initialScope, ports });
  controllerRef.current = controller;
  return { cancelledScopes, controller, events, queryClient, registry };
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

test("Stop restores the draft and Retry requires the canonical human tail", async () => {
  const stream = deferred<ChatUiMessageStream>();
  let retryGenerations = 0;
  const first = createHarness({
    api: {
      editMessage: async () => {
        retryGenerations += 1;
        return emptyStream();
      },
      listMessages: async () => [],
      submitMessage: () => stream.promise,
    },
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
  assert.deepEqual(
    first.queryClient.getQueryData(
      queryKeys.threadMessages("http://api.test", "thread-1"),
    ),
    [],
  );
  assert.equal(
    first.controller.tryRetryResponse("human-1", context(), false).accepted,
    false,
  );
  await flush();
  assert.equal(retryGenerations, 0);

  first.queryClient.setQueryData<Message[]>(
    queryKeys.threadMessages("http://api.test", "thread-1"),
    [humanMessage("human-1", "submitted")],
  );
  assert.equal(
    first.controller.tryRetryResponse("human-1", context(), true).accepted,
    true,
  );
  await flush();
  assert.equal(retryGenerations, 1);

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

test("a late cache update cannot bypass UUID Retry validation or restore a draft", async () => {
  const stream = deferred<ChatUiMessageStream>();
  const { cancelledScopes, controller, queryClient } = createHarness({
    api: {
      listMessages: async () => [humanMessage("human-1", "submitted")],
      submitMessage: () => stream.promise,
    },
    initialScope: {
      apiUrl: "http://api.test",
      projectId: "project-1",
      threadId: "thread-1",
    },
  });
  controller.updateDraft("submitted");
  controller.trySubmit(humanMessage("human-1", "submitted"), context());
  assert.deepEqual(cancelledScopes, ["thread-1"]);

  queryClient.setQueryData<Message[]>(
    queryKeys.threadMessages("http://api.test", "thread-1"),
    [humanMessage("human-1", "stale content")],
  );
  stream.reject(new Error("stream failed"));
  await flush();

  assert.equal(controller.getSnapshot().draft, "");
  assert.equal(controller.getSnapshot().scopedError?.kind, "error");
  assert.deepEqual(
    queryClient.getQueryData<Message[]>(
      queryKeys.threadMessages("http://api.test", "thread-1"),
    ),
    [humanMessage("human-1", "submitted")],
  );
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

test("a plain route transition always publishes scope retirement", () => {
  const { controller } = createHarness({
    initialScope: {
      apiUrl: "http://api.test",
      projectId: "project-1",
      threadId: "thread-1",
    },
  });
  let publications = 0;
  controller.subscribe(() => {
    publications += 1;
  });
  controller.updateRouteScope({
    apiUrl: "http://api.test",
    projectId: "project-1",
    threadId: "thread-2",
  });
  assert.equal(publications, 1);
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

test("rerun failure is not completed by an unrelated trailing assistant", async () => {
  const originalError = new Error("rerun post failed");
  const { controller, queryClient } = createHarness({
    api: {
      listMessages: async () => [
        humanMessage("human-unrelated", "other question"),
        assistantMessage("assistant-unrelated", "other answer"),
      ],
      rerunMessage: async () => Promise.reject(originalError),
    },
    initialScope: {
      apiUrl: "http://api.test",
      projectId: "project-1",
      threadId: "thread-1",
    },
  });
  queryClient.setQueryData<Message[]>(
    queryKeys.threadMessages("http://api.test", "thread-1"),
    [assistantMessage("assistant-target", "target without adjacent human")],
  );

  assert.equal(
    controller.tryRerun("assistant-target", context()).accepted,
    true,
  );
  await flush();

  assert.equal(controller.getSnapshot().scopedError?.error, originalError);
  assert.deepEqual(
    queryClient
      .getQueryData<
        Message[]
      >(queryKeys.threadMessages("http://api.test", "thread-1"))
      ?.map((message) => message.id),
    ["human-unrelated", "assistant-unrelated"],
  );
});

for (const editCase of [
  { name: "unchanged-text", options: undefined },
  {
    name: "selection-only",
    options: { selectionMutation: { kind: "clear" as const } },
  },
]) {
  test(`${editCase.name} edit failure keeps the old transcript and original error`, async () => {
    const originalError = new Error("edit failed");
    const unchangedTranscript = [
      humanMessage("human-1", "same question"),
      assistantMessage("assistant-old", "old answer"),
    ];
    const { controller, queryClient } = createHarness({
      api: {
        editMessage: async () => Promise.reject(originalError),
        listMessages: async () => unchangedTranscript,
      },
      initialScope: {
        apiUrl: "http://api.test",
        projectId: "project-1",
        threadId: "thread-1",
      },
    });
    const messageKey = queryKeys.threadMessages("http://api.test", "thread-1");
    queryClient.setQueryData<Message[]>(messageKey, unchangedTranscript);

    assert.equal(
      controller.tryEdit(
        "human-1",
        "same question",
        context(),
        editCase.options,
      ).accepted,
      true,
    );
    await flush();

    assert.equal(controller.getSnapshot().scopedError?.error, originalError);
    assert.deepEqual(
      queryClient
        .getQueryData<Message[]>(messageKey)
        ?.map((message) => message.id),
      ["human-1", "assistant-old"],
    );
  });
}

test("current stream failure reconciles canonical messages and exposes one scoped error", async () => {
  const { controller, events } = createHarness({
    api: {
      listMessages: async () => [humanMessage("human-1", "submitted")],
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
  assert.deepEqual(events, ["log:Chat request failed", "refresh:project-1"]);
});

test("submit reconciliation uses the human UUID despite canonical payload normalization", async () => {
  const canonical = [
    selectedHumanMessage(
      "human-1",
      "server-normalized submitted text",
      persistedSelection(),
    ),
    assistantMessage("assistant-1", "answer"),
  ];
  const { controller, queryClient } = createHarness({
    api: {
      listMessages: async () => canonical,
      submitMessage: async () => Promise.reject(new Error("stream failed")),
    },
    initialScope: {
      apiUrl: "http://api.test",
      projectId: "project-1",
      threadId: "thread-1",
    },
  });

  controller.trySubmit(
    selectedHumanMessage(
      "human-1",
      "submitted",
      selectionWithTransientFields(),
    ),
    context(),
  );
  await flush();

  assert.equal(controller.getSnapshot().scopedError, null);
  assert.deepEqual(
    queryClient.getQueryData<Message[]>(
      queryKeys.threadMessages("http://api.test", "thread-1"),
    ),
    canonical,
  );
});

test("edit settlement uses replacement identity despite canonical payload normalization", async () => {
  const canonical = [
    selectedHumanMessage(
      "human-1",
      "server-normalized edited text",
      persistedSelection(),
    ),
    assistantMessage("assistant-new", "new answer"),
  ];
  const { controller, queryClient } = createHarness({
    api: { listMessages: async () => canonical },
    initialScope: {
      apiUrl: "http://api.test",
      projectId: "project-1",
      threadId: "thread-1",
    },
  });
  queryClient.setQueryData<Message[]>(
    queryKeys.threadMessages("http://api.test", "thread-1"),
    [
      humanMessage("human-1", "old question"),
      assistantMessage("assistant-old", "old answer"),
    ],
  );

  controller.tryEdit("human-1", "edited", context(), {
    selectionMutation: {
      kind: "replace",
      selection: selectionWithTransientFields(),
    },
  });
  await flush();

  assert.equal(controller.getSnapshot().scopedError, null);
  assert.deepEqual(
    queryClient.getQueryData<Message[]>(
      queryKeys.threadMessages("http://api.test", "thread-1"),
    ),
    canonical,
  );
});

test("missing canonical human restores only its unchanged submitted draft", async () => {
  const { controller, queryClient } = createHarness({
    api: {
      listMessages: async () => [],
      submitMessage: async () => Promise.reject(new Error("stream failed")),
    },
    initialScope: {
      apiUrl: "http://api.test",
      projectId: "project-1",
      threadId: "thread-1",
    },
  });
  controller.updateDraft("submitted");
  controller.trySubmit(humanMessage("human-1", "submitted"), context());
  await flush();

  assert.equal(controller.getSnapshot().draft, "submitted");
  assert.deepEqual(
    queryClient.getQueryData(
      queryKeys.threadMessages("http://api.test", "thread-1"),
    ),
    [],
  );
});

test("reconciliation failure preserves the stream error and invalidates once", async () => {
  const { controller, events } = createHarness({
    api: {
      listMessages: async () => Promise.reject(new Error("reconcile failed")),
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
  assert.deepEqual(events, [
    "stale:thread-1",
    "log:Chat request failed",
    "refresh:project-1",
  ]);
});

test("later canonical absence cannot restore over a changed draft revision", async () => {
  const scope = {
    apiUrl: "http://api.test",
    projectId: "project-1",
    threadId: "thread-1",
  } as const;
  const { controller } = createHarness({
    api: {
      listMessages: async () => Promise.reject(new Error("reconcile failed")),
      submitMessage: async () => Promise.reject(new Error("stream failed")),
    },
    initialScope: scope,
  });
  controller.updateDraft("submitted");
  controller.trySubmit(humanMessage("human-1", "submitted"), context());
  await flush();

  controller.updateDraft("newer draft");
  controller.observeCanonicalMessages(scope, []);
  assert.equal(controller.getSnapshot().draft, "newer draft");

  controller.updateDraft("newest draft");
  controller.observeCanonicalMessages(scope, []);
  assert.equal(controller.getSnapshot().draft, "newest draft");
});

test("a visible partial is retired exactly on navigation and invalidated for return", async () => {
  const { controller, events, queryClient } = createHarness({
    api: {
      listMessages: async () => [humanMessage("human-1", "submitted")],
      submitMessage: async () => ({
        messages: (async function* () {
          yield assistantMessage("assistant-partial", "partial");
          throw new Error("stream failed");
        })(),
      }),
    },
    initialScope: {
      apiUrl: "http://api.test",
      projectId: "project-1",
      threadId: "thread-1",
    },
  });
  controller.trySubmit(humanMessage("human-1", "submitted"), context());
  await flush();
  const messageKey = queryKeys.threadMessages("http://api.test", "thread-1");

  assert.deepEqual(
    queryClient
      .getQueryData<
        Message[]
      >(queryKeys.threadMessages("http://api.test", "thread-1"))
      ?.map((message) => message.id),
    ["human-1", "assistant-partial"],
  );
  assert.deepEqual(controller.getSnapshot().scopedError, {
    error: new Error("stream failed"),
    humanMessageId: "human-1",
    kind: "interrupted",
    provisionalAssistantMessageId: "assistant-partial",
    scope: {
      apiUrl: "http://api.test",
      projectId: "project-1",
      threadId: "thread-1",
    },
  });
  queryClient.setQueryData<Message[]>(messageKey, (messages = []) => messages);
  assert.equal(
    queryClient.getQueryCache().find({ exact: true, queryKey: messageKey })
      ?.state.isInvalidated,
    false,
  );

  controller.updateRouteScope({
    apiUrl: "http://api.test",
    projectId: "project-1",
    threadId: "thread-2",
  });
  assert.deepEqual(
    queryClient
      .getQueryData<
        Message[]
      >(queryKeys.threadMessages("http://api.test", "thread-1"))
      ?.map((message) => message.id),
    ["human-1"],
  );
  assert.equal(events.includes("stale:thread-1"), true);
  assert.equal(
    queryClient.getQueryCache().find({ exact: true, queryKey: messageKey })
      ?.state.isInvalidated,
    true,
  );
  controller.updateRouteScope({
    apiUrl: "http://api.test",
    projectId: "project-1",
    threadId: "thread-1",
  });
  assert.equal(controller.getSnapshot().scopedError, null);
});

test("Submit after an interruption removes only its exact provisional assistant", async () => {
  const nextSubmit = deferred<ChatUiMessageStream>();
  let submissionCount = 0;
  const { controller, queryClient } = createHarness({
    api: {
      listMessages: async () => [
        humanMessage("human-old", "old prompt"),
        assistantMessage("assistant-old", "old answer"),
        humanMessage("human-1", "interrupted prompt"),
      ],
      submitMessage: async () => {
        submissionCount += 1;
        if (submissionCount > 1) return nextSubmit.promise;
        return {
          messages: (async function* () {
            yield assistantMessage("assistant-partial", "partial");
            throw new Error("stream failed");
          })(),
        };
      },
    },
    initialScope: {
      apiUrl: "http://api.test",
      projectId: "project-1",
      threadId: "thread-1",
    },
  });
  const messageKey = queryKeys.threadMessages("http://api.test", "thread-1");
  queryClient.setQueryData<Message[]>(messageKey, [
    humanMessage("human-old", "old prompt"),
    assistantMessage("assistant-old", "old answer"),
  ]);

  controller.trySubmit(
    humanMessage("human-1", "interrupted prompt"),
    context(),
  );
  await flush();
  assert.equal(controller.getSnapshot().scopedError?.kind, "interrupted");

  assert.equal(
    controller.trySubmit(humanMessage("human-2", "next prompt"), context())
      .accepted,
    true,
  );
  assert.equal(controller.getSnapshot().scopedError, null);
  assert.deepEqual(
    queryClient.getQueryData<Message[]>(messageKey)?.map(({ id }) => id),
    ["human-old", "assistant-old", "human-1", "human-2"],
  );

  nextSubmit.resolve(emptyStream());
  await flush();
});

test("Fork after an interruption removes only its exact provisional assistant", async () => {
  const fork = deferred<ChatThread>();
  const { controller, queryClient } = createHarness({
    api: {
      forkThread: () => fork.promise,
      listMessages: async () => [
        humanMessage("human-old", "old prompt"),
        assistantMessage("assistant-old", "old answer"),
        humanMessage("human-1", "interrupted prompt"),
      ],
      submitMessage: async () => ({
        messages: (async function* () {
          yield assistantMessage("assistant-partial", "partial");
          throw new Error("stream failed");
        })(),
      }),
    },
    initialScope: {
      apiUrl: "http://api.test",
      projectId: "project-1",
      threadId: "thread-1",
    },
  });
  const messageKey = queryKeys.threadMessages("http://api.test", "thread-1");
  queryClient.setQueryData<Message[]>(messageKey, [
    humanMessage("human-old", "old prompt"),
    assistantMessage("assistant-old", "old answer"),
  ]);

  controller.trySubmit(
    humanMessage("human-1", "interrupted prompt"),
    context(),
  );
  await flush();
  assert.equal(controller.getSnapshot().scopedError?.kind, "interrupted");

  assert.equal(controller.tryFork("assistant-old").accepted, true);
  assert.equal(controller.getSnapshot().scopedError, null);
  assert.deepEqual(
    queryClient.getQueryData<Message[]>(messageKey)?.map(({ id }) => id),
    ["human-old", "assistant-old", "human-1"],
  );
  assert.equal(
    queryClient.getQueryCache().find({ exact: true, queryKey: messageKey })
      ?.state.isInvalidated,
    true,
  );

  fork.resolve(thread("forked-thread"));
  await flush();
});

test("a route-stale partial is removed when reconciliation also fails", async () => {
  const failStream = deferred<void>();
  const { controller, queryClient } = createHarness({
    api: {
      listMessages: async () => Promise.reject(new Error("reconcile failed")),
      submitMessage: async () => ({
        messages: (async function* () {
          yield assistantMessage("assistant-partial", "partial");
          await failStream.promise;
          throw new Error("stream failed");
        })(),
      }),
    },
    initialScope: {
      apiUrl: "http://api.test",
      projectId: "project-1",
      threadId: "thread-1",
    },
  });
  const messageKey = queryKeys.threadMessages("http://api.test", "thread-1");

  controller.trySubmit(humanMessage("human-1", "submitted"), context());
  await flush();
  assert.deepEqual(
    queryClient.getQueryData<Message[]>(messageKey)?.map(({ id }) => id),
    ["human-1", "assistant-partial"],
  );

  controller.updateRouteScope({
    apiUrl: "http://api.test",
    projectId: "project-1",
    threadId: "thread-2",
  });
  failStream.resolve();
  await flush();
  assert.deepEqual(
    queryClient.getQueryData<Message[]>(messageKey)?.map(({ id }) => id),
    ["human-1"],
  );

  controller.updateRouteScope({
    apiUrl: "http://api.test",
    projectId: "project-1",
    threadId: "thread-1",
  });
  assert.equal(controller.getSnapshot().scopedError, null);
  assert.deepEqual(
    queryClient.getQueryData<Message[]>(messageKey)?.map(({ id }) => id),
    ["human-1"],
  );
});

test("retiring a settled interruption does not recreate an absent message query", async () => {
  const { controller, queryClient } = createHarness({
    api: {
      listMessages: async () => [humanMessage("human-1", "submitted")],
      submitMessage: async () => ({
        messages: (async function* () {
          yield assistantMessage("assistant-partial", "partial");
          throw new Error("stream failed");
        })(),
      }),
    },
    initialScope: {
      apiUrl: "http://api.test",
      projectId: "project-1",
      threadId: "thread-1",
    },
  });
  const messageKey = queryKeys.threadMessages("http://api.test", "thread-1");
  controller.trySubmit(humanMessage("human-1", "submitted"), context());
  await flush();
  assert.equal(controller.getSnapshot().scopedError?.kind, "interrupted");

  queryClient.removeQueries({ exact: true, queryKey: messageKey });
  controller.updateRouteScope({
    apiUrl: "http://api.test",
    projectId: "project-1",
    threadId: "thread-2",
  });

  assert.equal(queryClient.getQueryData(messageKey), undefined);
});

test("ordinary canonical hydration clears an obsolete interrupted response", async () => {
  const scope = {
    apiUrl: "http://api.test",
    projectId: "project-1",
    threadId: "thread-1",
  } as const;
  const { controller } = createHarness({
    api: {
      listMessages: async () => [humanMessage("human-1", "submitted")],
      submitMessage: async () => ({
        messages: (async function* () {
          yield assistantMessage("assistant-partial", "partial");
          throw new Error("stream failed");
        })(),
      }),
    },
    initialScope: scope,
  });
  controller.trySubmit(humanMessage("human-1", "submitted"), context());
  await flush();
  assert.equal(controller.getSnapshot().scopedError?.kind, "interrupted");

  controller.observeCanonicalMessages(scope, [
    humanMessage("human-1", "submitted"),
    assistantMessage("assistant-canonical", "answer"),
  ]);

  assert.equal(controller.getSnapshot().scopedError, null);
});

test("Retry preserves the durable human text and saved selection mutation", async () => {
  let editCall:
    | Readonly<{
        humanMessageId: string;
        selectionMutation: unknown;
        text: string;
      }>
    | undefined;
  const canonicalHuman = {
    ...humanMessage("human-1", "saved prompt"),
    metadata: {
      selection: {
        document_id: "document-1",
        pages: [],
        sentence_indices: [3],
        source_offsets: null,
        text: "saved selection",
      },
    },
  } satisfies Message;
  const { controller, events, queryClient } = createHarness({
    api: {
      editMessage: async (
        _scope,
        humanMessageId,
        text,
        _context,
        _signal,
        selectionMutation,
      ) => {
        editCall = { humanMessageId, selectionMutation, text };
        return emptyStream();
      },
      listMessages: async () => [
        canonicalHuman,
        assistantMessage("assistant-retry", "answer"),
      ],
    },
    initialScope: {
      apiUrl: "http://api.test",
      projectId: "project-1",
      threadId: "thread-1",
    },
  });
  queryClient.setQueryData<Message[]>(
    queryKeys.threadMessages("http://api.test", "thread-1"),
    [canonicalHuman],
  );
  assert.equal(
    controller.tryRetryResponse("human-1", context(), true).accepted,
    true,
  );
  await flush();

  assert.deepEqual(editCall, {
    humanMessageId: "human-1",
    selectionMutation: { kind: "preserve" },
    text: "saved prompt",
  });
  assert.equal(
    events.some((event) => event.startsWith("anchors:")),
    false,
  );
});

test("Retry failure after navigation cannot publish a stale error", async () => {
  const canonical = deferred<Message[]>();
  const { controller, queryClient } = createHarness({
    api: {
      editMessage: async () => Promise.reject(new Error("retry failed")),
      listMessages: () => canonical.promise,
    },
    initialScope: {
      apiUrl: "http://api.test",
      projectId: "project-1",
      threadId: "thread-1",
    },
  });
  queryClient.setQueryData<Message[]>(
    queryKeys.threadMessages("http://api.test", "thread-1"),
    [humanMessage("human-1", "saved prompt")],
  );
  controller.tryRetryResponse("human-1", context(), true);
  controller.updateRouteScope({
    apiUrl: "http://api.test",
    projectId: "project-1",
    threadId: "thread-2",
  });
  canonical.resolve([humanMessage("human-1", "saved prompt")]);
  await flush();

  assert.equal(controller.getSnapshot().scopedError, null);
});

test("Retry admission uses only the supplied UUID and current visible tail", async () => {
  let retryGenerations = 0;
  const { controller, queryClient } = createHarness({
    api: {
      editMessage: async () => {
        retryGenerations += 1;
        return emptyStream();
      },
      listMessages: async () => [
        humanMessage("human-latest", "latest prompt"),
        assistantMessage("assistant-retry", "answer"),
      ],
    },
    initialScope: {
      apiUrl: "http://api.test",
      projectId: "project-1",
      threadId: "thread-1",
    },
  });
  queryClient.setQueryData<Message[]>(
    queryKeys.threadMessages("http://api.test", "thread-1"),
    [
      humanMessage("human-old", "old prompt"),
      assistantMessage("assistant-old", "old answer"),
      humanMessage("human-latest", "latest prompt"),
    ],
  );

  assert.deepEqual(controller.tryRetryResponse("human-old", context(), true), {
    accepted: false,
    reason: "ineligible-retry",
  });
  assert.deepEqual(
    controller.tryRetryResponse("human-latest", context(), false),
    { accepted: false, reason: "ineligible-retry" },
  );
  assert.equal(retryGenerations, 0);
  assert.equal(
    controller.tryRetryResponse("human-latest", context(), true).accepted,
    true,
  );
  await flush();
  assert.equal(retryGenerations, 1);
});

test("Retry from an exact interruption removes that partial only after admission", async () => {
  const retryStream = deferred<ChatUiMessageStream>();
  let retryGenerations = 0;
  const { controller, queryClient } = createHarness({
    api: {
      editMessage: async () => {
        retryGenerations += 1;
        return retryStream.promise;
      },
      listMessages: async () => [humanMessage("human-1", "saved prompt")],
      submitMessage: async () => ({
        messages: (async function* () {
          yield assistantMessage("assistant-partial", "partial");
          throw new Error("stream failed");
        })(),
      }),
    },
    initialScope: {
      apiUrl: "http://api.test",
      projectId: "project-1",
      threadId: "thread-1",
    },
  });

  controller.trySubmit(humanMessage("human-1", "saved prompt"), context());
  await flush();
  assert.equal(controller.getSnapshot().scopedError?.kind, "interrupted");
  assert.equal(
    controller.tryRetryResponse("human-1", context(), true).accepted,
    true,
  );
  assert.deepEqual(controller.tryRetryResponse("human-1", context(), false), {
    accepted: false,
    reason: "ineligible-retry",
  });
  await flush();

  assert.equal(retryGenerations, 1);
  assert.equal(controller.getSnapshot().scopedError, null);
  assert.equal(
    queryClient
      .getQueryData<
        Message[]
      >(queryKeys.threadMessages("http://api.test", "thread-1"))
      ?.some((message) => message.id === "assistant-partial"),
    false,
  );
  retryStream.reject(new Error("retry failed"));
  await flush();
});

test("Stop retires before a late failure and skips reconciliation", async () => {
  const stream = deferred<ChatUiMessageStream>();
  let canonicalFetches = 0;
  const { controller } = createHarness({
    api: {
      listMessages: async () => {
        canonicalFetches += 1;
        return [];
      },
      submitMessage: () => stream.promise,
    },
    initialScope: {
      apiUrl: "http://api.test",
      projectId: "project-1",
      threadId: "thread-1",
    },
  });
  controller.trySubmit(humanMessage("human-1", "submitted"), context());
  assert.equal(controller.stopVisibleThread(), true);
  stream.reject(new Error("late failure"));
  await flush();

  assert.equal(canonicalFetches, 0);
  assert.equal(controller.getSnapshot().scopedError, null);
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

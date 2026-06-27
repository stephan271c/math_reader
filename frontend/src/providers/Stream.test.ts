import test from "node:test";
import assert from "node:assert/strict";
import { toast } from "sonner";

import type { ChatUiMessageStream } from "@/lib/chat-api";
import type {
  DocumentChatAnchorCreate,
  DocumentChatAnchorRead,
} from "@/lib/backend-api";
import type { ChatRunContext } from "@/lib/chat-scope";
import type { ChatPdfContextSnapshot } from "@/lib/chat-pdf-context-delta";
import type { ChatThread, Message } from "@/lib/chat-types";
import {
  chatSessionReducer as reduceChatSession,
  initialChatSessionState,
} from "@/providers/Stream";
import {
  removeMessageAndFollowing,
  replaceHumanMessageAndRemoveFollowing,
} from "@/lib/chat-stream-state";
import {
  createChatMutationRunner,
  registerChatRunController,
  runIfChatRunCurrent,
  stopChatRunControllers,
  type ChatMutationBackend,
  type ChatMutationRunnerDeps,
  type ChatRunControllerStore,
} from "@/providers/stream-provider-actions";
import { requireSubmitHumanMessage } from "@/providers/stream-contracts";

const human: Message = {
  id: "h1",
  role: "user",
  parts: [{ type: "text", text: "Question" }],
};

const assistant: Message = {
  id: "a1",
  role: "assistant",
  parts: [{ type: "text", text: "Answer" }],
};

const context: ChatRunContext = {
  agentApiKey: null,
  agentBaseUrl: null,
  agentModel: null,
  agentProvider: null,
  agentReasoningEffort: null,
  project_id: "project-1",
  selection: null,
};

function contextWithSelection(): ChatRunContext {
  return {
    ...context,
    selection: {
      document_id: "doc-1",
      document_title: "Active Paper.pdf",
      pages: [
        {
          page_index: 2,
          rects: [{ x0: 10, x1: 40, y0: 20, y1: 60 }],
        },
      ],
      sentence_indices: [1, 3],
      source_offsets: { start: 12, end: 48 },
      text: "Selected theorem text",
    },
  };
}

function emptyStream(): ChatUiMessageStream {
  return {
    messages: (async function* () {})(),
  };
}

function settleMutationTasks(): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, 0));
}

const apiUrl = "http://api.test";

const projectOneToken = {
  projectId: "project-1",
  revision: 1,
};

const projectTwoToken = {
  projectId: "project-2",
  revision: 1,
};

const projectAToken = {
  projectId: "project-a",
  revision: 1,
};

const projectBToken = {
  projectId: "project-b",
  revision: 1,
};

const emptyProjectToken = {
  projectId: "",
  revision: 1,
};

const runOne = "run-1";
const runTwo = "run-2";

function tokenForProject(projectId: string) {
  if (projectId === "project-2") return projectTwoToken;
  if (projectId === "project-a") return projectAToken;
  if (projectId === "project-b") return projectBToken;
  if (projectId === "") return emptyProjectToken;
  return projectOneToken;
}

function ownedAction(action: Record<string, unknown>) {
  const projectId =
    typeof action.projectId === "string" ? action.projectId : "project-1";
  const projectToken =
    "projectToken" in action ? action.projectToken : tokenForProject(projectId);
  return {
    projectId,
    projectToken,
    ...action,
  } as Parameters<typeof reduceChatSession>[1];
}

function chatSessionReducer(
  state: typeof initialChatSessionState,
  action: Record<string, unknown>,
) {
  const actionProjectId =
    typeof action.projectId === "string" ? action.projectId : "project-1";
  const actionProjectToken =
    "projectToken" in action
      ? (action.projectToken as typeof projectOneToken)
      : tokenForProject(actionProjectId);
  const activeState = state.activeProjectToken
    ? state
    : reduceChatSession(state, {
        type: "activeProjectChanged",
        projectId: actionProjectId,
        projectToken: actionProjectToken,
      });

  return reduceChatSession(activeState, ownedAction(action));
}

function threadFixture(id: string, projectId = "project-1"): ChatThread {
  return {
    created_at: "2026-01-01T00:00:00.000Z",
    id,
    preview: null,
    project_id: projectId,
    title: id,
    updated_at: "2026-01-01T00:00:00.000Z",
  };
}

function chatAnchorFixture(
  documentId: string,
  payload: DocumentChatAnchorCreate,
): DocumentChatAnchorRead {
  return {
    created_at: "2026-01-01T00:00:00.000Z",
    document_id: documentId,
    id: "anchor-1",
    message_id: payload.message_id ?? null,
    pages: payload.pages,
    selected_text: payload.selected_text ?? null,
    sentence_indices: payload.sentence_indices ?? null,
    source_offsets: payload.source_offsets ?? null,
    thread_id: payload.thread_id,
    updated_at: "2026-01-01T00:00:00.000Z",
  };
}

type MutationDispatch = ChatMutationRunnerDeps["dispatch"];

function controllerStoreFixture(): ChatRunControllerStore {
  return {
    abortControllersByRunId: new Map(),
    pendingRunIds: new Set(),
    runIdsByThread: new Map(),
  };
}

function createTestChatMutationRunner(options: {
  api?: Partial<ChatMutationBackend>;
  controllerStore?: ChatRunControllerStore;
  dispatch?: MutationDispatch;
  isProjectCurrent?: ChatMutationRunnerDeps["isProjectCurrent"];
  lastSentPdfContextByThread?: Map<string, ChatPdfContextSnapshot>;
  loadThreads?: () => Promise<ChatThread[]>;
  markThreadMessagesPreloaded?: (threadId: string) => void;
  refreshBackendDocumentChatAnchors?: ChatMutationRunnerDeps["refreshBackendDocumentChatAnchors"];
  selectThread?: (threadId: string) => void;
  upsertThreadAtTop?: ChatMutationRunnerDeps["upsertThreadAtTop"];
}) {
  return createChatMutationRunner({
    api: options.api,
    apiUrl,
    controllerStore: options.controllerStore ?? controllerStoreFixture(),
    dispatch: options.dispatch ?? (() => undefined),
    isProjectCurrent: options.isProjectCurrent ?? (() => true),
    lastSentPdfContextByThread:
      options.lastSentPdfContextByThread ?? new Map(),
    loadThreads: options.loadThreads ?? (async () => []),
    markThreadMessagesPreloaded:
      options.markThreadMessagesPreloaded ?? (() => undefined),
    refreshBackendDocumentChatAnchors:
      options.refreshBackendDocumentChatAnchors ?? (() => undefined),
    selectThread: options.selectThread ?? (() => undefined),
    upsertThreadAtTop: options.upsertThreadAtTop ?? (() => undefined),
  });
}

type StartExistingThreadTestMutationOptions = {
  context: ChatRunContext;
  dispatch?: MutationDispatch;
  lastSentPdfContextByThread: Map<string, ChatPdfContextSnapshot>;
  messages: Message[];
  projectId?: string;
  projectToken?: typeof projectOneToken;
  request: (
    context: ChatRunContext,
    signal: AbortSignal,
  ) => Promise<ChatUiMessageStream>;
  rollbackMessages: (
    runId: string,
    threadId: string,
    messages: Message[],
  ) => void;
  setMessages: (runId: string, threadId: string, messages: Message[]) => void;
  runId: string;
  threadId: string;
};

function startRerunExistingThreadTestMutation(
  options: StartExistingThreadTestMutationOptions & {
    assistantMessageId?: string;
  },
): void {
  const {
    assistantMessageId = "a1",
    projectId = "project-1",
    projectToken = projectOneToken,
    dispatch,
    request,
    rollbackMessages,
    setMessages,
    threadId,
  } = options;
  const runner = createTestChatMutationRunner({
    api: {
      rerunChatMessage: (
        _apiUrl,
        _threadId,
        _assistantMessageId,
        context,
        signal,
      ) => request(context, signal ?? new AbortController().signal),
    },
    dispatch:
      dispatch ??
      ((action) => {
        if (action.type === "runMessagesUpdated") {
          setMessages(action.runId, action.threadId, action.next as Message[]);
        }
        if (action.type === "runMessagesRolledBack") {
          rollbackMessages(
            action.runId,
            action.threadId,
            action.next as Message[],
          );
        }
      }),
    lastSentPdfContextByThread: options.lastSentPdfContextByThread,
  });
  runner.rerun({
    assistantMessageId,
    context: options.context,
    messages: options.messages,
    projectId,
    projectToken,
    runId: options.runId,
    threadId,
  });
}

function startEditExistingThreadTestMutation(
  options: StartExistingThreadTestMutationOptions & {
    humanMessageId?: string;
    message?: string;
  },
): void {
  const {
    humanMessageId = "h1",
    message = "Edited",
    projectId = "project-1",
    projectToken = projectOneToken,
    dispatch,
    request,
    rollbackMessages,
    setMessages,
    threadId,
  } = options;
  const runner = createTestChatMutationRunner({
    api: {
      editChatMessage: (
        _apiUrl,
        _threadId,
        _humanMessageId,
        _message,
        context,
        signal,
      ) => request(context, signal ?? new AbortController().signal),
    },
    dispatch:
      dispatch ??
      ((action) => {
        if (action.type === "runMessagesUpdated") {
          setMessages(action.runId, action.threadId, action.next as Message[]);
        }
        if (action.type === "runMessagesRolledBack") {
          rollbackMessages(
            action.runId,
            action.threadId,
            action.next as Message[],
          );
        }
      }),
    lastSentPdfContextByThread: options.lastSentPdfContextByThread,
  });
  runner.edit({
    context: options.context,
    humanMessageId,
    message,
    messages: options.messages,
    projectId,
    projectToken,
    runId: options.runId,
    threadId,
  });
}

function recordPendingMutationDispatch(
  events: string[],
  onThreadMessages?: (messages: Message[]) => void,
): MutationDispatch {
  return (action) => {
    if (action.type === "threadCreationStarted") {
      events.push(
        `pending:${action.messages.map((message) => message.id).join(",")}`,
      );
    }
    if (action.type === "threadCreationResolved") {
      events.push(
        `thread:${action.threadId}:${action.messages
          .map((message) => message.id)
          .join(",")}`,
      );
      onThreadMessages?.(action.messages);
    }
    if (action.type === "runStreaming") {
      events.push(`streaming:${action.threadId}`);
    }
  };
}

type StartSubmitTestMutationOptions = {
  controllerStore?: ChatRunControllerStore;
  context: ChatRunContext;
  createDocumentChatAnchor?: ChatMutationBackend["createDocumentChatAnchor"];
  createThread?: (signal: AbortSignal) => Promise<ChatThread> | ChatThread;
  dispatch?: MutationDispatch;
  humanMessage?: Message;
  isProjectCurrent?: ChatMutationRunnerDeps["isProjectCurrent"];
  lastSentPdfContextByThread: Map<string, ChatPdfContextSnapshot>;
  markThreadMessagesPreloaded?: (threadId: string) => void;
  messages: Message[];
  projectId?: string;
  projectToken?: typeof projectOneToken;
  refreshBackendDocumentChatAnchors?: ChatMutationRunnerDeps["refreshBackendDocumentChatAnchors"];
  request?: (
    context: ChatRunContext,
    threadId: string,
    signal: AbortSignal,
  ) => Promise<ChatUiMessageStream>;
  runId: string;
  selectThread?: (threadId: string) => void;
  threadId?: string | null;
  upsertThreadAtTop?: ChatMutationRunnerDeps["upsertThreadAtTop"];
};

function startSubmitTestMutation(
  options: StartSubmitTestMutationOptions,
): void {
  const runner = createTestChatMutationRunner({
    api: {
      ...(options.createDocumentChatAnchor
        ? { createDocumentChatAnchor: options.createDocumentChatAnchor }
        : {}),
      createProjectChatThread: async (_apiUrl, _projectId, _title, signal) =>
        options.createThread
          ? options.createThread(signal ?? new AbortController().signal)
          : threadFixture("thread-new"),
      streamChatRun: (_apiUrl, threadId, _text, context, _messageId, signal) =>
        options.request
          ? options.request(
              context,
              threadId,
              signal ?? new AbortController().signal,
            )
          : Promise.resolve(emptyStream()),
    },
    controllerStore: options.controllerStore,
    dispatch: options.dispatch ?? (() => undefined),
    isProjectCurrent: options.isProjectCurrent ?? (() => true),
    lastSentPdfContextByThread: options.lastSentPdfContextByThread,
    markThreadMessagesPreloaded: options.markThreadMessagesPreloaded,
    refreshBackendDocumentChatAnchors:
      options.refreshBackendDocumentChatAnchors,
    selectThread: options.selectThread,
    upsertThreadAtTop: options.upsertThreadAtTop,
  });
  runner.submit({
    context: options.context,
    humanMessage: options.humanMessage ?? human,
    messages: options.messages,
    projectId: options.projectId ?? "project-1",
    projectToken: options.projectToken ?? projectOneToken,
    runId: options.runId,
    threadId: options.threadId ?? null,
  });
}

function visibleMessages(
  state: typeof initialChatSessionState,
  projectId: string,
  threadId: string | null,
): Message[] {
  if (threadId) {
    return state.messagesByThread[threadId] ?? [];
  }
  return state.pendingProjectId === projectId ? state.pendingMessages : [];
}

function visibleRunState(
  state: typeof initialChatSessionState,
  projectId: string,
  threadId: string | null,
): string {
  if (threadId) {
    return state.runStateByThread[threadId] ?? "idle";
  }
  return state.pendingProjectId === projectId ? state.pendingRunState : "idle";
}

test("stream provider submit contract requires a human message", () => {
  assert.throws(
    () => requireSubmitHumanMessage({ messages: [assistant] }),
    /Cannot submit chat run: user message is required\./,
  );
});

test("stream provider rerun contract rejects missing target before side effects", () => {
  assert.throws(
    () => removeMessageAndFollowing([human, assistant], "missing"),
    /Cannot rerun chat message: assistant message "missing" is not in current state\./,
  );
});

test("stream provider rerun contract rejects wrong-role target before side effects", () => {
  assert.throws(
    () => removeMessageAndFollowing([human, assistant], "h1"),
    /Cannot rerun chat message: assistant message "h1" is not in current state\./,
  );
});

test("stream provider rerun contract computes local state for valid target", () => {
  assert.deepEqual(removeMessageAndFollowing([human, assistant], "a1"), [
    human,
  ]);
});

test("stream provider edit contract rejects missing target before side effects", () => {
  assert.throws(
    () =>
      replaceHumanMessageAndRemoveFollowing(
        [human, assistant],
        "missing",
        "Edited",
      ),
    /Cannot edit chat message: user message "missing" is not in current state\./,
  );
});

test("stream provider edit contract rejects wrong-role target before side effects", () => {
  assert.throws(
    () =>
      replaceHumanMessageAndRemoveFollowing([human, assistant], "a1", "Edited"),
    /Cannot edit chat message: user message "a1" is not in current state\./,
  );
});

test("stream provider edit contract computes local state for valid target", () => {
  assert.deepEqual(
    replaceHumanMessageAndRemoveFollowing([human, assistant], "h1", "Edited"),
    [{ id: "h1", role: "user", parts: [{ type: "text", text: "Edited" }] }],
  );
});

test("stream provider mutation does not start request for invalid rerun target", () => {
  let calledBackendRequest = false;
  let appliedMessages: Message[] | undefined;

  assert.throws(
    () =>
      startRerunExistingThreadTestMutation({
        assistantMessageId: "missing",
        context,
        lastSentPdfContextByThread: new Map(),
        messages: [human, assistant],
        request: async () => {
          calledBackendRequest = true;
          return emptyStream();
        },
        runId: runOne,
        rollbackMessages: (_runId, _threadId, messages) => {
          appliedMessages = messages;
        },
        setMessages: (_runId, _threadId, messages) => {
          appliedMessages = messages;
        },
        threadId: "thread-1",
      }),
    /Cannot rerun chat message: assistant message "missing" is not in current state\./,
  );

  assert.equal(calledBackendRequest, false);
  assert.equal(appliedMessages, undefined);
});

test("stream provider mutation does not start request for wrong-role rerun target", () => {
  let calledBackendRequest = false;
  let appliedMessages: Message[] | undefined;

  assert.throws(
    () =>
      startRerunExistingThreadTestMutation({
        assistantMessageId: "h1",
        context,
        lastSentPdfContextByThread: new Map(),
        messages: [human, assistant],
        request: async () => {
          calledBackendRequest = true;
          return emptyStream();
        },
        runId: runOne,
        rollbackMessages: (_runId, _threadId, messages) => {
          appliedMessages = messages;
        },
        setMessages: (_runId, _threadId, messages) => {
          appliedMessages = messages;
        },
        threadId: "thread-1",
      }),
    /Cannot rerun chat message: assistant message "h1" is not in current state\./,
  );

  assert.equal(calledBackendRequest, false);
  assert.equal(appliedMessages, undefined);
});

test("stream provider mutation does not start request for missing edit target", () => {
  let calledBackendRequest = false;
  let appliedMessages: Message[] | undefined;

  assert.throws(
    () =>
      startEditExistingThreadTestMutation({
        context,
        humanMessageId: "missing",
        lastSentPdfContextByThread: new Map(),
        message: "Edited",
        messages: [human, assistant],
        request: async () => {
          calledBackendRequest = true;
          return emptyStream();
        },
        runId: runOne,
        rollbackMessages: (_runId, _threadId, messages) => {
          appliedMessages = messages;
        },
        setMessages: (_runId, _threadId, messages) => {
          appliedMessages = messages;
        },
        threadId: "thread-1",
      }),
    /Cannot edit chat message: user message "missing" is not in current state\./,
  );

  assert.equal(calledBackendRequest, false);
  assert.equal(appliedMessages, undefined);
});

test("stream provider mutation does not start request for invalid edit target", () => {
  let calledBackendRequest = false;
  let appliedMessages: Message[] | undefined;

  assert.throws(
    () =>
      startEditExistingThreadTestMutation({
        context,
        humanMessageId: "a1",
        lastSentPdfContextByThread: new Map(),
        message: "Edited",
        messages: [human, assistant],
        request: async () => {
          calledBackendRequest = true;
          return emptyStream();
        },
        runId: runOne,
        rollbackMessages: (_runId, _threadId, messages) => {
          appliedMessages = messages;
        },
        setMessages: (_runId, _threadId, messages) => {
          appliedMessages = messages;
        },
        threadId: "thread-1",
      }),
    /Cannot edit chat message: user message "a1" is not in current state\./,
  );

  assert.equal(calledBackendRequest, false);
  assert.equal(appliedMessages, undefined);
});

test("stream provider mutation applies local state before backend request", async () => {
  const events: string[] = [];

  startRerunExistingThreadTestMutation({
    context,
    lastSentPdfContextByThread: new Map(),
    messages: [human, assistant],
    request: async () => {
      events.push("backend");
      return emptyStream();
    },
    runId: runOne,
    rollbackMessages: (_runId, _threadId, messages) => {
      events.push(
        `rollback:${messages.map((message) => message.id).join(",")}`,
      );
    },
    setMessages: (_runId, _threadId, messages) => {
      events.push(
        `messages:${messages.map((message) => message.id).join(",")}`,
      );
    },
    threadId: "thread-1",
  });

  await new Promise((resolve) => setTimeout(resolve, 0));

  assert.deepEqual(events, ["messages:h1", "backend"]);
});

test("stream provider first submit applies provisional messages before thread creation", async () => {
  const events: string[] = [];
  let appliedThreadMessages: Message[] | undefined;

  startSubmitTestMutation({
    context,
    createThread: async () => {
      events.push("create");
      return threadFixture("thread-new");
    },
    dispatch: recordPendingMutationDispatch(events, (messages) => {
      appliedThreadMessages = messages;
    }),
    lastSentPdfContextByThread: new Map(),
    messages: [],
    request: async () => {
      events.push("backend");
      return emptyStream();
    },
    runId: runOne,
    selectThread: (threadId) => {
      events.push(`select:${threadId}`);
    },
  });

  await new Promise((resolve) => setTimeout(resolve, 0));

  assert.deepEqual(events, [
    "pending:h1",
    "create",
    "thread:thread-new:h1",
    "select:thread-new",
    "streaming:thread-new",
    "backend",
  ]);
  assert.deepEqual(appliedThreadMessages, [human]);
});

test("stream provider submit with selection creates a chat anchor for the resolved thread", async () => {
  const selectedContext = contextWithSelection();
  const selection = selectedContext.selection;
  assert.ok(selection);
  const anchorCalls: Array<{
    documentId: string;
    payload: DocumentChatAnchorCreate;
  }> = [];
  let mutationCurrent = true;
  let refreshDocumentId: string | undefined;
  let refreshIsCurrent: (() => boolean) | undefined;

  startSubmitTestMutation({
    context: selectedContext,
    createDocumentChatAnchor: async (_apiUrl, documentId, payload) => {
      anchorCalls.push({ documentId, payload });
      return chatAnchorFixture(documentId, payload);
    },
    createThread: () => threadFixture("thread-anchor"),
    isProjectCurrent: () => mutationCurrent,
    lastSentPdfContextByThread: new Map(),
    messages: [],
    refreshBackendDocumentChatAnchors: (documentId, options) => {
      refreshDocumentId = documentId;
      refreshIsCurrent = options?.isCurrent;
    },
    request: async () => emptyStream(),
    runId: runOne,
  });

  await settleMutationTasks();
  await settleMutationTasks();

  assert.deepEqual(anchorCalls, [
    {
      documentId: "doc-1",
      payload: {
        message_id: human.id,
        pages: selection.pages,
        selected_text: selection.text,
        sentence_indices: selection.sentence_indices,
        source_offsets: selection.source_offsets,
        thread_id: "thread-anchor",
      },
    },
  ]);
  assert.equal(refreshDocumentId, "doc-1");
  assert.equal(refreshIsCurrent?.(), true);
  mutationCurrent = false;
  assert.equal(refreshIsCurrent?.(), false);
});

test("stream provider submit without selection does not create a chat anchor", async () => {
  let anchorCallCount = 0;

  startSubmitTestMutation({
    context,
    createDocumentChatAnchor: async (_apiUrl, documentId, payload) => {
      anchorCallCount += 1;
      return chatAnchorFixture(documentId, payload);
    },
    lastSentPdfContextByThread: new Map(),
    messages: [],
    request: async () => emptyStream(),
    runId: runOne,
  });

  await settleMutationTasks();

  assert.equal(anchorCallCount, 0);
});

test("stream provider rerun and edit do not create chat anchors", async () => {
  let anchorCallCount = 0;
  const runner = createTestChatMutationRunner({
    api: {
      createDocumentChatAnchor: async (_apiUrl, documentId, payload) => {
        anchorCallCount += 1;
        return chatAnchorFixture(documentId, payload);
      },
      editChatMessage: async () => emptyStream(),
      rerunChatMessage: async () => emptyStream(),
    },
    lastSentPdfContextByThread: new Map(),
  });

  runner.rerun({
    assistantMessageId: "a1",
    context: contextWithSelection(),
    messages: [human, assistant],
    projectId: "project-1",
    projectToken: projectOneToken,
    runId: runOne,
    threadId: "thread-rerun",
  });
  runner.edit({
    context: contextWithSelection(),
    humanMessageId: "h1",
    message: "Edited",
    messages: [human, assistant],
    projectId: "project-1",
    projectToken: projectOneToken,
    runId: runTwo,
    threadId: "thread-edit",
  });

  await settleMutationTasks();

  assert.equal(anchorCallCount, 0);
});

test("stream provider submit anchor failure after project switch does not warn", async (t) => {
  const toastCount = toast.getToasts().length;
  const consoleError = t.mock.method(console, "error", () => {});
  let anchorCallCount = 0;
  let mutationCurrent = true;

  startSubmitTestMutation({
    context: contextWithSelection(),
    createDocumentChatAnchor: async () => {
      anchorCallCount += 1;
      mutationCurrent = false;
      throw new Error("anchor failed");
    },
    isProjectCurrent: () => mutationCurrent,
    lastSentPdfContextByThread: new Map(),
    messages: [],
    request: async () => emptyStream(),
    runId: runOne,
  });

  await settleMutationTasks();
  await settleMutationTasks();

  assert.equal(anchorCallCount, 1);
  assert.equal(consoleError.mock.callCount(), 0);
  assert.equal(toast.getToasts().length, toastCount);
});

test("stream provider rejects mismatched project commands before side effects", async () => {
  const events: string[] = [];
  const controllerStore = controllerStoreFixture();

  startSubmitTestMutation({
    controllerStore,
    context,
    createThread: () => {
      events.push("create");
      return threadFixture("thread-new");
    },
    dispatch: (action) => {
      events.push(action.type);
    },
    lastSentPdfContextByThread: new Map(),
    messages: [],
    projectId: "project-2",
    projectToken: projectOneToken,
    request: async () => {
      events.push("backend");
      return emptyStream();
    },
    runId: runOne,
    selectThread: (threadId) => {
      events.push(`select:${threadId}`);
    },
    upsertThreadAtTop: (thread) => {
      events.push(`upsert:${thread.id}`);
    },
  });

  await new Promise((resolve) => setTimeout(resolve, 0));

  assert.deepEqual(events, []);
  assert.equal(controllerStore.abortControllersByRunId.size, 0);
  assert.equal(controllerStore.pendingRunIds.size, 0);
  assert.equal(controllerStore.runIdsByThread.size, 0);
});

test("stream provider first submit skips thread selection when reducer rejects stale resolution", async () => {
  const events: string[] = [];
  let state = reduceChatSession(initialChatSessionState, {
    type: "activeProjectChanged",
    projectId: "project-a",
    projectToken: projectAToken,
  });
  let resolveThreadCreation: (threadId: string) => void = () => undefined;

  startSubmitTestMutation({
    context: { ...context, project_id: "project-a" },
    selectThread: (activeThreadId) => {
      events.push(`select:${activeThreadId}`);
    },
    createThread: async () => {
      events.push("create");
      return new Promise<ChatThread>((resolve) => {
        resolveThreadCreation = (threadId) =>
          resolve(threadFixture(threadId, "project-a"));
      });
    },
    dispatch: (action) => {
      const previousState = state;
      state = reduceChatSession(state, action);
      if (action.type === "threadCreationStarted") {
        events.push(
          `pending:${action.messages.map((message) => message.id).join(",")}`,
        );
      }
      if (action.type === "threadCreationResolved") {
        events.push(`resolved:${state !== previousState}`);
      }
      return state !== previousState;
    },
    lastSentPdfContextByThread: new Map(),
    messages: [],
    projectId: "project-a",
    projectToken: projectAToken,
    request: async () => {
      events.push("backend");
      return emptyStream();
    },
    runId: runOne,
  });

  await new Promise((resolve) => setTimeout(resolve, 0));
  state = reduceChatSession(state, {
    type: "activeProjectChanged",
    projectId: "project-b",
    projectToken: projectBToken,
  });
  resolveThreadCreation("thread-project-a");
  await new Promise((resolve) => setTimeout(resolve, 0));

  assert.deepEqual(events, ["pending:h1", "create", "resolved:false"]);
  assert.equal(state.activeProjectId, "project-b");
  assert.deepEqual(state.messagesByThread, {});
});

test("stream provider first submit does not expose a thread resolved after project switch", async () => {
  const events: string[] = [];
  let resolveThreadCreation: (threadId: string) => void = () => undefined;
  let mutationCurrent = true;

  startSubmitTestMutation({
    context,
    createThread: async () => {
      events.push("create");
      return new Promise<ChatThread>((resolve) => {
        resolveThreadCreation = (threadId) => resolve(threadFixture(threadId));
      });
    },
    dispatch: recordPendingMutationDispatch(events),
    isProjectCurrent: () => mutationCurrent,
    lastSentPdfContextByThread: new Map(),
    messages: [],
    request: async () => {
      events.push("backend");
      return emptyStream();
    },
    runId: runOne,
  });

  await new Promise((resolve) => setTimeout(resolve, 0));
  mutationCurrent = false;
  resolveThreadCreation("thread-project-a");
  await new Promise((resolve) => setTimeout(resolve, 0));

  assert.deepEqual(events, ["pending:h1", "create"]);
});

test("stream provider first submit ignores thread resolved after stop", async () => {
  const events: string[] = [];
  const controllerStore = controllerStoreFixture();
  let resolveThreadCreation: (threadId: string) => void = () => undefined;

  startSubmitTestMutation({
    controllerStore,
    context,
    createThread: async () => {
      events.push("create");
      return new Promise<ChatThread>((resolve) => {
        resolveThreadCreation = (threadId) => resolve(threadFixture(threadId));
      });
    },
    dispatch: recordPendingMutationDispatch(events),
    lastSentPdfContextByThread: new Map(),
    messages: [],
    request: async () => {
      events.push("backend");
      return emptyStream();
    },
    runId: runOne,
  });

  await new Promise((resolve) => setTimeout(resolve, 0));
  stopChatRunControllers(controllerStore, null);
  events.push("stop");
  resolveThreadCreation("thread-after-stop");
  await new Promise((resolve) => setTimeout(resolve, 0));

  assert.deepEqual(events, ["pending:h1", "create", "stop"]);
  assert.equal(controllerStore.pendingRunIds.size, 0);
  assert.equal(controllerStore.abortControllersByRunId.size, 0);
});

test("stream provider stop aborts first submit after controller binds before thread state commits", async () => {
  const events: string[] = [];
  const controllerStore = controllerStoreFixture();

  startSubmitTestMutation({
    controllerStore,
    context,
    createThread: () => {
      events.push("create");
      return threadFixture("thread-before-render");
    },
    dispatch: (action) => {
      if (action.type === "threadCreationStarted") {
        events.push(
          `pending:${action.messages.map((message) => message.id).join(",")}`,
        );
      }
      if (action.type === "threadCreationResolved") {
        stopChatRunControllers(controllerStore, action.threadId);
        events.push("stop");
        return false;
      }
    },
    lastSentPdfContextByThread: new Map(),
    messages: [],
    request: async () => {
      events.push("backend");
      return emptyStream();
    },
    runId: runOne,
  });

  await new Promise((resolve) => setTimeout(resolve, 0));

  assert.deepEqual(events, [
    "pending:h1",
    "create",
    "stop",
  ]);
  assert.equal(controllerStore.pendingRunIds.size, 0);
  assert.equal(controllerStore.abortControllersByRunId.size, 0);
});

test("stream provider ignores stale first-submit finalizer after a newer run starts", () => {
  const controllerStore = controllerStoreFixture();
  const nextHuman: Message = {
    id: "h2",
    role: "user",
    parts: [{ type: "text", text: "Next question" }],
  };
  const firstRegistration = registerChatRunController(controllerStore, runOne);
  let state = chatSessionReducer(initialChatSessionState, {
    type: "threadCreationStarted",
    runId: runOne,
    projectId: "project-1",
    projectToken: projectOneToken,
    messages: [human],
  });

  state = chatSessionReducer(state, {
    type: "runStopped",
    runId: runOne,
    threadId: null,
  });
  stopChatRunControllers(controllerStore, null);

  const secondRegistration = registerChatRunController(controllerStore, runTwo);
  state = chatSessionReducer(state, {
    type: "threadCreationStarted",
    runId: runTwo,
    projectId: "project-1",
    projectToken: projectOneToken,
    messages: [nextHuman],
  });

  const finalizerDispatched = runIfChatRunCurrent(firstRegistration, () => {
    state = chatSessionReducer(state, {
      type: "runFinished",
      runId: runOne,
      threadId: firstRegistration.getActiveThreadId(),
    });
  });
  firstRegistration.unregister();

  assert.equal(finalizerDispatched, false);
  assert.equal(state.pendingRunState, "creatingThread");
  assert.deepEqual(state.pendingMessages, [nextHuman]);
  assert.doesNotThrow(() => secondRegistration.assertCurrent());

  secondRegistration.unregister();
});

test("stream provider mutation restores previous messages on request failure", async () => {
  let appliedMessages: Message[] | undefined;
  const previousMessages = [human, assistant];
  let rejectRequest: (error: Error) => void = () => undefined;

  startRerunExistingThreadTestMutation({
    context,
    lastSentPdfContextByThread: new Map(),
    messages: previousMessages,
    request: () =>
      new Promise<ChatUiMessageStream>((_resolve, reject) => {
        rejectRequest = reject;
      }),
    runId: runOne,
    rollbackMessages: (_runId, _threadId, messages) => {
      appliedMessages = messages;
    },
    setMessages: (_runId, _threadId, messages) => {
      appliedMessages = messages;
    },
    threadId: "thread-1",
  });

  await new Promise((resolve) => setTimeout(resolve, 0));

  assert.deepEqual(appliedMessages, [human]);
  rejectRequest(new Error("request failed"));
  await new Promise((resolve) => setTimeout(resolve, 0));
  assert.equal(appliedMessages, previousMessages);
});

test("stream provider mutation updates PDF snapshot after backend request starts", async () => {
  const previousSnapshot: ChatPdfContextSnapshot = {
    currentPdfDocumentId: "doc-1",
    currentPdfName: "Old.pdf",
    currentPdfPage: null,
  };
  const lastSentPdfContextByThread = new Map<string, ChatPdfContextSnapshot>([
    ["thread-1", previousSnapshot],
  ]);
  let requestContext: ChatRunContext | undefined;

  startRerunExistingThreadTestMutation({
    context: {
      ...context,
      currentPdfDocumentId: "doc-2",
      currentPdfName: "New.pdf",
      currentPdfPage: null,
    },
    lastSentPdfContextByThread,
    messages: [human, assistant],
    request: async (nextContext) => {
      requestContext = nextContext;
      return emptyStream();
    },
    runId: runOne,
    rollbackMessages: () => undefined,
    setMessages: () => undefined,
    threadId: "thread-1",
  });

  await new Promise((resolve) => setTimeout(resolve, 0));

  assert.equal(requestContext?.currentPdfName, "New.pdf");
  assert.equal(requestContext?.currentPdfDocumentId, "doc-2");
  assert.deepEqual(lastSentPdfContextByThread.get("thread-1"), {
    currentPdfDocumentId: "doc-2",
    currentPdfName: "New.pdf",
    currentPdfPage: null,
  });
});

test("raw chat reducer ignores stale project async events after explicit project switch", () => {
  const prior: typeof initialChatSessionState = {
    ...initialChatSessionState,
    activeProjectId: "project-b",
    activeProjectToken: projectBToken,
    activeThreadId: "thread-b",
    messagesByThread: {
      "thread-b": [assistant],
    },
    runIdByThread: {
      "thread-b": runTwo,
    },
    runStateByThread: {
      "thread-b": "streaming",
    },
  };

  const staleActions: Parameters<typeof reduceChatSession>[1][] = [
    {
      type: "threadCreationResolved",
      projectId: "project-a",
      projectToken: projectAToken,
      runId: runOne,
      threadId: "thread-a",
      messages: [human],
    },
    {
      type: "runFinished",
      projectId: "project-a",
      projectToken: projectAToken,
      runId: runOne,
      threadId: "thread-a",
    },
    {
      type: "runFailed",
      projectId: "project-a",
      projectToken: projectAToken,
      runId: runOne,
      threadId: "thread-a",
      error: new Error("stale"),
    },
    {
      type: "runMessagesRolledBack",
      projectId: "project-a",
      projectToken: projectAToken,
      runId: runOne,
      threadId: "thread-a",
      next: [human],
    },
    {
      type: "runStopped",
      projectId: "project-a",
      projectToken: projectAToken,
      runId: runOne,
      threadId: "thread-a",
    },
  ];

  for (const action of staleActions) {
    assert.equal(reduceChatSession(prior, action), prior);
  }
});

test("raw chat reducer ignores stale same-project run events after a newer run owns the thread", () => {
  const nextHuman: Message = {
    id: "h2",
    role: "user",
    parts: [{ type: "text", text: "Next question" }],
  };
  const prior: typeof initialChatSessionState = {
    ...initialChatSessionState,
    activeProjectId: "project-1",
    activeProjectToken: projectOneToken,
    messagesByThread: {
      "thread-1": [nextHuman],
    },
    runIdByThread: {
      "thread-1": runTwo,
    },
    runStateByThread: {
      "thread-1": "streaming",
    },
  };

  const staleActions: Parameters<typeof reduceChatSession>[1][] = [
    {
      type: "runFinished",
      projectId: "project-1",
      projectToken: projectOneToken,
      runId: runOne,
      threadId: "thread-1",
    },
    {
      type: "runFailed",
      projectId: "project-1",
      projectToken: projectOneToken,
      runId: runOne,
      threadId: "thread-1",
      error: new Error("stale"),
    },
    {
      type: "runMessagesRolledBack",
      projectId: "project-1",
      projectToken: projectOneToken,
      runId: runOne,
      threadId: "thread-1",
      next: [human, assistant],
    },
    {
      type: "runStopped",
      projectId: "project-1",
      projectToken: projectOneToken,
      runId: runOne,
      threadId: "thread-1",
    },
  ];

  for (const action of staleActions) {
    assert.equal(reduceChatSession(prior, action), prior);
  }
});

test("raw chat reducer ignores old source events after same-project source token changes", () => {
  const nextSourceToken = {
    projectId: "project-1",
    revision: projectOneToken.revision + 1,
  };
  const prior: typeof initialChatSessionState = {
    ...initialChatSessionState,
    activeProjectId: "project-1",
    activeProjectToken: projectOneToken,
    messagesByThread: {
      "thread-1": [human],
    },
    runIdByThread: {
      "thread-1": runOne,
    },
    runStateByThread: {
      "thread-1": "streaming",
    },
  };

  const sourceChanged = reduceChatSession(prior, {
    type: "activeProjectChanged",
    projectId: "project-1",
    projectToken: nextSourceToken,
  });
  const staleChunk = reduceChatSession(sourceChanged, {
    type: "streamChunk",
    projectId: "project-1",
    projectToken: projectOneToken,
    runId: runOne,
    threadId: "thread-1",
    assistant,
  });

  assert.equal(sourceChanged.activeProjectId, "project-1");
  assert.equal(sourceChanged.activeProjectToken, nextSourceToken);
  assert.deepEqual(sourceChanged.messagesByThread, {});
  assert.equal(staleChunk, sourceChanged);
});

test("raw chat reducer rejects project transition ownership mismatches", () => {
  const prior: typeof initialChatSessionState = {
    ...initialChatSessionState,
    activeProjectId: "project-1",
    activeProjectToken: projectOneToken,
    messagesByThread: {
      "thread-1": [human],
    },
  };
  const mismatchedReset = reduceChatSession(prior, {
    type: "activeProjectChanged",
    projectId: "project-2",
    projectToken: projectOneToken,
  });

  assert.equal(mismatchedReset, prior);
});

test("raw chat reducer accepts empty reset without accepting empty-token data", () => {
  const prior: typeof initialChatSessionState = {
    ...initialChatSessionState,
    activeProjectId: "project-1",
    activeProjectToken: projectOneToken,
    activeThreadId: "thread-1",
    messagesByThread: {
      "thread-1": [human],
    },
    pendingMessages: [human],
    pendingProjectId: "project-1",
    pendingProjectToken: projectOneToken,
    pendingRunId: runOne,
    pendingRunState: "creatingThread",
  };
  const reset = reduceChatSession(prior, {
    type: "activeProjectChanged",
    projectId: "",
    projectToken: emptyProjectToken,
  });
  const loadedWithEmptyProject = reduceChatSession(reset, {
    type: "messagesLoaded",
    projectId: "",
    projectToken: emptyProjectToken,
    threadId: "thread-empty",
    messages: [human],
  });
  const pendingWithEmptyProject = reduceChatSession(reset, {
    type: "threadCreationStarted",
    projectId: "",
    projectToken: emptyProjectToken,
    runId: runTwo,
    messages: [human],
  });

  assert.equal(reset.activeProjectId, "");
  assert.deepEqual(reset.activeProjectToken, emptyProjectToken);
  assert.equal(reset.activeThreadId, null);
  assert.deepEqual(reset.messagesByThread, {});
  assert.deepEqual(reset.pendingMessages, []);
  assert.equal(reset.pendingProjectId, null);
  assert.equal(loadedWithEmptyProject, reset);
  assert.equal(pendingWithEmptyProject, reset);
});

test("raw chat reducer ignores stale thread creation resolution after explicit stop", () => {
  const prior: typeof initialChatSessionState = {
    ...initialChatSessionState,
    activeProjectId: "project-1",
    activeProjectToken: projectOneToken,
    pendingMessages: [],
    pendingProjectId: null,
    pendingProjectToken: null,
    pendingRunId: null,
    pendingRunState: "idle",
  };

  const staleResolved = reduceChatSession(prior, {
    type: "threadCreationResolved",
    projectId: "project-1",
    projectToken: projectOneToken,
    runId: runOne,
    threadId: "thread-stale",
    messages: [human],
  });

  assert.equal(staleResolved, prior);
});

test("stream session applies stream chunks owned by their source thread run", () => {
  const threadOneAssistant: Message = {
    id: "assistant-thread-1",
    role: "assistant",
    parts: [{ type: "text", text: "Thread one answer" }],
  };
  const threadTwoMessages: Message[] = [
    {
      id: "human-thread-2",
      role: "user",
      parts: [{ type: "text", text: "Thread two question" }],
    },
  ];

  const switched = chatSessionReducer(
    chatSessionReducer(
      chatSessionReducer(initialChatSessionState, {
        type: "runMessagesUpdated",
        runId: runOne,
        threadId: "thread-1",
        next: [human],
      }),
      {
        type: "activeThreadChanged",
        threadId: "thread-1",
      },
    ),
    {
      type: "activeThreadChanged",
      threadId: "thread-2",
    },
  );
  const loadedThreadTwo = chatSessionReducer(switched, {
    type: "messagesLoaded",
    threadId: "thread-2",
    messages: threadTwoMessages,
  });
  const withStaleChunk = chatSessionReducer(loadedThreadTwo, {
    type: "streamChunk",
    runId: runOne,
    threadId: "thread-1",
    assistant: threadOneAssistant,
  });

  assert.deepEqual(
    withStaleChunk.messagesByThread["thread-2"],
    threadTwoMessages,
  );
  assert.deepEqual(withStaleChunk.messagesByThread["thread-1"], [
    human,
    threadOneAssistant,
  ]);
});

test("stream session applies message loads only to their target thread", () => {
  const threadOneMessages = [human];
  const threadTwoMessages = [assistant];

  const loadedThreadOne = chatSessionReducer(initialChatSessionState, {
    type: "messagesLoaded",
    threadId: "thread-1",
    messages: threadOneMessages,
  });
  const loadedThreadTwo = chatSessionReducer(loadedThreadOne, {
    type: "messagesLoaded",
    threadId: "thread-2",
    messages: threadTwoMessages,
  });

  assert.deepEqual(
    loadedThreadTwo.messagesByThread["thread-1"],
    threadOneMessages,
  );
  assert.deepEqual(
    loadedThreadTwo.messagesByThread["thread-2"],
    threadTwoMessages,
  );
});

test("stream session moves first-submit provisional messages to the resolved thread", () => {
  const creating = chatSessionReducer(initialChatSessionState, {
    type: "threadCreationStarted",
    runId: runOne,
    projectId: "project-1",
    projectToken: projectOneToken,
    messages: [human],
  });

  assert.equal(creating.pendingProjectId, "project-1");
  assert.equal(creating.pendingRunState, "creatingThread");
  assert.deepEqual(creating.pendingMessages, [human]);

  const resolved = chatSessionReducer(creating, {
    type: "threadCreationResolved",
    runId: runOne,
    threadId: "thread-new",
    messages: [human],
  });

  assert.equal(resolved.pendingProjectId, null);
  assert.equal(resolved.pendingRunState, "idle");
  assert.equal(resolved.pendingRunId, null);
  assert.equal(resolved.runIdByThread["thread-new"], runOne);
  assert.deepEqual(resolved.pendingMessages, []);
  assert.deepEqual(resolved.messagesByThread["thread-new"], [human]);
});

test("stream session ignores stale thread creation resolution by run id", () => {
  const creating = chatSessionReducer(initialChatSessionState, {
    type: "threadCreationStarted",
    runId: runOne,
    projectId: "project-1",
    projectToken: projectOneToken,
    messages: [human],
  });
  const stopped = chatSessionReducer(creating, {
    type: "runStopped",
    runId: runOne,
    threadId: null,
  });
  const staleResolved = chatSessionReducer(stopped, {
    type: "threadCreationResolved",
    runId: runOne,
    threadId: "thread-stale",
    messages: [human],
  });

  assert.equal(staleResolved.pendingRunState, "idle");
  assert.equal(staleResolved.pendingRunId, null);
  assert.deepEqual(staleResolved.messagesByThread, {});
});

test("stream session ignores stale thread creation resolution after project switch", () => {
  const creatingOnProjectA = chatSessionReducer(initialChatSessionState, {
    type: "threadCreationStarted",
    runId: runOne,
    projectId: "project-a",
    projectToken: projectAToken,
    messages: [human],
  });
  const switchedToProjectB = chatSessionReducer(creatingOnProjectA, {
    type: "activeProjectChanged",
    projectId: "project-b",
  });
  const staleResolved = chatSessionReducer(switchedToProjectB, {
    type: "threadCreationResolved",
    runId: runOne,
    projectId: "project-a",
    projectToken: projectAToken,
    threadId: "thread-project-a",
    messages: [human],
  });

  assert.equal(staleResolved.activeProjectId, "project-b");
  assert.equal(staleResolved.pendingRunId, null);
  assert.deepEqual(staleResolved.messagesByThread, {});
  assert.equal(staleResolved.runIdByThread["thread-project-a"], undefined);
});

test("stream session ignores stale thread creation cancellation by run id", () => {
  const creating = chatSessionReducer(initialChatSessionState, {
    type: "threadCreationStarted",
    runId: runTwo,
    projectId: "project-1",
    projectToken: projectOneToken,
    messages: [human],
  });
  const staleCancelled = chatSessionReducer(creating, {
    type: "threadCreationCancelled",
    runId: runOne,
    projectId: "project-1",
    projectToken: projectOneToken,
  });

  assert.equal(staleCancelled.pendingRunId, runTwo);
  assert.equal(staleCancelled.pendingRunState, "creatingThread");
  assert.deepEqual(staleCancelled.pendingMessages, [human]);
});

test("stream session ignores stale stream chunks after a newer run owns the thread", () => {
  const nextHuman: Message = {
    id: "h2",
    role: "user",
    parts: [{ type: "text", text: "Next question" }],
  };
  const firstRun = chatSessionReducer(initialChatSessionState, {
    type: "runMessagesUpdated",
    runId: runOne,
    threadId: "thread-1",
    next: [human],
  });
  const secondRun = chatSessionReducer(firstRun, {
    type: "runMessagesUpdated",
    runId: runTwo,
    threadId: "thread-1",
    next: [nextHuman],
  });
  const staleChunk = chatSessionReducer(secondRun, {
    type: "streamChunk",
    runId: runOne,
    threadId: "thread-1",
    assistant,
  });

  assert.deepEqual(staleChunk.messagesByThread["thread-1"], [nextHuman]);
});

test("stream session ignores stale stream completion after a newer run starts", () => {
  const firstRun = chatSessionReducer(initialChatSessionState, {
    type: "runMessagesUpdated",
    runId: runOne,
    threadId: "thread-1",
    next: [human],
  });
  const firstStreaming = chatSessionReducer(firstRun, {
    type: "runStreaming",
    runId: runOne,
    threadId: "thread-1",
  });
  const secondRun = chatSessionReducer(firstStreaming, {
    type: "runMessagesUpdated",
    runId: runTwo,
    threadId: "thread-1",
    next: [human, assistant],
  });
  const staleFinished = chatSessionReducer(secondRun, {
    type: "runFinished",
    runId: runOne,
    threadId: "thread-1",
  });

  assert.equal(staleFinished.runIdByThread["thread-1"], runTwo);
  assert.equal(staleFinished.runStateByThread["thread-1"], "streaming");
});

test("stream session ignores stale failure and rollback after newer run starts", () => {
  const nextHuman: Message = {
    id: "h2",
    role: "user",
    parts: [{ type: "text", text: "Next question" }],
  };
  const firstRun = chatSessionReducer(initialChatSessionState, {
    type: "runMessagesUpdated",
    runId: runOne,
    threadId: "thread-1",
    next: [human],
  });
  const secondRun = chatSessionReducer(firstRun, {
    type: "runMessagesUpdated",
    runId: runTwo,
    threadId: "thread-1",
    next: [nextHuman],
  });
  const staleFailure = chatSessionReducer(secondRun, {
    type: "runFailed",
    runId: runOne,
    threadId: "thread-1",
    error: new Error("stale"),
  });
  const staleRollback = chatSessionReducer(staleFailure, {
    type: "runMessagesRolledBack",
    runId: runOne,
    threadId: "thread-1",
    next: [human, assistant],
  });

  assert.equal(staleRollback.runIdByThread["thread-1"], runTwo);
  assert.equal(staleRollback.errorByThread["thread-1"], undefined);
  assert.deepEqual(staleRollback.messagesByThread["thread-1"], [nextHuman]);
});

test("stream session clears superseded first-submit pending state before returning to project", () => {
  const creatingOnProjectA = chatSessionReducer(initialChatSessionState, {
    type: "threadCreationStarted",
    runId: runOne,
    projectId: "project-a",
    projectToken: projectAToken,
    messages: [human],
  });

  assert.deepEqual(visibleMessages(creatingOnProjectA, "project-a", null), [
    human,
  ]);
  assert.equal(
    visibleRunState(creatingOnProjectA, "project-a", null),
    "creatingThread",
  );

  const switchedToProjectB = chatSessionReducer(creatingOnProjectA, {
    type: "activeProjectChanged",
    projectId: "project-b",
  });
  const staleCreationCancelled = chatSessionReducer(switchedToProjectB, {
    type: "threadCreationCancelled",
    runId: runOne,
    projectId: "project-a",
    projectToken: projectAToken,
  });
  const staleRunFinished = chatSessionReducer(staleCreationCancelled, {
    type: "runFinished",
    runId: runOne,
    threadId: null,
  });
  const returnedToProjectA = chatSessionReducer(staleRunFinished, {
    type: "activeProjectChanged",
    projectId: "project-a",
  });

  assert.deepEqual(visibleMessages(returnedToProjectA, "project-a", null), []);
  assert.equal(visibleRunState(returnedToProjectA, "project-a", null), "idle");
  assert.equal(returnedToProjectA.activeThreadId, null);
  assert.equal(returnedToProjectA.pendingProjectId, null);
  assert.equal(returnedToProjectA.pendingProjectToken, null);
  assert.equal(returnedToProjectA.pendingRunId, null);
  assert.deepEqual(returnedToProjectA.pendingMessages, []);
  assert.equal(returnedToProjectA.pendingRunState, "idle");
  assert.deepEqual(returnedToProjectA.messagesByThread, {});
});

test("stream session clears thread run state on active project change", () => {
  const threadRun = chatSessionReducer(
    chatSessionReducer(initialChatSessionState, {
      type: "messagesLoaded",
      threadId: "thread-1",
      messages: [human],
    }),
    {
      type: "runMessagesUpdated",
      runId: runOne,
      threadId: "thread-1",
      next: [human],
    },
  );
  const streaming = chatSessionReducer(threadRun, {
    type: "runStarted",
    runId: runOne,
    threadId: "thread-1",
    runState: "streaming",
  });
  const switchedProject = chatSessionReducer(streaming, {
    type: "activeProjectChanged",
    projectId: "project-2",
  });

  assert.equal(switchedProject.activeThreadId, null);
  assert.deepEqual(switchedProject.messagesByThread, {});
  assert.deepEqual(switchedProject.errorByThread, {});
  assert.deepEqual(switchedProject.runIdByThread, {});
  assert.deepEqual(switchedProject.runStateByThread, {});
  assert.equal(switchedProject.pendingRunState, "idle");
});

test("stream session keeps concurrent run state owned by thread", () => {
  const threadOneRun = chatSessionReducer(initialChatSessionState, {
    type: "runMessagesUpdated",
    runId: runOne,
    threadId: "thread-1",
    next: [human],
  });
  const threadOneStreaming = chatSessionReducer(threadOneRun, {
    type: "runStarted",
    runId: runOne,
    threadId: "thread-1",
    runState: "streaming",
  });
  const switchedToThreadTwo = chatSessionReducer(threadOneStreaming, {
    type: "activeThreadChanged",
    threadId: "thread-2",
  });
  const threadTwoRun = chatSessionReducer(switchedToThreadTwo, {
    type: "runMessagesUpdated",
    runId: runTwo,
    threadId: "thread-2",
    next: [human],
  });
  const bothStreaming = chatSessionReducer(threadTwoRun, {
    type: "runStarted",
    runId: runTwo,
    threadId: "thread-2",
    runState: "streaming",
  });
  const stoppedThreadOne = chatSessionReducer(bothStreaming, {
    type: "runStopped",
    runId: runOne,
    threadId: "thread-1",
  });

  assert.equal(stoppedThreadOne.runStateByThread["thread-1"], "idle");
  assert.equal(stoppedThreadOne.runStateByThread["thread-2"], "streaming");
  assert.equal(stoppedThreadOne.runIdByThread["thread-1"], undefined);
  assert.equal(stoppedThreadOne.runIdByThread["thread-2"], runTwo);
});

test("stream session preserves pending first-submit during concurrent thread run", () => {
  const creatingFirstSubmit = chatSessionReducer(initialChatSessionState, {
    type: "threadCreationStarted",
    runId: runOne,
    projectId: "project-1",
    projectToken: projectOneToken,
    messages: [human],
  });
  const switchedToExistingThread = chatSessionReducer(creatingFirstSubmit, {
    type: "activeThreadChanged",
    threadId: "thread-1",
  });
  const threadRun = chatSessionReducer(switchedToExistingThread, {
    type: "runMessagesUpdated",
    runId: runTwo,
    threadId: "thread-1",
    next: [human],
  });
  const threadStreaming = chatSessionReducer(threadRun, {
    type: "runStarted",
    runId: runTwo,
    threadId: "thread-1",
    runState: "streaming",
  });
  const threadStopped = chatSessionReducer(threadStreaming, {
    type: "runStopped",
    runId: runTwo,
    threadId: "thread-1",
  });

  assert.equal(threadStopped.pendingRunId, runOne);
  assert.equal(threadStopped.pendingProjectId, "project-1");
  assert.equal(threadStopped.pendingRunState, "creatingThread");
  assert.deepEqual(threadStopped.pendingMessages, [human]);
  assert.equal(threadStopped.runIdByThread["thread-1"], undefined);
  assert.equal(threadStopped.runStateByThread["thread-1"], "idle");
});

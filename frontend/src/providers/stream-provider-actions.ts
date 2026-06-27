import {
  createProjectChatThreadForApi,
  editChatMessage,
  readChatSse,
  rerunChatMessage,
  streamChatRun,
  type ChatUiMessageStream,
} from "@/lib/chat-api";
import { createDocumentChatAnchor as createDocumentChatAnchorForApi } from "@/lib/backend-api";
import type { ChatRunContext } from "@/lib/chat-scope";
import {
  buildChatRunContextWithPdfDelta,
  type ChatPdfContextSnapshot,
} from "@/lib/chat-pdf-context-delta";
import type { ChatThread, Message } from "@/lib/chat-types";
import {
  contentToString,
  removeMessageAndFollowing,
  replaceHumanMessageAndRemoveFollowing,
} from "@/lib/chat-stream-state";
import { logApiError } from "@/lib/frontend-logger";
import { toast } from "sonner";
import type { ChatSessionAction } from "./chat-session-state";
import type { SubmitOptions } from "./stream-contracts";
import {
  projectTokenOwnsProject,
  type ProjectOwnershipToken,
} from "./project-transition";

type ChatSessionDispatch = (action: ChatSessionAction) => boolean | void;

export type ChatRunOwnership = {
  assertCurrent: () => void;
  bindThread: (threadId: string) => void;
};

export type ChatRunControllerStore = {
  abortControllersByRunId: Map<string, AbortController>;
  pendingRunIds: Set<string>;
  runIdsByThread: Map<string, string>;
};

export type ChatRunControllerRegistration = ChatRunOwnership & {
  controller: AbortController;
  getActiveThreadId: () => string | null;
  runId: string;
  unregister: () => void;
};

export type ChatMutationBackend = {
  createDocumentChatAnchor: typeof createDocumentChatAnchorForApi;
  createProjectChatThread: typeof createProjectChatThreadForApi;
  editChatMessage: typeof editChatMessage;
  rerunChatMessage: typeof rerunChatMessage;
  streamChatRun: typeof streamChatRun;
};

export type ChatMutationRunnerDeps = {
  api?: Partial<ChatMutationBackend>;
  apiUrl: string;
  controllerStore: ChatRunControllerStore;
  dispatch: ChatSessionDispatch;
  isProjectCurrent: (projectToken: ProjectOwnershipToken) => boolean;
  lastSentPdfContextByThread: Map<string, ChatPdfContextSnapshot>;
  loadThreads: () => Promise<ChatThread[]>;
  markThreadMessagesPreloaded: (threadId: string) => void;
  refreshBackendDocumentChatAnchors: (
    documentId: string,
    options?: { isCurrent?: () => boolean },
  ) => Promise<void> | void;
  selectThread: (threadId: string) => void;
  upsertThreadAtTop: (
    thread: ChatThread,
    projectToken?: ProjectOwnershipToken,
  ) => void;
};

type CommonChatMutationCommand = {
  context: ChatRunContext;
  messages: Message[];
  projectId: string;
  projectToken: ProjectOwnershipToken;
  runId: string;
};

export type SubmitChatMutationCommand = CommonChatMutationCommand & {
  humanMessage: Message;
  optimisticValues?: SubmitOptions["optimisticValues"];
  threadId: string | null;
  type: "submit";
};

export type RerunChatMutationCommand = CommonChatMutationCommand & {
  assistantMessageId: string;
  threadId: string;
  type: "rerun";
};

export type EditChatMutationCommand = CommonChatMutationCommand & {
  humanMessageId: string;
  message: string;
  threadId: string;
  type: "edit";
};

type ChatMutationCommand =
  | SubmitChatMutationCommand
  | RerunChatMutationCommand
  | EditChatMutationCommand;

type ResolvedMutationThread =
  | { kind: "createdThread"; thread: ChatThread; threadId: string }
  | { kind: "existingThread"; threadId: string };

const defaultChatMutationBackend: ChatMutationBackend = {
  createDocumentChatAnchor: createDocumentChatAnchorForApi,
  createProjectChatThread: createProjectChatThreadForApi,
  editChatMessage,
  rerunChatMessage,
  streamChatRun,
};

function createAbortError(message: string): Error {
  const error = new Error(message);
  error.name = "AbortError";
  return error;
}

function removeControllerFromThreads(
  store: ChatRunControllerStore,
  runId: string,
): void {
  for (const [registeredThreadId, registeredRunId] of store.runIdsByThread) {
    if (registeredRunId === runId) {
      store.runIdsByThread.delete(registeredThreadId);
    }
  }
}

function abortRegisteredController(
  store: ChatRunControllerStore,
  runId: string,
): void {
  const controller = store.abortControllersByRunId.get(runId);
  if (!controller) return;
  controller.abort();
  store.abortControllersByRunId.delete(runId);
  store.pendingRunIds.delete(runId);
  removeControllerFromThreads(store, runId);
}

export function stopChatRunControllers(
  store: ChatRunControllerStore,
  targetThreadId: string | null,
): void {
  if (targetThreadId) {
    const runId = store.runIdsByThread.get(targetThreadId);
    if (runId) {
      abortRegisteredController(store, runId);
    }
    return;
  }

  for (const runId of Array.from(store.pendingRunIds)) {
    abortRegisteredController(store, runId);
  }
}

export function commitChatRunControllerThread(
  store: ChatRunControllerStore,
  threadId: string,
): void {
  const runId = store.runIdsByThread.get(threadId);
  if (runId) {
    store.pendingRunIds.delete(runId);
  }
}

export function registerChatRunController(
  store: ChatRunControllerStore,
  runId: string,
  targetThreadId?: string,
): ChatRunControllerRegistration {
  const controller = new AbortController();
  let activeThreadId: string | null = targetThreadId ?? null;
  let registeredThreadId: string | null = activeThreadId;

  store.abortControllersByRunId.set(runId, controller);
  if (registeredThreadId) {
    store.runIdsByThread.set(registeredThreadId, runId);
  } else {
    store.pendingRunIds.add(runId);
  }

  const assertCurrent = () => {
    if (controller.signal.aborted) {
      throw createAbortError("Chat run was aborted.");
    }
    if (store.abortControllersByRunId.get(runId) !== controller) {
      throw createAbortError("Chat run was superseded.");
    }
    if (
      registeredThreadId &&
      store.runIdsByThread.get(registeredThreadId) !== runId
    ) {
      throw createAbortError("Chat run was superseded.");
    }
  };

  const bindThread = (nextThreadId: string) => {
    assertCurrent();
    activeThreadId = nextThreadId;
    if (
      registeredThreadId &&
      registeredThreadId !== nextThreadId &&
      store.runIdsByThread.get(registeredThreadId) === runId
    ) {
      store.runIdsByThread.delete(registeredThreadId);
    }
    registeredThreadId = nextThreadId;
    store.runIdsByThread.set(nextThreadId, runId);
  };

  return {
    assertCurrent,
    bindThread,
    controller,
    getActiveThreadId: () => activeThreadId,
    runId,
    unregister: () => {
      store.abortControllersByRunId.delete(runId);
      store.pendingRunIds.delete(runId);
      if (
        registeredThreadId &&
        store.runIdsByThread.get(registeredThreadId) === runId
      ) {
        store.runIdsByThread.delete(registeredThreadId);
      }
    },
  };
}

export function runIfChatRunCurrent(
  registration: Pick<ChatRunControllerRegistration, "assertCurrent">,
  sideEffect: () => void,
): boolean {
  try {
    registration.assertCurrent();
  } catch (error) {
    if (error instanceof Error && error.name === "AbortError") {
      return false;
    }
    throw error;
  }
  sideEffect();
  return true;
}

function createSupersededMutationAbortError(): Error {
  return createAbortError("Chat mutation was superseded.");
}

function assertSignalActive(signal: AbortSignal): void {
  if (signal.aborted) {
    throw createSupersededMutationAbortError();
  }
}

function assertSubmitProjectCurrent(
  deps: ChatMutationRunnerDeps,
  command: ChatMutationCommand,
): void {
  if (
    command.type === "submit" &&
    !deps.isProjectCurrent(command.projectToken)
  ) {
    throw createSupersededMutationAbortError();
  }
}

function assertMutationActive(
  deps: ChatMutationRunnerDeps,
  registration: ChatRunControllerRegistration,
  command: ChatMutationCommand,
): void {
  assertSignalActive(registration.controller.signal);
  registration.assertCurrent();
  assertSubmitProjectCurrent(deps, command);
}

function assertMutationAccepted(accepted: boolean): void {
  if (!accepted) {
    throw createSupersededMutationAbortError();
  }
}

function mutationCommandOwnsProject(command: ChatMutationCommand): boolean {
  return (
    Boolean(command.projectId) &&
    projectTokenOwnsProject(command.projectToken, command.projectId)
  );
}

function nextMessagesForCommand(command: ChatMutationCommand): Message[] {
  switch (command.type) {
    case "submit":
      return command.optimisticValues
        ? command.optimisticValues({ messages: command.messages }).messages
        : [...command.messages, command.humanMessage];
    case "rerun":
      return removeMessageAndFollowing(
        command.messages,
        command.assistantMessageId,
      );
    case "edit":
      return replaceHumanMessageAndRemoveFollowing(
        command.messages,
        command.humanMessageId,
        command.message,
      );
  }
}

function prepareMutationTarget(
  deps: ChatMutationRunnerDeps,
  command: ChatMutationCommand,
  messages: Message[],
): boolean {
  if (command.type === "submit" && !command.threadId) {
    const accepted = deps.dispatch({
      type: "threadCreationStarted",
      projectId: command.projectId,
      projectToken: command.projectToken,
      runId: command.runId,
      messages,
    });
    return accepted !== false;
  }
  return true;
}

function existingThreadIdForCommand(
  command: ChatMutationCommand,
): string | null {
  if (command.type === "submit") {
    return command.threadId;
  }
  return command.threadId;
}

async function resolveMutationThread(
  deps: ChatMutationRunnerDeps,
  api: ChatMutationBackend,
  command: ChatMutationCommand,
  signal: AbortSignal,
): Promise<ResolvedMutationThread> {
  const existingThreadId = existingThreadIdForCommand(command);
  if (existingThreadId) {
    return { kind: "existingThread", threadId: existingThreadId };
  }

  if (command.type !== "submit") {
    throw new Error("Cannot run chat mutation without a target thread.");
  }

  assertSignalActive(signal);
  const thread = await api.createProjectChatThread(
    deps.apiUrl,
    command.projectId,
    contentToString(command.humanMessage),
    signal,
  );
  assertSignalActive(signal);
  return { kind: "createdThread", thread, threadId: thread.id };
}

function bindOptimisticMessages(
  deps: ChatMutationRunnerDeps,
  command: ChatMutationCommand,
  resolvedThread: ResolvedMutationThread,
  messages: Message[],
): boolean {
  if (resolvedThread.kind === "createdThread") {
    const accepted = deps.dispatch({
      type: "threadCreationResolved",
      projectId: command.projectId,
      projectToken: command.projectToken,
      runId: command.runId,
      threadId: resolvedThread.threadId,
      messages,
    });
    return accepted !== false;
  }

  const accepted = deps.dispatch({
    type: "runMessagesUpdated",
    projectId: command.projectId,
    projectToken: command.projectToken,
    runId: command.runId,
    threadId: resolvedThread.threadId,
    next: messages,
  });
  return accepted !== false;
}

function exposeCreatedThread(
  deps: ChatMutationRunnerDeps,
  command: ChatMutationCommand,
  resolvedThread: ResolvedMutationThread,
): void {
  if (command.type !== "submit" || resolvedThread.kind !== "createdThread") {
    return;
  }
  deps.upsertThreadAtTop(resolvedThread.thread, command.projectToken);
  deps.markThreadMessagesPreloaded(resolvedThread.threadId);
  deps.selectThread(resolvedThread.threadId);
}

async function requestStreamForCommand(
  deps: ChatMutationRunnerDeps,
  api: ChatMutationBackend,
  command: ChatMutationCommand,
  context: ChatRunContext,
  threadId: string,
  signal: AbortSignal,
): Promise<ChatUiMessageStream> {
  switch (command.type) {
    case "submit":
      return api.streamChatRun(
        deps.apiUrl,
        threadId,
        contentToString(command.humanMessage),
        context,
        command.humanMessage.id,
        signal,
      );
    case "rerun":
      return api.rerunChatMessage(
        deps.apiUrl,
        threadId,
        command.assistantMessageId,
        context,
        signal,
      );
    case "edit":
      return api.editChatMessage(
        deps.apiUrl,
        threadId,
        command.humanMessageId,
        command.message,
        context,
        signal,
      );
  }
}

async function startRequest(
  deps: ChatMutationRunnerDeps,
  api: ChatMutationBackend,
  command: ChatMutationCommand,
  threadId: string,
  signal: AbortSignal,
): Promise<{
  nextSnapshot: ChatPdfContextSnapshot;
  source: ChatUiMessageStream;
}> {
  deps.dispatch({
    type: "runStreaming",
    projectId: command.projectId,
    projectToken: command.projectToken,
    runId: command.runId,
    threadId,
  });
  const pdfDelta = buildChatRunContextWithPdfDelta(
    command.context,
    deps.lastSentPdfContextByThread.get(threadId),
  );
  const source = await requestStreamForCommand(
    deps,
    api,
    command,
    pdfDelta.context,
    threadId,
    signal,
  );
  return { nextSnapshot: pdfDelta.nextSnapshot, source };
}

function createSubmitChatAnchor(
  deps: ChatMutationRunnerDeps,
  api: ChatMutationBackend,
  command: ChatMutationCommand,
  threadId: string,
): void {
  if (command.type !== "submit") {
    return;
  }

  const selection = command.context.selection;
  if (!selection || !command.humanMessage.id) {
    return;
  }

  const isCurrent = () => deps.isProjectCurrent(command.projectToken);

  api
    .createDocumentChatAnchor(deps.apiUrl, selection.document_id, {
      thread_id: threadId,
      message_id: command.humanMessage.id,
      selected_text: selection.text,
      pages: selection.pages,
      source_offsets: selection.source_offsets ?? null,
      sentence_indices: selection.sentence_indices ?? null,
    })
    .then(() =>
      deps.refreshBackendDocumentChatAnchors(selection.document_id, {
        isCurrent,
      }),
    )
    .catch((error) => {
      if (!isCurrent()) {
        return;
      }
      logApiError("Failed to create chat anchor", error);
      const message =
        error instanceof Error
          ? error.message
          : "Unable to create chat anchor.";
      toast.warning("Chat anchor was not saved", {
        description: message,
      });
    });
}

function rollbackFailedMutation(
  deps: ChatMutationRunnerDeps,
  command: ChatMutationCommand,
  threadId: string | null,
  previousMessages: Message[],
): void {
  if (command.type === "submit" || !threadId) {
    return;
  }

  deps.dispatch({
    type: "runMessagesRolledBack",
    projectId: command.projectId,
    projectToken: command.projectToken,
    runId: command.runId,
    threadId,
    next: previousMessages,
  });
}

async function consumeStreamResponse(
  deps: ChatMutationRunnerDeps,
  command: ChatMutationCommand,
  activeThreadId: string,
  source: ChatUiMessageStream,
  assertRunCurrent: () => void,
): Promise<void> {
  try {
    for await (const assistant of readChatSse(source)) {
      assertRunCurrent();
      if (assistant.parts.length === 0) {
        continue;
      }
      deps.dispatch({
        type: "streamChunk",
        projectId: command.projectId,
        projectToken: command.projectToken,
        runId: command.runId,
        threadId: activeThreadId,
        assistant,
      });
    }
  } finally {
    assertRunCurrent();
    void deps.loadThreads().catch((error) => {
      logApiError("Failed to refresh threads", error);
    });
  }
}

async function prepareAndStartMutation(
  deps: ChatMutationRunnerDeps,
  api: ChatMutationBackend,
  command: ChatMutationCommand,
  registration: ChatRunControllerRegistration,
  nextMessages: Message[],
): Promise<{ source: ChatUiMessageStream; threadId: string }> {
  assertMutationActive(deps, registration, command);
  const resolvedThread = await resolveMutationThread(
    deps,
    api,
    command,
    registration.controller.signal,
  );
  assertMutationActive(deps, registration, command);
  registration.bindThread(resolvedThread.threadId);
  assertMutationActive(deps, registration, command);
  assertMutationAccepted(
    bindOptimisticMessages(deps, command, resolvedThread, nextMessages),
  );
  assertMutationActive(deps, registration, command);
  exposeCreatedThread(deps, command, resolvedThread);
  assertMutationActive(deps, registration, command);
  const { nextSnapshot, source } = await startRequest(
    deps,
    api,
    command,
    resolvedThread.threadId,
    registration.controller.signal,
  );
  assertMutationActive(deps, registration, command);
  deps.lastSentPdfContextByThread.set(resolvedThread.threadId, nextSnapshot);
  createSubmitChatAnchor(deps, api, command, resolvedThread.threadId);
  return { source, threadId: resolvedThread.threadId };
}

function runChatMutationCommand(
  deps: ChatMutationRunnerDeps,
  api: ChatMutationBackend,
  command: ChatMutationCommand,
): void {
  if (!mutationCommandOwnsProject(command)) {
    return;
  }

  const previousMessages = command.messages;
  const nextMessages = nextMessagesForCommand(command);
  let resolvedThreadId: string | null = null;

  if (!prepareMutationTarget(deps, command, nextMessages)) {
    return;
  }

  const registration = registerChatRunController(
    deps.controllerStore,
    command.runId,
    existingThreadIdForCommand(command) ?? undefined,
  );

  void prepareAndStartMutation(deps, api, command, registration, nextMessages)
    .then(({ source, threadId }) => {
      resolvedThreadId = threadId;
      registration.assertCurrent();
      registration.bindThread(threadId);
      registration.assertCurrent();
      deps.dispatch({
        type: "runStarted",
        projectId: command.projectId,
        projectToken: command.projectToken,
        runId: command.runId,
        threadId,
        runState: "streaming",
      });
      return consumeStreamResponse(
        deps,
        command,
        threadId,
        source,
        registration.assertCurrent,
      );
    })
    .catch((error) => {
      if ((error as Error).name === "AbortError") return;
      runIfChatRunCurrent(registration, () => {
        const nextError =
          error instanceof Error ? error : new Error(String(error));
        logApiError("Chat request failed", error);
        rollbackFailedMutation(
          deps,
          command,
          resolvedThreadId ?? registration.getActiveThreadId(),
          previousMessages,
        );
        deps.dispatch({
          type: "runFailed",
          projectId: command.projectId,
          projectToken: command.projectToken,
          runId: command.runId,
          threadId: registration.getActiveThreadId(),
          error: nextError,
        });
        toast.error("Chat request failed", {
          description: nextError.message,
        });
      });
    })
    .finally(() => {
      try {
        runIfChatRunCurrent(registration, () => {
          deps.dispatch({
            type: "runFinished",
            projectId: command.projectId,
            projectToken: command.projectToken,
            runId: command.runId,
            threadId: registration.getActiveThreadId(),
          });
        });
      } finally {
        registration.unregister();
      }
    });
}

export function createChatMutationRunner(deps: ChatMutationRunnerDeps) {
  const api: ChatMutationBackend = {
    ...defaultChatMutationBackend,
    ...deps.api,
  };

  return {
    submit(command: Omit<SubmitChatMutationCommand, "type">): void {
      if (!contentToString(command.humanMessage).trim()) {
        return;
      }
      runChatMutationCommand(deps, api, { ...command, type: "submit" });
    },
    rerun(command: Omit<RerunChatMutationCommand, "type">): void {
      runChatMutationCommand(deps, api, { ...command, type: "rerun" });
    },
    edit(command: Omit<EditChatMutationCommand, "type">): void {
      const message = command.message.trim();
      if (!message) {
        return;
      }
      runChatMutationCommand(deps, api, {
        ...command,
        message,
        type: "edit",
      });
    },
  };
}

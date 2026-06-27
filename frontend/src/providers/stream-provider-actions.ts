import {
  createProjectChatThreadForApi,
  editChatMessage,
  readChatSse,
  rerunChatMessage,
  streamChatRun,
  type ChatUiMessageStream,
} from "@/lib/chat-api";
import {
  createDocumentChatAnchor as createDocumentChatAnchorForApi,
  type DocumentChatAnchorCreate,
} from "@/lib/backend-api";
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

type SubmitAnchorPlan = {
  documentId: string;
  payload: Omit<DocumentChatAnchorCreate, "thread_id">;
};

type ChatMutationRequestPlan =
  | { humanMessageId: string; kind: "submit"; message: string }
  | { assistantMessageId: string; kind: "rerun" }
  | { humanMessageId: string; kind: "edit"; message: string };

type ChatMutationRollbackPlan =
  | { kind: "none" }
  | { kind: "previousMessages" };

type CommonChatMutationPlan = {
  context: ChatRunContext;
  nextMessages: Message[];
  previousMessages: Message[];
  projectId: string;
  projectToken: ProjectOwnershipToken;
  request: ChatMutationRequestPlan;
  requireProjectCurrent: boolean;
  rollback: ChatMutationRollbackPlan;
  runId: string;
  submitAnchor: SubmitAnchorPlan | null;
};

type ChatMutationPlan = CommonChatMutationPlan &
  (
    | {
        optimisticAction: { kind: "threadCreationResolved" };
        target: { kind: "createThread"; title: string };
      }
    | {
        optimisticAction: { kind: "runMessagesUpdated" };
        target: { kind: "existingThread"; threadId: string };
      }
  );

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

function assertPlanProjectCurrent(
  deps: ChatMutationRunnerDeps,
  plan: ChatMutationPlan,
): void {
  if (plan.requireProjectCurrent && !deps.isProjectCurrent(plan.projectToken)) {
    throw createSupersededMutationAbortError();
  }
}

function assertMutationActive(
  deps: ChatMutationRunnerDeps,
  registration: ChatRunControllerRegistration,
  plan: ChatMutationPlan,
): void {
  assertSignalActive(registration.controller.signal);
  registration.assertCurrent();
  assertPlanProjectCurrent(deps, plan);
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

function buildChatMutationPlan(command: ChatMutationCommand): ChatMutationPlan {
  switch (command.type) {
    case "submit": {
      const message = contentToString(command.humanMessage);
      const nextMessages = command.optimisticValues
        ? command.optimisticValues({ messages: command.messages }).messages
        : [...command.messages, command.humanMessage];
      const selection = command.context.selection;
      const submitAnchor =
        selection && command.humanMessage.id
          ? {
              documentId: selection.document_id,
              payload: {
                message_id: command.humanMessage.id,
                pages: selection.pages,
                selected_text: selection.text,
                sentence_indices: selection.sentence_indices ?? null,
                source_offsets: selection.source_offsets ?? null,
              },
            }
          : null;
      const common = {
        context: command.context,
        nextMessages,
        previousMessages: command.messages,
        projectId: command.projectId,
        projectToken: command.projectToken,
        request: {
          humanMessageId: command.humanMessage.id,
          kind: "submit",
          message,
        },
        requireProjectCurrent: true,
        rollback: { kind: "none" },
        runId: command.runId,
        submitAnchor,
      } satisfies CommonChatMutationPlan;

      if (command.threadId) {
        return {
          ...common,
          optimisticAction: { kind: "runMessagesUpdated" },
          target: { kind: "existingThread", threadId: command.threadId },
        };
      }
      return {
        ...common,
        optimisticAction: { kind: "threadCreationResolved" },
        target: { kind: "createThread", title: message },
      };
    }
    case "rerun": {
      const nextMessages = removeMessageAndFollowing(
        command.messages,
        command.assistantMessageId,
      );
      return {
        context: command.context,
        nextMessages,
        optimisticAction: { kind: "runMessagesUpdated" },
        previousMessages: command.messages,
        projectId: command.projectId,
        projectToken: command.projectToken,
        request: {
          assistantMessageId: command.assistantMessageId,
          kind: "rerun",
        },
        requireProjectCurrent: false,
        rollback: { kind: "previousMessages" },
        runId: command.runId,
        submitAnchor: null,
        target: { kind: "existingThread", threadId: command.threadId },
      };
    }
    case "edit": {
      const nextMessages = replaceHumanMessageAndRemoveFollowing(
        command.messages,
        command.humanMessageId,
        command.message,
      );
      return {
        context: command.context,
        nextMessages,
        optimisticAction: { kind: "runMessagesUpdated" },
        previousMessages: command.messages,
        projectId: command.projectId,
        projectToken: command.projectToken,
        request: {
          humanMessageId: command.humanMessageId,
          kind: "edit",
          message: command.message,
        },
        requireProjectCurrent: false,
        rollback: { kind: "previousMessages" },
        runId: command.runId,
        submitAnchor: null,
        target: { kind: "existingThread", threadId: command.threadId },
      };
    }
  }
}

function bindOptimisticMessages(
  deps: ChatMutationRunnerDeps,
  plan: ChatMutationPlan,
  resolvedThread: ResolvedMutationThread,
): boolean {
  if (plan.optimisticAction.kind === "threadCreationResolved") {
    const accepted = deps.dispatch({
      type: "threadCreationResolved",
      projectId: plan.projectId,
      projectToken: plan.projectToken,
      runId: plan.runId,
      threadId: resolvedThread.threadId,
      messages: plan.nextMessages,
    });
    return accepted !== false;
  }

  const accepted = deps.dispatch({
    type: "runMessagesUpdated",
    projectId: plan.projectId,
    projectToken: plan.projectToken,
    runId: plan.runId,
    threadId: resolvedThread.threadId,
    next: plan.nextMessages,
  });
  return accepted !== false;
}

function exposeCreatedThread(
  deps: ChatMutationRunnerDeps,
  resolvedThread: ResolvedMutationThread,
  projectToken: ProjectOwnershipToken,
): void {
  if (resolvedThread.kind !== "createdThread") {
    return;
  }
  deps.upsertThreadAtTop(resolvedThread.thread, projectToken);
  deps.markThreadMessagesPreloaded(resolvedThread.threadId);
  deps.selectThread(resolvedThread.threadId);
}

async function requestStreamForPlan(
  deps: ChatMutationRunnerDeps,
  api: ChatMutationBackend,
  request: ChatMutationRequestPlan,
  context: ChatRunContext,
  threadId: string,
  signal: AbortSignal,
): Promise<ChatUiMessageStream> {
  switch (request.kind) {
    case "submit":
      return api.streamChatRun(
        deps.apiUrl,
        threadId,
        request.message,
        context,
        request.humanMessageId,
        signal,
      );
    case "rerun":
      return api.rerunChatMessage(
        deps.apiUrl,
        threadId,
        request.assistantMessageId,
        context,
        signal,
      );
    case "edit":
      return api.editChatMessage(
        deps.apiUrl,
        threadId,
        request.humanMessageId,
        request.message,
        context,
        signal,
      );
  }
}

function createPlannedSubmitChatAnchor(
  deps: ChatMutationRunnerDeps,
  api: ChatMutationBackend,
  plan: ChatMutationPlan,
  threadId: string,
): void {
  const submitAnchor = plan.submitAnchor;
  if (!submitAnchor) {
    return;
  }

  const isCurrent = () => deps.isProjectCurrent(plan.projectToken);
  const anchorPayload: DocumentChatAnchorCreate = {
    thread_id: threadId,
    ...submitAnchor.payload,
  };

  api
    .createDocumentChatAnchor(deps.apiUrl, submitAnchor.documentId, anchorPayload)
    .then(() =>
      deps.refreshBackendDocumentChatAnchors(submitAnchor.documentId, {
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

async function consumeStreamResponse(
  deps: ChatMutationRunnerDeps,
  plan: ChatMutationPlan,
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
        projectId: plan.projectId,
        projectToken: plan.projectToken,
        runId: plan.runId,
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

async function executeChatMutationPlan(
  deps: ChatMutationRunnerDeps,
  api: ChatMutationBackend,
  plan: ChatMutationPlan,
  registration: ChatRunControllerRegistration,
): Promise<{ source: ChatUiMessageStream; threadId: string }> {
  assertMutationActive(deps, registration, plan);
  let resolvedThread: ResolvedMutationThread;
  if (plan.target.kind === "existingThread") {
    resolvedThread = {
      kind: "existingThread",
      threadId: plan.target.threadId,
    };
  } else {
    assertSignalActive(registration.controller.signal);
    const thread = await api.createProjectChatThread(
      deps.apiUrl,
      plan.projectId,
      plan.target.title,
      registration.controller.signal,
    );
    assertSignalActive(registration.controller.signal);
    resolvedThread = { kind: "createdThread", thread, threadId: thread.id };
  }

  assertMutationActive(deps, registration, plan);
  registration.bindThread(resolvedThread.threadId);
  assertMutationActive(deps, registration, plan);
  assertMutationAccepted(bindOptimisticMessages(deps, plan, resolvedThread));
  assertMutationActive(deps, registration, plan);
  exposeCreatedThread(deps, resolvedThread, plan.projectToken);
  assertMutationActive(deps, registration, plan);
  deps.dispatch({
    type: "runStreaming",
    projectId: plan.projectId,
    projectToken: plan.projectToken,
    runId: plan.runId,
    threadId: resolvedThread.threadId,
  });
  const pdfDelta = buildChatRunContextWithPdfDelta(
    plan.context,
    deps.lastSentPdfContextByThread.get(resolvedThread.threadId),
  );
  const source = await requestStreamForPlan(
    deps,
    api,
    plan.request,
    pdfDelta.context,
    resolvedThread.threadId,
    registration.controller.signal,
  );
  assertMutationActive(deps, registration, plan);
  deps.lastSentPdfContextByThread.set(
    resolvedThread.threadId,
    pdfDelta.nextSnapshot,
  );
  createPlannedSubmitChatAnchor(deps, api, plan, resolvedThread.threadId);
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

  const plan = buildChatMutationPlan(command);
  let resolvedThreadId: string | null = null;

  if (plan.target.kind === "createThread") {
    const accepted = deps.dispatch({
      type: "threadCreationStarted",
      projectId: plan.projectId,
      projectToken: plan.projectToken,
      runId: plan.runId,
      messages: plan.nextMessages,
    });
    if (accepted === false) {
      return;
    }
  }

  const registration = registerChatRunController(
    deps.controllerStore,
    plan.runId,
    plan.target.kind === "existingThread" ? plan.target.threadId : undefined,
  );

  void executeChatMutationPlan(deps, api, plan, registration)
    .then(({ source, threadId }) => {
      resolvedThreadId = threadId;
      registration.assertCurrent();
      registration.bindThread(threadId);
      registration.assertCurrent();
      deps.dispatch({
        type: "runStarted",
        projectId: plan.projectId,
        projectToken: plan.projectToken,
        runId: plan.runId,
        threadId,
        runState: "streaming",
      });
      return consumeStreamResponse(
        deps,
        plan,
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
        const rollbackThreadId =
          resolvedThreadId ?? registration.getActiveThreadId();
        if (plan.rollback.kind === "previousMessages" && rollbackThreadId) {
          deps.dispatch({
            type: "runMessagesRolledBack",
            projectId: plan.projectId,
            projectToken: plan.projectToken,
            runId: plan.runId,
            threadId: rollbackThreadId,
            next: plan.previousMessages,
          });
        }
        deps.dispatch({
          type: "runFailed",
          projectId: plan.projectId,
          projectToken: plan.projectToken,
          runId: plan.runId,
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
            projectId: plan.projectId,
            projectToken: plan.projectToken,
            runId: plan.runId,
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

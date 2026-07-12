import type {
  ChatEditSelectionMutation,
  ChatUiMessageStream,
} from "@/lib/chat-api";
import { PRESERVE_CHAT_EDIT_SELECTION } from "@/lib/chat-api";
import type { ChatRunContext } from "@/lib/chat-scope";
import type { ChatThread, Message } from "@/lib/chat-types";
import {
  cloneThreadWorkspacePayload,
  type NewThreadWorkspaceHandoff,
  type ThreadWorkspacePayload,
} from "@/lib/thread-workspace-state";
import {
  applyStreamingAssistantSnapshot,
  appendSubmittedHumanMessage,
  chatMessageTail,
  contentToString,
  prepareSubmittedHumanMessage,
  type SubmittedHumanMessage,
} from "@/sections/chat/messages/chat-message-transforms";
import {
  settleChatStreamAttempt,
  toError,
  type ChatStreamOperation,
  type ChatStreamRequest,
} from "@/sections/chat/run/chat-stream-runner";
import {
  sameChatRunScope,
  type ChatRunHandle,
  type ChatRunScope,
  type StartChatRunOptions,
  type ThreadChatRunScope,
} from "@/sections/chat/run/chat-run-transport";
import type { ChatRunRegistryCommands } from "@/sections/chat/run/chat-run-registry-store";

type NoThreadChatRunScope = ChatRunScope & { threadId: null };

export type ChatActionAdmission =
  | Readonly<{ accepted: true }>
  | Readonly<{
      accepted: false;
      reason:
        | "active-run"
        | "empty-message"
        | "missing-project"
        | "no-thread"
        | "pending-operation"
        | "ineligible-retry";
    }>;

export type ChatActionFocusRequest = Readonly<Record<string, never>>;

export type ScopedChatActionError =
  | Readonly<{
      error: Error;
      kind: "error";
      scope: ChatRunScope;
    }>
  | Readonly<{
      error: Error;
      humanMessageId: string;
      kind: "interrupted";
      provisionalAssistantMessageId: string;
      scope: ThreadChatRunScope;
    }>;

export type InterruptedChatResponse = Extract<
  ScopedChatActionError,
  { kind: "interrupted" }
>;

export type ChatActionControllerSnapshot = Readonly<{
  draft: string;
  focusRequest: ChatActionFocusRequest | null;
  pendingForkScope: ThreadChatRunScope | null;
  pendingNewThreadScope: NoThreadChatRunScope | null;
  scopedError: ScopedChatActionError | null;
}>;

export const EMPTY_CHAT_ACTION_CONTROLLER_SNAPSHOT: ChatActionControllerSnapshot =
  Object.freeze({
    draft: "",
    focusRequest: null,
    pendingForkScope: null,
    pendingNewThreadScope: null,
    scopedError: null,
  });

export type ChatActionApiPort = Readonly<{
  createThread: (
    scope: NoThreadChatRunScope,
    input: { title: string; workspaceState?: ThreadWorkspacePayload },
  ) => Promise<ChatThread>;
  editMessage: (
    scope: ThreadChatRunScope,
    messageId: string,
    text: string,
    context: ChatRunContext,
    signal: AbortSignal,
    selectionMutation?: ChatEditSelectionMutation,
  ) => Promise<ChatUiMessageStream>;
  forkThread: (
    scope: ThreadChatRunScope,
    assistantMessageId: string,
  ) => Promise<ChatThread>;
  listMessages: (
    scope: ThreadChatRunScope,
    signal: AbortSignal,
  ) => Promise<Message[]>;
  rerunMessage: (
    scope: ThreadChatRunScope,
    messageId: string,
    context: ChatRunContext,
    signal: AbortSignal,
  ) => Promise<ChatUiMessageStream>;
  submitMessage: (
    scope: ThreadChatRunScope,
    text: string,
    context: ChatRunContext,
    messageId: string,
    signal: AbortSignal,
  ) => Promise<ChatUiMessageStream>;
}>;

export type ChatActionCachePort = Readonly<{
  cacheThread: (
    scope: Pick<ChatRunScope, "apiUrl" | "projectId">,
    thread: ChatThread,
  ) => void;
  cancelThreadMessages: (scope: ThreadChatRunScope) => void;
  getThreadMessages: (scope: ThreadChatRunScope) => Message[] | undefined;
  invalidateAnchors: (apiUrl: string, documentId: string) => void;
  invalidateThreadMessages: (scope: ThreadChatRunScope) => void;
  patchThreadMessages: (
    scope: ThreadChatRunScope,
    update: (messages: Message[]) => Message[],
  ) => void;
  refreshProjectThreads: (
    scope: Pick<ChatRunScope, "apiUrl" | "projectId">,
  ) => void;
  seedCreatedThread: (scope: NoThreadChatRunScope, thread: ChatThread) => void;
}>;

export type ChatActionControllerPorts = Readonly<{
  api: ChatActionApiPort;
  cache: ChatActionCachePort;
  captureWorkspaceHandoff: () => NewThreadWorkspaceHandoff | null;
  logError: (message: string, error: unknown) => void;
  registry: ChatRunRegistryCommands;
  requestThreadNavigation: (
    sourceScope: NoThreadChatRunScope,
    threadId: string,
  ) => void;
}>;

type PendingNewThreadSubmission = {
  context: ChatRunContext;
  createdThreadId: string | null;
  restorable: RestorableSubmission;
  scope: NoThreadChatRunScope;
  submitPlan: SubmittedHumanMessage;
  workspaceState: ThreadWorkspacePayload | null;
};

type PendingChatFork = Readonly<{
  assistantMessageId: string;
  scope: ThreadChatRunScope;
}>;

type RestorableSubmission = Readonly<{
  humanMessageId: string;
  revision: number;
  text: string;
}>;

const ACCEPTED: ChatActionAdmission = Object.freeze({ accepted: true });

function rejected(
  reason: Extract<ChatActionAdmission, { accepted: false }>["reason"],
): ChatActionAdmission {
  return { accepted: false, reason };
}

function workspaceStateForCreate(
  scope: NoThreadChatRunScope,
  handoff: NewThreadWorkspaceHandoff | null,
): ThreadWorkspacePayload | null {
  if (
    !handoff?.payload ||
    handoff.scope.apiUrl !== scope.apiUrl ||
    handoff.scope.projectId !== scope.projectId ||
    handoff.scope.threadId !== null
  ) {
    return null;
  }
  return cloneThreadWorkspacePayload(handoff.payload);
}

export function createChatActionController({
  initialScope,
  ports,
}: {
  initialScope: ChatRunScope;
  ports: ChatActionControllerPorts;
}) {
  let disposed = false;
  let routeScope = { ...initialScope };
  let draftRevision = 0;
  let restorableSubmission: RestorableSubmission | null = null;
  let pendingNewThread: PendingNewThreadSubmission | null = null;
  let pendingFork: PendingChatFork | null = null;
  let scopedError: ScopedChatActionError | null = null;
  let snapshot = EMPTY_CHAT_ACTION_CONTROLLER_SNAPSHOT;
  const listeners = new Set<() => void>();
  const ownedHandles = new Set<ChatRunHandle>();

  const publishOwnedState = (
    overrides: Partial<ChatActionControllerSnapshot> = {},
  ): void => {
    if (disposed) return;
    snapshot = Object.freeze({
      ...snapshot,
      ...overrides,
      pendingForkScope: pendingFork?.scope ?? null,
      pendingNewThreadScope: pendingNewThread?.scope ?? null,
      scopedError,
    });
    listeners.forEach((listener) => listener());
  };

  const removeMessagesAfterHuman = (
    scope: ThreadChatRunScope,
    humanMessageId: string,
    removeHuman: boolean,
  ): void => {
    if (ports.cache.getThreadMessages(scope) === undefined) return;
    ports.cache.patchThreadMessages(scope, (messages) => {
      const humanIndex = messages.findIndex(
        (message) => message.id === humanMessageId && message.role === "user",
      );
      return humanIndex < 0
        ? messages
        : messages.slice(0, humanIndex + (removeHuman ? 0 : 1));
    });
    ports.cache.invalidateThreadMessages(scope);
  };

  const startThreadRun = (
    scope: ThreadChatRunScope,
    options?: StartChatRunOptions,
    state?: Partial<ChatActionControllerSnapshot>,
  ): ChatRunHandle | null => {
    const handle = ports.registry.tryStartThreadRun(scope, options);
    if (!handle) return null;
    ports.cache.cancelThreadMessages(scope);
    ownedHandles.add(handle);
    scopedError = null;
    publishOwnedState(state);
    return handle;
  };

  const patchExistingThreadMessages = (
    scope: ThreadChatRunScope,
    update: (messages: Message[]) => Message[],
  ): void => {
    if (ports.cache.getThreadMessages(scope) !== undefined)
      ports.cache.patchThreadMessages(scope, update);
  };

  const removeProvisionalAssistant = (
    scope: ThreadChatRunScope,
    provisionalAssistantMessageId: string,
  ): void => {
    patchExistingThreadMessages(scope, (messages) =>
      messages.filter(
        (message) => message.id !== provisionalAssistantMessageId,
      ),
    );
  };

  const retireInterruption = (): void => {
    if (scopedError?.kind !== "interrupted") return;
    removeProvisionalAssistant(
      scopedError.scope,
      scopedError.provisionalAssistantMessageId,
    );
    scopedError = null;
  };

  const restoreDraft = (restorable: RestorableSubmission): void => {
    if (
      restorableSubmission !== restorable ||
      draftRevision !== restorable.revision
    ) {
      return;
    }
    restorableSubmission = null;
    publishOwnedState({ draft: restorable.text });
  };

  const resolveRestorableSubmission = (
    restorable: RestorableSubmission | undefined,
    canonical: Message[],
    routeIsCurrent: boolean,
  ): string | undefined => {
    if (!restorable || restorableSubmission !== restorable) return;
    restorableSubmission = null;
    if (
      !routeIsCurrent ||
      draftRevision !== restorable.revision ||
      canonical.some(
        (message) =>
          message.role === "user" && message.id === restorable.humanMessageId,
      )
    ) {
      return;
    }
    return restorable.text;
  };

  const runAndSettleStream = async (
    context: ChatRunContext,
    handle: ChatRunHandle,
    operation: ChatStreamOperation,
    request: ChatStreamRequest,
    restorable?: RestorableSubmission,
  ): Promise<void> => {
    const settlement = await settleChatStreamAttempt({
      context,
      handle,
      listMessages: (signal) => ports.api.listMessages(handle.scope, signal),
      operation,
      projectAssistant: (assistant) =>
        patchExistingThreadMessages(handle.scope, (messages) =>
          applyStreamingAssistantSnapshot(messages, assistant),
        ),
      request,
    });
    const releaseHandle = (): void => {
      ownedHandles.delete(handle);
      ports.registry.settleThreadRun(handle);
    };
    if (settlement.kind === "retired") {
      releaseHandle();
      if (restorableSubmission === restorable) restorableSubmission = null;
      return;
    }

    const routeIsCurrent = sameChatRunScope(handle.scope, routeScope);
    const canonical = "canonical" in settlement ? settlement.canonical : null;
    if (canonical && settlement.kind !== "interrupted") {
      patchExistingThreadMessages(handle.scope, () => canonical);
    }
    if (settlement.kind === "completed") {
      if (restorableSubmission === restorable) restorableSubmission = null;
      if (!canonical) ports.cache.invalidateThreadMessages(handle.scope);
      ports.cache.refreshProjectThreads(handle.scope);
      releaseHandle();
      return;
    }

    let restoredDraft: string | undefined;
    if (settlement.kind === "interrupted") {
      if (restorableSubmission === restorable) restorableSubmission = null;
      if (!routeIsCurrent) {
        if (canonical) {
          patchExistingThreadMessages(handle.scope, () => canonical);
        } else {
          removeProvisionalAssistant(
            handle.scope,
            settlement.provisionalAssistantMessageId,
          );
          ports.cache.invalidateThreadMessages(handle.scope);
        }
      }
    } else if (canonical) {
      restoredDraft = resolveRestorableSubmission(
        restorable,
        canonical,
        routeIsCurrent,
      );
    } else {
      ports.cache.invalidateThreadMessages(handle.scope);
      if (!routeIsCurrent && restorableSubmission === restorable)
        restorableSubmission = null;
    }
    ports.logError("Chat request failed", settlement.error);
    ports.cache.refreshProjectThreads(handle.scope);
    releaseHandle();
    if (!routeIsCurrent) return;
    if (settlement.kind === "interrupted") {
      ports.cache.invalidateThreadMessages(handle.scope);
    }
    scopedError =
      settlement.kind === "interrupted"
        ? {
            error: settlement.error,
            humanMessageId: settlement.humanMessageId,
            kind: "interrupted",
            provisionalAssistantMessageId:
              settlement.provisionalAssistantMessageId,
            scope: handle.scope,
          }
        : {
            error: settlement.error,
            kind: "error",
            scope: handle.scope,
          };
    publishOwnedState(restoredDraft ? { draft: restoredDraft } : undefined);
  };

  const startThreadSubmit = (
    scope: ThreadChatRunScope,
    submitPlan: SubmittedHumanMessage,
    context: ChatRunContext,
    restorable: RestorableSubmission,
    clearDraftOnAdmission = false,
  ): boolean => {
    if (disposed) return false;
    const handle = startThreadRun(
      scope,
      {
        onUserStop: () => {
          removeMessagesAfterHuman(scope, restorable.humanMessageId, true);
          restoreDraft(restorable);
        },
      },
      clearDraftOnAdmission ? { draft: "" } : undefined,
    );
    if (!handle) return false;
    if (clearDraftOnAdmission) restorableSubmission = restorable;
    ports.cache.patchThreadMessages(scope, (messages) =>
      appendSubmittedHumanMessage(messages, submitPlan.humanMessage),
    );
    void runAndSettleStream(
      context,
      handle,
      {
        expectedHumanMessageId: restorable.humanMessageId,
        kind: "submit",
      },
      async (nextContext, signal) => {
        try {
          return await ports.api.submitMessage(
            scope,
            submitPlan.trimmedMessage,
            nextContext,
            submitPlan.humanMessage.id,
            signal,
          );
        } finally {
          const documentId = context.selection?.document_id;
          if (!disposed && documentId) {
            ports.cache.invalidateAnchors(scope.apiUrl, documentId);
          }
        }
      },
      restorable,
    );
    return true;
  };

  const controller = {
    dispose: () => {
      if (disposed) {
        return;
      }
      retireInterruption();
      disposed = true;
      pendingNewThread = null;
      pendingFork = null;
      scopedError = null;
      restorableSubmission = null;
      for (const handle of ownedHandles) {
        ports.registry.retireRunsForThread(handle.scope);
      }
      ownedHandles.clear();
      listeners.clear();
      snapshot = EMPTY_CHAT_ACTION_CONTROLLER_SNAPSHOT;
    },
    getSnapshot: () => snapshot,
    observeCanonicalMessages: (
      scope: ThreadChatRunScope,
      messages: Message[],
    ) => {
      if (disposed || !sameChatRunScope(routeScope, scope)) return;
      if (scopedError?.kind === "interrupted") {
        scopedError = null;
      }
      const restoredDraft = resolveRestorableSubmission(
        restorableSubmission ?? undefined,
        messages,
        true,
      );
      if (restoredDraft !== undefined || snapshot.scopedError !== scopedError) {
        publishOwnedState(restoredDraft ? { draft: restoredDraft } : undefined);
      }
    },
    resetForNewChat: () => {
      if (disposed) {
        return;
      }
      pendingNewThread = null;
      retireInterruption();
      scopedError = null;
      restorableSubmission = null;
      draftRevision += 1;
      publishOwnedState({
        draft: "",
        focusRequest: Object.freeze({}),
      });
    },
    stopVisibleThread: () =>
      !disposed && routeScope.threadId !== null
        ? ports.registry.stopThreadRun(routeScope.threadId)
        : false,
    subscribe: (listener: () => void) => {
      if (disposed) {
        return () => undefined;
      }
      listeners.add(listener);
      return () => listeners.delete(listener);
    },
    tryEdit: (
      messageId: string,
      text: string,
      context: ChatRunContext,
      options: { selectionMutation?: ChatEditSelectionMutation } = {},
    ) => {
      if (disposed || routeScope.threadId === null) {
        return rejected("no-thread");
      }
      const trimmedText = text.trim();
      if (!trimmedText) return rejected("empty-message");
      const scope = routeScope as ThreadChatRunScope;
      const messages = ports.cache.getThreadMessages(scope) ?? [];
      const tail = chatMessageTail(messages);
      const savedHuman = tail.human?.id === messageId ? tail.human : null;
      const replacedAssistantMessageId = savedHuman ? tail.assistant?.id : null;
      const selectionMutation =
        options.selectionMutation ?? PRESERVE_CHAT_EDIT_SELECTION;
      const savedSelectionDocumentId =
        savedHuman?.metadata?.selection?.document_id ?? null;
      const handle = startThreadRun(scope);
      if (!handle) return rejected("active-run");
      void (async () => {
        await runAndSettleStream(
          context,
          handle,
          {
            expectedHumanMessageId: savedHuman?.id ?? null,
            kind: "edit",
            replacedAssistantMessageId,
          },
          (nextContext, signal) =>
            ports.api.editMessage(
              scope,
              messageId,
              trimmedText,
              nextContext,
              signal,
              selectionMutation,
            ),
        );
        if (disposed) {
          return;
        }
        const replacementSelectionDocumentId =
          selectionMutation.kind === "replace"
            ? selectionMutation.selection.document_id
            : null;
        for (const documentId of new Set([
          savedSelectionDocumentId,
          replacementSelectionDocumentId,
        ])) {
          if (documentId) {
            ports.cache.invalidateAnchors(scope.apiUrl, documentId);
          }
        }
      })();
      return ACCEPTED;
    },
    tryFork: (assistantMessageId: string) => {
      if (disposed || routeScope.threadId === null)
        return rejected("no-thread");
      if (pendingFork) return rejected("pending-operation");
      const scope = routeScope as ThreadChatRunScope;
      const pending: PendingChatFork = { assistantMessageId, scope };
      pendingFork = pending;
      scopedError = null;
      publishOwnedState();
      void (async () => {
        let forkedThread: ChatThread;
        try {
          forkedThread = await ports.api.forkThread(scope, assistantMessageId);
        } catch (error) {
          if (disposed) {
            return;
          }
          const nextError = toError(error);
          ports.logError("Failed to fork conversation", nextError);
          if (pendingFork === pending && sameChatRunScope(scope, routeScope)) {
            scopedError = { error: nextError, kind: "error", scope };
            publishOwnedState();
          }
          if (!disposed && pendingFork === pending) {
            pendingFork = null;
            publishOwnedState();
          }
          return;
        }

        if (disposed) {
          return;
        }
        ports.cache.cacheThread(scope, forkedThread);
        ports.cache.refreshProjectThreads(scope);
        if (pendingFork === pending && sameChatRunScope(scope, routeScope)) {
          ports.requestThreadNavigation(
            {
              apiUrl: scope.apiUrl,
              projectId: scope.projectId,
              threadId: null,
            },
            forkedThread.id,
          );
        }
        if (pendingFork === pending) {
          pendingFork = null;
          publishOwnedState();
        }
      })();
      return ACCEPTED;
    },
    tryRerun: (messageId: string, context: ChatRunContext) => {
      if (disposed || routeScope.threadId === null)
        return rejected("no-thread");
      const scope = routeScope as ThreadChatRunScope;
      const tail = chatMessageTail(ports.cache.getThreadMessages(scope) ?? []);
      const expectedHumanMessageId =
        tail.assistant?.id === messageId ? (tail.human?.id ?? null) : null;
      const handle = startThreadRun(scope);
      if (!handle) {
        return rejected("active-run");
      }
      void runAndSettleStream(
        context,
        handle,
        {
          expectedHumanMessageId,
          kind: "rerun",
          replacedAssistantMessageId: messageId,
        },
        (nextContext, signal) =>
          ports.api.rerunMessage(scope, messageId, nextContext, signal),
      );
      return ACCEPTED;
    },
    tryRetryResponse: (
      humanMessageId: string,
      context: ChatRunContext,
      visibleTailIsRetryable: boolean,
    ) => {
      if (disposed || routeScope.threadId === null) {
        return rejected("no-thread");
      }
      const scope = routeScope as ThreadChatRunScope;
      const messages = ports.cache.getThreadMessages(scope) ?? [];
      const interruption =
        scopedError?.kind === "interrupted" &&
        scopedError.humanMessageId === humanMessageId &&
        sameChatRunScope(scopedError.scope, scope)
          ? scopedError
          : null;
      const tail = chatMessageTail(messages);
      const human =
        visibleTailIsRetryable &&
        tail.human?.id === humanMessageId &&
        (!tail.assistant ||
          tail.assistant.id === interruption?.provisionalAssistantMessageId)
          ? tail.human
          : null;
      const text = human ? contentToString(human).trim() : "";
      if (!text) return rejected("ineligible-retry");
      const handle = startThreadRun(scope, {
        onUserStop: () =>
          removeMessagesAfterHuman(scope, humanMessageId, false),
      });
      if (!handle) {
        return rejected("active-run");
      }
      if (interruption) {
        removeProvisionalAssistant(
          scope,
          interruption.provisionalAssistantMessageId,
        );
      }
      // A deliberate Retry accepts an ambiguous duplicate-generation risk. The
      // backend's thread lock and latest-human validation remain authoritative.
      void runAndSettleStream(
        context,
        handle,
        {
          expectedHumanMessageId: humanMessageId,
          kind: "retry-response",
        },
        (nextContext, signal) =>
          ports.api.editMessage(
            scope,
            humanMessageId,
            text,
            nextContext,
            signal,
            PRESERVE_CHAT_EDIT_SELECTION,
          ),
      );
      return ACCEPTED;
    },
    trySubmit: (message: Message, context: ChatRunContext) => {
      const submitPlan = prepareSubmittedHumanMessage(message);
      if (!submitPlan) {
        return rejected("empty-message");
      }
      if (disposed || !routeScope.projectId) {
        return rejected("missing-project");
      }
      if (routeScope.threadId !== null) {
        const scope = routeScope as ThreadChatRunScope;
        const restorable = Object.freeze({
          humanMessageId: submitPlan.humanMessage.id,
          revision: draftRevision,
          text: submitPlan.trimmedMessage,
        });
        if (!startThreadSubmit(scope, submitPlan, context, restorable, true)) {
          return rejected("active-run");
        }
        return ACCEPTED;
      }
      if (pendingNewThread) {
        return rejected("pending-operation");
      }
      const scope = routeScope as NoThreadChatRunScope;
      const restorable: RestorableSubmission = {
        humanMessageId: submitPlan.humanMessage.id,
        revision: draftRevision,
        text: submitPlan.trimmedMessage,
      };
      restorableSubmission = restorable;
      publishOwnedState({ draft: "" });
      const pending: PendingNewThreadSubmission = {
        context,
        createdThreadId: null,
        restorable,
        scope,
        submitPlan,
        workspaceState: workspaceStateForCreate(
          scope,
          ports.captureWorkspaceHandoff(),
        ),
      };
      pendingNewThread = pending;
      scopedError = null;
      publishOwnedState();
      void (async () => {
        let createdThread: ChatThread;
        try {
          createdThread = await ports.api.createThread(scope, {
            title: submitPlan.trimmedMessage,
            ...(pending.workspaceState
              ? { workspaceState: pending.workspaceState }
              : {}),
          });
        } catch (error) {
          if (
            disposed ||
            pendingNewThread !== pending ||
            !sameChatRunScope(scope, routeScope)
          ) {
            return;
          }
          pendingNewThread = null;
          const nextError = toError(error);
          ports.logError("Chat request failed", nextError);
          scopedError = { error: nextError, kind: "error", scope };
          publishOwnedState();
          restoreDraft(restorable);
          return;
        }

        if (disposed) {
          return;
        }
        const current =
          pendingNewThread === pending && sameChatRunScope(scope, routeScope);
        if (!current) {
          ports.cache.refreshProjectThreads(scope);
          return;
        }
        ports.cache.seedCreatedThread(scope, createdThread);
        ports.cache.refreshProjectThreads(scope);
        pending.createdThreadId = createdThread.id;
        ports.requestThreadNavigation(scope, createdThread.id);
        const threadScope: ThreadChatRunScope = {
          apiUrl: scope.apiUrl,
          projectId: scope.projectId,
          threadId: createdThread.id,
        };
        if (
          !startThreadSubmit(
            threadScope,
            pending.submitPlan,
            pending.context,
            pending.restorable,
          )
        ) {
          ports.logError(
            "Failed to start the new thread chat response",
            new Error(
              `Created thread ${createdThread.id} unexpectedly already has an active run.`,
            ),
          );
        }
      })();
      return ACCEPTED;
    },
    updateDraft: (text: string) => {
      if (disposed || text === snapshot.draft) {
        return;
      }
      draftRevision += 1;
      publishOwnedState({ draft: text });
    },
    updateRouteScope: (nextScope: ChatRunScope) => {
      if (disposed || sameChatRunScope(routeScope, nextScope)) {
        return;
      }
      if (scopedError && !sameChatRunScope(scopedError.scope, nextScope)) {
        retireInterruption();
        scopedError = null;
      }
      const submissionPromotedToNextScope =
        pendingNewThread?.createdThreadId === nextScope.threadId &&
        pendingNewThread.scope.apiUrl === nextScope.apiUrl &&
        pendingNewThread.scope.projectId === nextScope.projectId;
      if (!submissionPromotedToNextScope) {
        restorableSubmission = null;
      }
      routeScope = { ...nextScope };
      if (pendingNewThread) {
        pendingNewThread = null;
      }
      if (pendingFork && !sameChatRunScope(pendingFork.scope, routeScope)) {
        pendingFork = null;
      }
      publishOwnedState();
    },
  };

  return controller;
}

export type ChatActionController = ReturnType<
  typeof createChatActionController
>;

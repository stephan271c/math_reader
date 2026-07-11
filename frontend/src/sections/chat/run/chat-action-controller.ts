import type { QueryClient } from "@tanstack/react-query";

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
  appendSubmittedHumanMessage,
  contentToString,
  prepareSubmittedHumanMessage,
  type SubmittedHumanMessage,
} from "@/sections/chat/messages/chat-message-transforms";
import {
  runChatStream,
  toError,
  type ChatStreamProjection,
  type ChatStreamRecovery,
  type ChatStreamRequest,
} from "@/sections/chat/run/chat-stream-runner";
import {
  sameChatRunScope,
  type ChatRunHandle,
  type ChatRunScope,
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
        | "pending-operation";
    }>;

export type ChatActionFocusRequest = Readonly<Record<string, never>>;

export type ScopedChatActionError = Readonly<{
  error: Error;
  scope: ChatRunScope;
}>;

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
  getThreadMessages: (scope: ThreadChatRunScope) => Message[];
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
  queryClient: QueryClient;
  registry: ChatRunRegistryCommands;
  requestThreadNavigation: (
    sourceScope: NoThreadChatRunScope,
    threadId: string,
  ) => void;
}>;

export type ChatActionController = Readonly<{
  dispose: () => void;
  getSnapshot: () => ChatActionControllerSnapshot;
  resetForNewChat: () => void;
  stopVisibleThread: () => boolean;
  subscribe: (listener: () => void) => () => void;
  tryEdit: (
    messageId: string,
    text: string,
    context: ChatRunContext,
    options?: { selectionMutation?: ChatEditSelectionMutation },
  ) => ChatActionAdmission;
  tryFork: (assistantMessageId: string) => ChatActionAdmission;
  tryRerun: (messageId: string, context: ChatRunContext) => ChatActionAdmission;
  trySubmit: (message: Message, context: ChatRunContext) => ChatActionAdmission;
  updateDraft: (text: string) => void;
  updateRouteScope: (scope: ChatRunScope) => void;
}>;

type PendingNewThreadSubmission = Readonly<{
  context: ChatRunContext;
  restorable: RestorableSubmission;
  scope: NoThreadChatRunScope;
  submitPlan: SubmittedHumanMessage;
  workspaceState: ThreadWorkspacePayload | null;
}>;

type PendingChatFork = Readonly<{
  assistantMessageId: string;
  scope: ThreadChatRunScope;
}>;

type RestorableSubmission = Readonly<{
  revision: number;
  text: string;
}>;

const ACCEPTED: ChatActionAdmission = Object.freeze({ accepted: true });

function rejected(
  reason: Extract<ChatActionAdmission, { accepted: false }>["reason"],
): ChatActionAdmission {
  return { accepted: false, reason };
}

function copyScope(scope: ChatRunScope): ChatRunScope {
  return {
    apiUrl: scope.apiUrl,
    projectId: scope.projectId,
    threadId: scope.threadId,
  };
}

function assistantFollowsHuman(
  messages: Message[],
  humanMessageId: string,
): boolean {
  const humanIndex = messages.findIndex(
    (message) => message.id === humanMessageId && message.role === "user",
  );
  return humanIndex >= 0 && messages[humanIndex + 1]?.role === "assistant";
}

function messageTailFingerprint(
  messages: Message[],
  messageId: string,
): string | null {
  const index = messages.findIndex((message) => message.id === messageId);
  if (index < 0) {
    return null;
  }
  return JSON.stringify(
    messages.slice(index).map((message) => ({
      id: message.id,
      role: message.role,
      text: contentToString(message),
    })),
  );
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
}): ChatActionController {
  let disposed = false;
  let routeScope = copyScope(initialScope);
  let draftRevision = 0;
  let restorableSubmission: RestorableSubmission | null = null;
  let pendingNewThread: PendingNewThreadSubmission | null = null;
  let pendingFork: PendingChatFork | null = null;
  let scopedError: ScopedChatActionError | null = null;
  let snapshot = EMPTY_CHAT_ACTION_CONTROLLER_SNAPSHOT;
  const listeners = new Set<() => void>();
  const ownedHandles = new Set<ChatRunHandle>();

  const publish = (
    next: Omit<ChatActionControllerSnapshot, "draft"> & { draft?: string },
  ): void => {
    if (disposed) {
      return;
    }
    snapshot = Object.freeze({
      draft: next.draft ?? snapshot.draft,
      focusRequest: next.focusRequest,
      pendingForkScope: next.pendingForkScope,
      pendingNewThreadScope: next.pendingNewThreadScope,
      scopedError: next.scopedError,
    });
    [...listeners].forEach((listener) => listener());
  };

  const publishOwnedState = (
    overrides: Partial<ChatActionControllerSnapshot> = {},
  ): void => {
    publish({
      draft: overrides.draft ?? snapshot.draft,
      focusRequest:
        overrides.focusRequest === undefined
          ? snapshot.focusRequest
          : overrides.focusRequest,
      pendingForkScope: pendingFork?.scope ?? null,
      pendingNewThreadScope: pendingNewThread?.scope ?? null,
      scopedError,
    });
  };

  const restoreDraft = (restorable: RestorableSubmission): void => {
    if (
      disposed ||
      restorableSubmission !== restorable ||
      draftRevision !== restorable.revision
    ) {
      return;
    }
    restorableSubmission = null;
    publishOwnedState({ draft: restorable.text });
  };

  const clearAcceptedDraft = (text: string): RestorableSubmission => {
    const restorable = Object.freeze({ revision: draftRevision, text });
    restorableSubmission = restorable;
    publishOwnedState({ draft: "" });
    return restorable;
  };

  const runAndSettleStream = async (options: {
    context: ChatRunContext;
    handle: ChatRunHandle;
    projection: ChatStreamProjection;
    recovery?: ChatStreamRecovery;
    request: ChatStreamRequest;
  }): Promise<void> => {
    const { context, handle, projection, recovery, request } = options;
    let streamError: Error | null = null;
    try {
      await runChatStream({
        context,
        handle,
        projection,
        queryClient: ports.queryClient,
        recovery,
        request,
      });
    } catch (error) {
      streamError = toError(error);
    }

    ownedHandles.delete(handle);
    const settled = ports.registry.settleThreadRun(handle);
    if (disposed || !settled || !streamError) {
      return;
    }
    ports.logError("Chat request failed", streamError);
    ports.cache.invalidateThreadMessages(handle.scope);
    if (sameChatRunScope(handle.scope, routeScope)) {
      scopedError = { error: streamError, scope: handle.scope };
      publishOwnedState();
    }
  };

  const startThreadSubmit = (
    scope: ThreadChatRunScope,
    submitPlan: SubmittedHumanMessage,
    context: ChatRunContext,
    restorable: RestorableSubmission,
    clearDraftOnAdmission = false,
  ): boolean => {
    if (disposed) {
      return false;
    }
    const handle = ports.registry.tryStartThreadRun(scope, {
      onUserStop: () => restoreDraft(restorable),
    });
    if (!handle) {
      return false;
    }
    ownedHandles.add(handle);
    if (clearDraftOnAdmission) {
      restorableSubmission = restorable;
    }
    scopedError = null;
    publishOwnedState(clearDraftOnAdmission ? { draft: "" } : undefined);
    ports.cache.patchThreadMessages(scope, (messages) =>
      appendSubmittedHumanMessage(messages, submitPlan.humanMessage),
    );
    void runAndSettleStream({
      context,
      handle,
      projection: "live",
      recovery: {
        isCompleted: (canonicalMessages) =>
          assistantFollowsHuman(canonicalMessages, submitPlan.humanMessage.id),
        retryRequest: (nextContext, signal, canonicalMessages) => {
          const humanWasPersisted = canonicalMessages.some(
            (message) =>
              message.id === submitPlan.humanMessage.id &&
              message.role === "user",
          );
          return humanWasPersisted
            ? ports.api.editMessage(
                scope,
                submitPlan.humanMessage.id,
                submitPlan.trimmedMessage,
                nextContext,
                signal,
              )
            : ports.api.submitMessage(
                scope,
                submitPlan.trimmedMessage,
                nextContext,
                submitPlan.humanMessage.id,
                signal,
              );
        },
      },
      request: async (nextContext, signal) => {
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
    });
    return true;
  };

  const controller: ChatActionController = {
    dispose: () => {
      if (disposed) {
        return;
      }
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
    resetForNewChat: () => {
      if (disposed) {
        return;
      }
      pendingNewThread = null;
      if (scopedError && scopedError.scope.threadId === null) {
        scopedError = null;
      }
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
    subscribe: (listener) => {
      if (disposed) {
        return () => undefined;
      }
      listeners.add(listener);
      return () => listeners.delete(listener);
    },
    tryEdit: (messageId, text, context, options = {}) => {
      if (disposed || routeScope.threadId === null) {
        return rejected("no-thread");
      }
      const trimmedText = text.trim();
      if (!trimmedText) {
        return rejected("empty-message");
      }
      const scope = routeScope as ThreadChatRunScope;
      const messages = ports.cache.getThreadMessages(scope);
      const selectionMutation =
        options.selectionMutation ?? PRESERVE_CHAT_EDIT_SELECTION;
      const savedSelectionDocumentId =
        messages.find(
          (message) => message.id === messageId && message.role === "user",
        )?.metadata?.selection?.document_id ?? null;
      const baselineTail = messageTailFingerprint(messages, messageId);
      const handle = ports.registry.tryStartThreadRun(scope);
      if (!handle) {
        return rejected("active-run");
      }
      ownedHandles.add(handle);
      scopedError = null;
      publishOwnedState();
      void (async () => {
        await runAndSettleStream({
          context,
          handle,
          projection: "canonical-after-completion",
          recovery: {
            isCompleted: (canonicalMessages) =>
              baselineTail !== null &&
              messageTailFingerprint(canonicalMessages, messageId) !==
                baselineTail &&
              canonicalMessages.some(
                (message) =>
                  message.id === messageId &&
                  message.role === "user" &&
                  contentToString(message) === trimmedText,
              ) &&
              assistantFollowsHuman(canonicalMessages, messageId),
            retryRequest: (nextContext, signal) =>
              ports.api.editMessage(
                scope,
                messageId,
                trimmedText,
                nextContext,
                signal,
                selectionMutation,
              ),
          },
          request: (nextContext, signal) =>
            ports.api.editMessage(
              scope,
              messageId,
              trimmedText,
              nextContext,
              signal,
              selectionMutation,
            ),
        });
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
    tryFork: (assistantMessageId) => {
      if (disposed || routeScope.threadId === null) {
        return rejected("no-thread");
      }
      if (pendingFork) {
        return rejected("pending-operation");
      }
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
            scopedError = { error: nextError, scope };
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
    tryRerun: (messageId, context) => {
      if (disposed || routeScope.threadId === null) {
        return rejected("no-thread");
      }
      const scope = routeScope as ThreadChatRunScope;
      const baselineTail = messageTailFingerprint(
        ports.cache.getThreadMessages(scope),
        messageId,
      );
      const handle = ports.registry.tryStartThreadRun(scope);
      if (!handle) {
        return rejected("active-run");
      }
      ownedHandles.add(handle);
      scopedError = null;
      publishOwnedState();
      void runAndSettleStream({
        context,
        handle,
        projection: "canonical-after-completion",
        recovery: {
          isCompleted: (canonicalMessages) =>
            baselineTail !== null &&
            messageTailFingerprint(canonicalMessages, messageId) === null,
          retryRequest: (nextContext, signal) =>
            ports.api.rerunMessage(scope, messageId, nextContext, signal),
        },
        request: (nextContext, signal) =>
          ports.api.rerunMessage(scope, messageId, nextContext, signal),
      });
      return ACCEPTED;
    },
    trySubmit: (message, context) => {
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
      const restorable = clearAcceptedDraft(submitPlan.trimmedMessage);
      const pending: PendingNewThreadSubmission = {
        context,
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
          scopedError = { error: nextError, scope };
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
    updateDraft: (text) => {
      if (disposed || text === snapshot.draft) {
        return;
      }
      draftRevision += 1;
      publishOwnedState({ draft: text });
    },
    updateRouteScope: (nextScope) => {
      if (disposed || sameChatRunScope(routeScope, nextScope)) {
        return;
      }
      routeScope = copyScope(nextScope);
      let changed = false;
      if (scopedError && !sameChatRunScope(scopedError.scope, routeScope)) {
        scopedError = null;
        changed = true;
      }
      if (pendingNewThread) {
        pendingNewThread = null;
        changed = true;
      }
      if (pendingFork && !sameChatRunScope(pendingFork.scope, routeScope)) {
        pendingFork = null;
        changed = true;
      }
      if (changed) {
        publishOwnedState();
      }
    },
  };

  return controller;
}

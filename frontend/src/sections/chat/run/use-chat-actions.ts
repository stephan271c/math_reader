"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { useQueryClient, type QueryClient } from "@tanstack/react-query";

import { useLatestRef } from "@/hooks/use-latest-ref";
import { useThreadMessages } from "@/hooks/use-server-state";
import {
  createProjectChatThreadForApi,
  type ChatEditSelectionMutation,
  editChatMessage,
  forkChatThreadAtMessageForApi,
  PRESERVE_CHAT_EDIT_SELECTION,
  rerunChatMessage,
  streamChatRun,
} from "@/lib/chat-api";
import {
  cloneThreadWorkspacePayload,
  type NewThreadWorkspaceHandoff,
  type ThreadWorkspacePayload,
} from "@/lib/thread-workspace-state";
import type { ChatRunContext } from "@/lib/chat-scope";
import type { ChatThread, Message } from "@/lib/chat-types";
import { logApiError } from "@/lib/frontend-logger";
import { queryKeys } from "@/lib/query-keys";
import {
  invalidateProjectThreads,
  upsertProjectThread,
} from "@/lib/thread-list-cache";
import {
  runChatStream,
  toError,
  type ChatStreamRecovery,
  type ChatStreamProjection,
  type ChatStreamRequest,
} from "@/sections/chat/run/chat-stream-runner";
import {
  sameChatRunScope,
  type ChatRunHandle,
  type ChatRunScope,
  type ThreadChatRunScope,
} from "@/sections/chat/run/chat-run-transport";
import { useChatRunRegistry } from "@/sections/chat/run/active-chat-run";
import {
  patchThreadMessages,
  setThreadMessages,
} from "@/sections/chat/messages/chat-message-cache";
import {
  appendSubmittedHumanMessage,
  contentToString,
  prepareSubmittedHumanMessage,
  type SubmittedHumanMessage,
} from "@/sections/chat/messages/chat-message-transforms";

export type ChatActions = {
  edit: (
    humanMessageId: string,
    message: string,
    context: ChatRunContext,
    options?: { selectionMutation?: ChatEditSelectionMutation },
  ) => void;
  error: Error | null;
  fork: (assistantMessageId: string) => void;
  canStop: boolean;
  isBusy: boolean;
  isLoading: boolean;
  messages: Message[];
  rerun: (assistantMessageId: string, context: ChatRunContext) => void;
  resetPendingNewThreadSubmission: () => void;
  stop: () => void;
  submit: (humanMessage: Message, context: ChatRunContext) => boolean;
};

export type UseChatActionsOptions = {
  apiUrl: string;
  captureWorkspaceHandoff?: () => NewThreadWorkspaceHandoff | null;
  onRestoreSubmittedText?: (text: string) => void;
  projectId: string;
  requestThreadNavigation: (threadId: string) => void;
  threadId: string | null;
};

const EMPTY_MESSAGES: Message[] = [];

type NoThreadChatRunScope = ChatRunScope & { threadId: null };

type PendingNewThreadSubmission = Readonly<{
  scope: NoThreadChatRunScope;
}>;

type PendingChatFork = Readonly<{
  assistantMessageId: string;
  scope: ThreadChatRunScope;
}>;

type ScopedChatActionError = Readonly<{
  error: Error;
  scope: ChatRunScope;
}>;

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

function workspaceStateForCreate({
  apiUrl,
  handoff,
  projectId,
}: {
  apiUrl: string;
  handoff: NewThreadWorkspaceHandoff | null;
  projectId: string;
}): ThreadWorkspacePayload | null {
  if (
    !handoff?.payload ||
    handoff.scope.apiUrl !== apiUrl ||
    handoff.scope.projectId !== projectId ||
    handoff.scope.threadId !== null
  ) {
    return null;
  }
  return cloneThreadWorkspacePayload(handoff.payload);
}

function seedCreatedThreadCaches({
  apiUrl,
  projectId,
  queryClient,
  thread,
}: {
  apiUrl: string;
  projectId: string;
  queryClient: QueryClient;
  thread: ChatThread;
}): void {
  queryClient.setQueryData<ChatThread>(
    queryKeys.chatThread(apiUrl, thread.id),
    thread,
  );
  upsertProjectThread(queryClient, { apiUrl, projectId }, thread);
  setThreadMessages(queryClient, apiUrl, thread.id, []);
}

function refreshCreatedThreadList({
  apiUrl,
  projectId,
  queryClient,
}: {
  apiUrl: string;
  projectId: string;
  queryClient: QueryClient;
}): void {
  void invalidateProjectThreads(queryClient, { apiUrl, projectId }).catch(
    (error) => {
      logApiError("Failed to refresh threads", error);
    },
  );
}

function refreshSubmittedAnchor(
  queryClient: QueryClient,
  apiUrl: string,
  documentId: string | null,
): void {
  if (!documentId) {
    return;
  }
  void queryClient
    .invalidateQueries({
      queryKey: queryKeys.documentChatAnchors(apiUrl, documentId),
    })
    .catch((error) => {
      logApiError("Failed to refresh chat anchors", error);
    });
}

export function useChatActions({
  apiUrl,
  captureWorkspaceHandoff,
  onRestoreSubmittedText,
  projectId,
  requestThreadNavigation,
  threadId,
}: UseChatActionsOptions): ChatActions {
  const routeScope = useMemo<ChatRunScope>(
    () => ({ apiUrl, projectId, threadId: threadId ?? null }),
    [apiUrl, projectId, threadId],
  );
  const routeScopeRef = useLatestRef(routeScope);
  const queryClient = useQueryClient();
  const {
    isThreadRunActive,
    settleThreadRun,
    stopThreadRun,
    tryStartThreadRun,
  } = useChatRunRegistry();
  const pendingNewThreadSubmissionRef =
    useRef<PendingNewThreadSubmission | null>(null);
  const [pendingNewThreadSubmission, setPendingNewThreadSubmission] =
    useState<PendingNewThreadSubmission | null>(null);
  const pendingChatForkRef = useRef<PendingChatFork | null>(null);
  const [pendingChatFork, setPendingChatFork] =
    useState<PendingChatFork | null>(null);
  const [scopedActionError, setScopedActionError] =
    useState<ScopedChatActionError | null>(null);

  const clearPendingNewThreadSubmission = useCallback(
    (pending: PendingNewThreadSubmission) => {
      if (pendingNewThreadSubmissionRef.current !== pending) {
        return false;
      }
      pendingNewThreadSubmissionRef.current = null;
      setPendingNewThreadSubmission((current) =>
        current === pending ? null : current,
      );
      return true;
    },
    [],
  );

  const resetPendingNewThreadSubmission = useCallback(() => {
    const pending = pendingNewThreadSubmissionRef.current;
    if (pending) {
      clearPendingNewThreadSubmission(pending);
    }
    setScopedActionError(null);
  }, [clearPendingNewThreadSubmission]);

  const runAndSettleStream = useCallback(
    async (options: {
      context: ChatRunContext;
      handle: ChatRunHandle;
      projection: ChatStreamProjection;
      recovery?: ChatStreamRecovery;
      request: ChatStreamRequest;
    }) => {
      const { context, handle, projection, recovery, request } = options;
      let streamError: Error | null = null;

      try {
        await runChatStream({
          context,
          handle,
          projection,
          queryClient,
          recovery,
          request,
        });
      } catch (error) {
        streamError = toError(error);
      }

      if (!settleThreadRun(handle) || !streamError) {
        return;
      }

      logApiError("Chat request failed", streamError);
      void queryClient.invalidateQueries({
        exact: true,
        queryKey: queryKeys.threadMessages(
          handle.scope.apiUrl,
          handle.scope.threadId,
        ),
        refetchType: "none",
      });
      if (sameChatRunScope(handle.scope, routeScopeRef.current)) {
        setScopedActionError({ error: streamError, scope: handle.scope });
      }
    },
    [queryClient, routeScopeRef, settleThreadRun],
  );

  const shouldFetchMessagesForRoute = Boolean(threadId);
  const messagesQuery = useThreadMessages(apiUrl, threadId ?? "", {
    enabled: shouldFetchMessagesForRoute,
  });
  const messages = messagesQuery.data ?? EMPTY_MESSAGES;

  const visibleActionError =
    scopedActionError && sameChatRunScope(scopedActionError.scope, routeScope)
      ? scopedActionError.error
      : null;
  const error =
    visibleActionError ??
    (shouldFetchMessagesForRoute ? (messagesQuery.error ?? null) : null);
  const isLoading = Boolean(threadId && isThreadRunActive(threadId));
  const isBusy =
    isLoading ||
    pendingNewThreadSubmission !== null ||
    Boolean(
      pendingChatFork && sameChatRunScope(pendingChatFork.scope, routeScope),
    );
  const canStop = isLoading;

  useEffect(() => {
    const cleanupScope = routeScope;

    return () => {
      const currentScope = routeScopeRef.current;
      if (sameChatRunScope(cleanupScope, currentScope)) {
        return;
      }

      setScopedActionError((currentError) =>
        currentError && sameChatRunScope(currentError.scope, cleanupScope)
          ? null
          : currentError,
      );

      const pending = pendingNewThreadSubmissionRef.current;
      if (pending && sameChatRunScope(pending.scope, cleanupScope)) {
        clearPendingNewThreadSubmission(pending);
      }
    };
  }, [clearPendingNewThreadSubmission, routeScope, routeScopeRef]);

  useEffect(() => {
    if (!threadId) {
      return;
    }
    const pending = pendingNewThreadSubmissionRef.current;
    if (pending) {
      clearPendingNewThreadSubmission(pending);
    }
  }, [clearPendingNewThreadSubmission, threadId]);

  const stop = useCallback(() => {
    if (threadId) {
      stopThreadRun(threadId);
    }
  }, [stopThreadRun, threadId]);

  const submitHumanToThread = useCallback(
    (
      concreteThreadId: string,
      submitPlan: SubmittedHumanMessage,
      context: ChatRunContext,
    ) => {
      const runScope: ThreadChatRunScope = {
        apiUrl,
        projectId,
        threadId: concreteThreadId,
      };
      const handle = tryStartThreadRun(runScope, {
        onUserStop: () => {
          onRestoreSubmittedText?.(submitPlan.trimmedMessage);
        },
      });
      if (!handle) {
        return false;
      }
      setScopedActionError(null);
      patchThreadMessages(
        queryClient,
        apiUrl,
        concreteThreadId,
        (currentMessages) =>
          appendSubmittedHumanMessage(currentMessages, submitPlan.humanMessage),
      );
      void runAndSettleStream({
        context,
        handle,
        projection: "live",
        recovery: {
          isCompleted: (canonicalMessages) =>
            assistantFollowsHuman(
              canonicalMessages,
              submitPlan.humanMessage.id,
            ),
          retryRequest: (nextContext, signal, canonicalMessages) => {
            const humanWasPersisted = canonicalMessages.some(
              (message) =>
                message.id === submitPlan.humanMessage.id &&
                message.role === "user",
            );
            return humanWasPersisted
              ? editChatMessage(
                  apiUrl,
                  concreteThreadId,
                  submitPlan.humanMessage.id,
                  submitPlan.trimmedMessage,
                  nextContext,
                  signal,
                )
              : streamChatRun(
                  apiUrl,
                  concreteThreadId,
                  submitPlan.trimmedMessage,
                  nextContext,
                  submitPlan.humanMessage.id,
                  signal,
                );
          },
        },
        request: async (nextContext, signal) => {
          try {
            return await streamChatRun(
              apiUrl,
              concreteThreadId,
              submitPlan.trimmedMessage,
              nextContext,
              submitPlan.humanMessage.id,
              signal,
            );
          } finally {
            refreshSubmittedAnchor(
              queryClient,
              apiUrl,
              context.selection?.document_id ?? null,
            );
          }
        },
      });
      return true;
    },
    [
      apiUrl,
      onRestoreSubmittedText,
      projectId,
      queryClient,
      runAndSettleStream,
      tryStartThreadRun,
    ],
  );

  const submit = useCallback(
    (humanMessage: Message, context: ChatRunContext) => {
      const submitPlan = prepareSubmittedHumanMessage(humanMessage);
      if (!submitPlan) {
        return false;
      }
      if (!projectId) {
        throw new Error("Cannot submit chat run: active project is required.");
      }

      if (threadId) {
        return submitHumanToThread(threadId, submitPlan, context);
      }

      if (pendingNewThreadSubmissionRef.current) {
        return false;
      }

      const noThreadScope: NoThreadChatRunScope = {
        apiUrl,
        projectId,
        threadId: null,
      };
      const pending: PendingNewThreadSubmission = { scope: noThreadScope };
      pendingNewThreadSubmissionRef.current = pending;
      setPendingNewThreadSubmission(pending);
      setScopedActionError(null);

      const workspaceState = workspaceStateForCreate({
        apiUrl,
        handoff: captureWorkspaceHandoff?.() ?? null,
        projectId,
      });

      void (async () => {
        let createdThread: ChatThread;
        try {
          createdThread = await createProjectChatThreadForApi(
            apiUrl,
            projectId,
            {
              title: submitPlan.trimmedMessage,
              ...(workspaceState ? { workspaceState } : {}),
            },
          );
        } catch (createError) {
          if (
            pendingNewThreadSubmissionRef.current !== pending ||
            !sameChatRunScope(noThreadScope, routeScopeRef.current)
          ) {
            return;
          }
          clearPendingNewThreadSubmission(pending);
          const nextError = toError(createError);
          logApiError("Chat request failed", createError);
          setScopedActionError({ error: nextError, scope: noThreadScope });
          onRestoreSubmittedText?.(submitPlan.trimmedMessage);
          return;
        }

        const canContinue =
          pendingNewThreadSubmissionRef.current === pending &&
          sameChatRunScope(noThreadScope, routeScopeRef.current);
        if (!canContinue) {
          refreshCreatedThreadList({ apiUrl, projectId, queryClient });
          return;
        }

        seedCreatedThreadCaches({
          apiUrl,
          projectId,
          queryClient,
          thread: createdThread,
        });
        refreshCreatedThreadList({ apiUrl, projectId, queryClient });
        requestThreadNavigation(createdThread.id);
        if (!submitHumanToThread(createdThread.id, submitPlan, context)) {
          logApiError(
            "Failed to start the new thread chat response",
            new Error(
              `Created thread ${createdThread.id} unexpectedly already has an active run.`,
            ),
          );
        }
      })();
      return true;
    },
    [
      apiUrl,
      captureWorkspaceHandoff,
      clearPendingNewThreadSubmission,
      onRestoreSubmittedText,
      projectId,
      queryClient,
      requestThreadNavigation,
      routeScopeRef,
      submitHumanToThread,
      threadId,
    ],
  );

  const rerun = useCallback(
    (assistantMessageId: string, context: ChatRunContext) => {
      const concreteThreadId = threadId;
      if (!concreteThreadId) return;

      const runScope: ThreadChatRunScope = {
        apiUrl,
        projectId,
        threadId: concreteThreadId,
      };
      const handle = tryStartThreadRun(runScope);
      if (!handle) return;
      const baselineTail = messageTailFingerprint(messages, assistantMessageId);
      setScopedActionError(null);
      void runAndSettleStream({
        context,
        handle,
        projection: "canonical-after-completion",
        recovery: {
          isCompleted: (canonicalMessages) =>
            baselineTail !== null &&
            messageTailFingerprint(canonicalMessages, assistantMessageId) ===
              null,
          retryRequest: (nextContext, signal) =>
            rerunChatMessage(
              apiUrl,
              concreteThreadId,
              assistantMessageId,
              nextContext,
              signal,
            ),
        },
        request: (nextContext, signal) =>
          rerunChatMessage(
            apiUrl,
            concreteThreadId,
            assistantMessageId,
            nextContext,
            signal,
          ),
      });
    },
    [
      apiUrl,
      messages,
      projectId,
      runAndSettleStream,
      threadId,
      tryStartThreadRun,
    ],
  );

  const fork = useCallback(
    (assistantMessageId: string) => {
      const sourceThreadId = threadId;
      if (!sourceThreadId || pendingChatForkRef.current) {
        return;
      }
      const sourceScope: ThreadChatRunScope = {
        apiUrl,
        projectId,
        threadId: sourceThreadId,
      };
      const pending: PendingChatFork = {
        assistantMessageId,
        scope: sourceScope,
      };
      pendingChatForkRef.current = pending;
      setPendingChatFork(pending);
      setScopedActionError(null);

      void forkChatThreadAtMessageForApi(
        apiUrl,
        sourceThreadId,
        assistantMessageId,
      )
        .then((forkedThread) => {
          queryClient.setQueryData<ChatThread>(
            queryKeys.chatThread(apiUrl, forkedThread.id),
            forkedThread,
          );
          upsertProjectThread(queryClient, { apiUrl, projectId }, forkedThread);
          refreshCreatedThreadList({ apiUrl, projectId, queryClient });
          if (sameChatRunScope(sourceScope, routeScopeRef.current)) {
            requestThreadNavigation(forkedThread.id);
          }
        })
        .catch((forkError) => {
          const nextError = toError(forkError);
          logApiError("Failed to fork conversation", nextError);
          if (sameChatRunScope(sourceScope, routeScopeRef.current)) {
            setScopedActionError({ error: nextError, scope: sourceScope });
          }
        })
        .finally(() => {
          if (pendingChatForkRef.current === pending) {
            pendingChatForkRef.current = null;
            setPendingChatFork((current) =>
              current === pending ? null : current,
            );
          }
        });
    },
    [
      apiUrl,
      projectId,
      queryClient,
      requestThreadNavigation,
      routeScopeRef,
      threadId,
    ],
  );

  const edit = useCallback(
    (
      humanMessageId: string,
      message: string,
      context: ChatRunContext,
      options: { selectionMutation?: ChatEditSelectionMutation } = {},
    ) => {
      const concreteThreadId = threadId;
      if (!concreteThreadId) return;
      const selectionMutation =
        options.selectionMutation ?? PRESERVE_CHAT_EDIT_SELECTION;
      const trimmedMessage = message.trim();
      if (!trimmedMessage) {
        return;
      }
      const savedSelectionDocumentId =
        messages.find(
          (candidate) =>
            candidate.id === humanMessageId && candidate.role === "user",
        )?.metadata?.selection?.document_id ?? null;
      const runScope: ThreadChatRunScope = {
        apiUrl,
        projectId,
        threadId: concreteThreadId,
      };
      const handle = tryStartThreadRun(runScope);
      if (!handle) return;
      const baselineTail = messageTailFingerprint(messages, humanMessageId);
      setScopedActionError(null);
      void runAndSettleStream({
        context,
        handle,
        projection: "canonical-after-completion",
        recovery: {
          isCompleted: (canonicalMessages) =>
            baselineTail !== null &&
            messageTailFingerprint(canonicalMessages, humanMessageId) !==
              baselineTail &&
            canonicalMessages.some(
              (message) =>
                message.id === humanMessageId &&
                message.role === "user" &&
                contentToString(message) === trimmedMessage,
            ) &&
            assistantFollowsHuman(canonicalMessages, humanMessageId),
          retryRequest: (nextContext, signal) =>
            editChatMessage(
              apiUrl,
              concreteThreadId,
              humanMessageId,
              trimmedMessage,
              nextContext,
              signal,
              selectionMutation,
            ),
        },
        request: (nextContext, signal) =>
          editChatMessage(
            apiUrl,
            concreteThreadId,
            humanMessageId,
            trimmedMessage,
            nextContext,
            signal,
            selectionMutation,
          ),
      }).finally(() => {
        const replacementSelectionDocumentId =
          selectionMutation.kind === "replace"
            ? selectionMutation.selection.document_id
            : null;
        for (const documentId of new Set([
          savedSelectionDocumentId,
          replacementSelectionDocumentId,
        ])) {
          refreshSubmittedAnchor(queryClient, apiUrl, documentId);
        }
      });
    },
    [
      apiUrl,
      messages,
      projectId,
      queryClient,
      runAndSettleStream,
      threadId,
      tryStartThreadRun,
    ],
  );

  return useMemo(
    () => ({
      canStop,
      edit,
      error,
      fork,
      isBusy,
      isLoading,
      messages,
      rerun,
      resetPendingNewThreadSubmission,
      stop,
      submit,
    }),
    [
      canStop,
      edit,
      error,
      fork,
      isBusy,
      isLoading,
      messages,
      rerun,
      resetPendingNewThreadSubmission,
      stop,
      submit,
    ],
  );
}

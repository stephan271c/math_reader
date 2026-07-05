"use client";

import { useCallback, useMemo, useRef, useState, type RefObject } from "react";
import type { QueryClient } from "@tanstack/react-query";

import { useLatestRef } from "@/hooks/use-latest-ref";
import {
  createProjectChatThreadForApi,
  streamChatRun,
  updateChatThreadWorkspaceStateForApi,
  type ChatThreadWorkspaceStateForApi,
} from "@/lib/chat-api";
import type { ChatRunContext } from "@/lib/chat-scope";
import type { ChatThread, Message } from "@/lib/chat-types";
import { logApiError } from "@/lib/frontend-logger";
import { queryKeys } from "@/lib/query-keys";
import {
  invalidateProjectThreads,
  upsertProjectThread,
} from "@/lib/thread-list-cache";
import {
  type FirstThreadWorkspaceHandoff,
  sameThreadWorkspaceState,
  threadWorkspaceStateWithSchemaVersion,
} from "@/lib/thread-workspace-state";
import type { SubmitAnchorPlan } from "@/sections/chat/run/chat-submit-anchor";
import {
  isAbortError,
  toError,
  type ChatStreamRequest,
} from "@/sections/chat/run/chat-stream-runner";
import { setThreadMessages } from "@/sections/chat/messages/chat-message-cache";
import {
  sameChatRunScope,
  type ActiveThreadChatRun,
  type ActiveChatRunStreamOwnership,
  type ChatRunStreamOwnership,
  type ChatRunResultOwnership,
  type ChatRunScope,
  type StartChatRunOptions,
  type ThreadChatRunScope,
} from "@/sections/chat/run/chat-run-lifecycle";
import type { SubmittedHumanMessage } from "@/sections/chat/messages/chat-message-transforms";

export type NoThreadChatRunScope = ChatRunScope & { threadId: null };

export type FirstThreadDraft = {
  error: Error | null;
  isLoading: boolean;
  messages: Message[];
  promotedThreadId: string | null;
  scope: NoThreadChatRunScope;
};

type FirstThreadCreateAttempt = {
  createController: AbortController;
  draft: FirstThreadDraft;
  submittedText: string;
};

type CreateAnchorForSubmittedMessage = (input: {
  ownership: ChatRunResultOwnership;
  submitAnchor: SubmitAnchorPlan;
}) => void;

type RunFirstThreadStream = (options: {
  context: ChatRunContext;
  ownership: ChatRunStreamOwnership;
  request: ChatStreamRequest;
}) => Promise<Error | null>;

type CaptureWorkspaceHandoff = () => FirstThreadWorkspaceHandoff | null;

type StartThreadRun = (
  scope: ThreadChatRunScope,
  options?: StartChatRunOptions,
) => ActiveThreadChatRun;

function seedCreatedThreadDetailCache({
  apiUrl,
  queryClient,
  thread,
}: {
  apiUrl: string;
  queryClient: QueryClient;
  thread: ChatThread;
}): void {
  queryClient.setQueryData<ChatThread>(
    queryKeys.chatThread(apiUrl, thread.id),
    (currentThread) => currentThread ?? thread,
  );
}

function patchInitialWorkspaceCache({
  apiUrl,
  expectedWorkspaceState,
  nextWorkspaceState,
  queryClient,
  thread,
}: {
  apiUrl: string;
  expectedWorkspaceState: ChatThreadWorkspaceStateForApi;
  nextWorkspaceState: ChatThreadWorkspaceStateForApi;
  queryClient: QueryClient;
  thread: ChatThread;
}): void {
  queryClient.setQueryData<ChatThread>(
    queryKeys.chatThread(apiUrl, thread.id),
    (currentThread) => {
      if (!currentThread) {
        return { ...thread, workspaceState: nextWorkspaceState };
      }
      if (
        !sameThreadWorkspaceState(
          currentThread.workspaceState,
          expectedWorkspaceState,
        )
      ) {
        return currentThread;
      }
      return { ...currentThread, workspaceState: nextWorkspaceState };
    },
  );
}

export function useFirstThreadSubmit({
  apiUrl,
  captureWorkspaceHandoff,
  createAnchorForSubmittedMessage,
  createRunResultOwnership,
  createRunStreamOwnership,
  failRun,
  finishRun,
  onRestoreSubmittedText,
  projectId,
  queryClient,
  requestThreadNavigation,
  runStream,
  startThreadRun,
  visibleScope,
  visibleScopeRef,
}: {
  apiUrl: string;
  captureWorkspaceHandoff?: CaptureWorkspaceHandoff;
  createAnchorForSubmittedMessage: CreateAnchorForSubmittedMessage;
  createRunResultOwnership: (
    run: ActiveThreadChatRun,
  ) => ChatRunResultOwnership;
  createRunStreamOwnership: (
    run: ActiveThreadChatRun,
  ) => ActiveChatRunStreamOwnership;
  failRun: (run: ActiveThreadChatRun, error: Error) => void;
  finishRun: (run: ActiveThreadChatRun) => void;
  onRestoreSubmittedText?: (text: string) => void;
  projectId: string;
  queryClient: QueryClient;
  requestThreadNavigation: (threadId: string | null) => void;
  runStream: RunFirstThreadStream;
  startThreadRun: StartThreadRun;
  visibleScope: ChatRunScope;
  visibleScopeRef: RefObject<ChatRunScope>;
}) {
  const [firstThreadDraft, setFirstThreadDraft] =
    useState<FirstThreadDraft | null>(null);
  const firstThreadDraftRef = useLatestRef(firstThreadDraft);
  const createAttemptsRef = useRef<Set<FirstThreadCreateAttempt>>(new Set());

  const visibleFirstThreadDraft = useMemo(
    () =>
      firstThreadDraft && sameChatRunScope(firstThreadDraft.scope, visibleScope)
        ? firstThreadDraft
        : null,
    [firstThreadDraft, visibleScope],
  );

  const createAttemptCanContinue = useCallback(
    (attempt: FirstThreadCreateAttempt) =>
      createAttemptsRef.current.has(attempt) &&
      !attempt.createController.signal.aborted,
    [],
  );

  const visibleDraftMatchesInitialDraft = useCallback(
    (draft: FirstThreadDraft) =>
      firstThreadDraftRef.current === draft &&
      sameChatRunScope(draft.scope, visibleScopeRef.current),
    [firstThreadDraftRef, visibleScopeRef],
  );

  const findPreCreateAttemptForDraft = useCallback(
    (draft: FirstThreadDraft) => {
      for (const attempt of createAttemptsRef.current) {
        if (attempt.draft === draft) {
          return attempt;
        }
      }
      return null;
    },
    [],
  );

  const clearDraftForThread = useCallback((threadId: string) => {
    setFirstThreadDraft((currentDraft) =>
      currentDraft?.promotedThreadId === threadId ? null : currentDraft,
    );
  }, []);

  const cleanupFirstThreadScope = useCallback(
    ({ cleanupScope }: { cleanupScope: ChatRunScope }) => {
      const currentDraft = firstThreadDraftRef.current;
      if (
        !currentDraft ||
        !sameChatRunScope(currentDraft.scope, cleanupScope)
      ) {
        return;
      }

      setFirstThreadDraft((draft) => (draft === currentDraft ? null : draft));
    },
    [firstThreadDraftRef],
  );

  const stopFirstThreadAttempt = useCallback(() => {
    const currentDraft = firstThreadDraftRef.current;
    if (
      !currentDraft ||
      !sameChatRunScope(currentDraft.scope, visibleScopeRef.current)
    ) {
      return false;
    }

    if (currentDraft.promotedThreadId) {
      return false;
    }

    const attempt = findPreCreateAttemptForDraft(currentDraft);
    if (!attempt) {
      return false;
    }

    createAttemptsRef.current.delete(attempt);
    attempt.createController.abort();
    setFirstThreadDraft((draft) => (draft === currentDraft ? null : draft));
    onRestoreSubmittedText?.(attempt.submittedText);
    requestThreadNavigation(null);
    return true;
  }, [
    firstThreadDraftRef,
    findPreCreateAttemptForDraft,
    onRestoreSubmittedText,
    requestThreadNavigation,
    visibleScopeRef,
  ]);

  const clearVisibleFirstThreadDraft = useCallback(() => {
    const currentDraft = firstThreadDraftRef.current;
    if (
      !currentDraft ||
      !sameChatRunScope(currentDraft.scope, visibleScopeRef.current)
    ) {
      return false;
    }

    const attempt = findPreCreateAttemptForDraft(currentDraft);
    if (attempt) {
      createAttemptsRef.current.delete(attempt);
      attempt.createController.abort();
    }
    setFirstThreadDraft((draft) => (draft === currentDraft ? null : draft));
    return true;
  }, [findPreCreateAttemptForDraft, firstThreadDraftRef, visibleScopeRef]);

  const detachVisibleFirstThreadSurface = useCallback(() => {
    const currentDraft = firstThreadDraftRef.current;
    if (
      !currentDraft ||
      !sameChatRunScope(currentDraft.scope, visibleScopeRef.current)
    ) {
      return false;
    }

    setFirstThreadDraft((draft) => (draft === currentDraft ? null : draft));
    return true;
  }, [firstThreadDraftRef, visibleScopeRef]);

  const submitFirstThread = useCallback(
    ({
      context,
      submitAnchor,
      submitPlan,
    }: {
      context: ChatRunContext;
      submitAnchor: SubmitAnchorPlan | null;
      submitPlan: SubmittedHumanMessage;
    }) => {
      const runScope: NoThreadChatRunScope = {
        apiUrl,
        projectId,
        threadId: null,
      };
      const workspaceHandoff = captureWorkspaceHandoff?.() ?? null;
      const capturedWorkspacePayload =
        workspaceHandoff?.scope.apiUrl === apiUrl &&
        workspaceHandoff.scope.projectId === projectId &&
        workspaceHandoff.scope.threadId === null
          ? workspaceHandoff.payload
          : null;

      const createController = new AbortController();
      const draft: FirstThreadDraft = {
        error: null,
        isLoading: true,
        messages: submitPlan.pendingMessages,
        promotedThreadId: null,
        scope: runScope,
      };
      const attempt: FirstThreadCreateAttempt = {
        createController,
        submittedText: submitPlan.trimmedMessage,
        draft,
      };
      createAttemptsRef.current.add(attempt);

      setFirstThreadDraft(draft);

      void (async () => {
        if (!createAttemptCanContinue(attempt)) {
          return;
        }

        try {
          const thread = await createProjectChatThreadForApi(
            apiUrl,
            projectId,
            submitPlan.trimmedMessage,
            createController.signal,
          );
          if (!createAttemptCanContinue(attempt)) {
            return;
          }
          createAttemptsRef.current.delete(attempt);

          const seededWorkspaceState = capturedWorkspacePayload
            ? threadWorkspaceStateWithSchemaVersion(capturedWorkspacePayload)
            : null;
          const threadForDetailCache = seededWorkspaceState
            ? {
                ...thread,
                workspaceState: seededWorkspaceState,
              }
            : thread;
          seedCreatedThreadDetailCache({
            apiUrl,
            queryClient,
            thread: threadForDetailCache,
          });
          upsertProjectThread(
            queryClient,
            {
              apiUrl,
              projectId,
            },
            threadForDetailCache,
          );
          setThreadMessages(
            queryClient,
            apiUrl,
            thread.id,
            submitPlan.pendingMessages,
          );

          void invalidateProjectThreads(queryClient, {
            apiUrl,
            projectId,
          }).catch((error) => {
            logApiError("Failed to refresh threads", error);
          });

          const threadScope: ThreadChatRunScope = {
            apiUrl,
            projectId,
            threadId: thread.id,
          };
          const threadRun = startThreadRun(threadScope, {
            blocksSameThreadSubmit: true,
            humanMessageId: submitPlan.humanMessage.id,
            onFailureDismissed: () => {
              clearDraftForThread(thread.id);
            },
            onUserStop: () => {
              onRestoreSubmittedText?.(submitPlan.trimmedMessage);
            },
          });
          const streamOwnership = createRunStreamOwnership(threadRun);
          const anchorOwnership = createRunResultOwnership(threadRun);
          const shouldNavigateToThread = visibleDraftMatchesInitialDraft(draft);
          setFirstThreadDraft((currentDraft) =>
            currentDraft === draft
              ? {
                  ...currentDraft,
                  promotedThreadId: thread.id,
                }
              : currentDraft,
          );

          if (capturedWorkspacePayload && seededWorkspaceState) {
            try {
              const persistedWorkspaceState =
                await updateChatThreadWorkspaceStateForApi(
                  apiUrl,
                  thread.id,
                  capturedWorkspacePayload,
                  streamOwnership.signal,
                );
              if (!streamOwnership.canApplyResult()) {
                return;
              }
              patchInitialWorkspaceCache({
                apiUrl,
                expectedWorkspaceState: seededWorkspaceState,
                nextWorkspaceState: persistedWorkspaceState,
                queryClient,
                thread,
              });
            } catch (error) {
              if (streamOwnership.signal.aborted) {
                return;
              }
              logApiError("Failed to persist initial thread workspace", error);
            }
            if (!streamOwnership.canApplyResult()) {
              return;
            }
          }

          if (shouldNavigateToThread) {
            requestThreadNavigation(thread.id);
          }
          if (
            submitAnchor &&
            streamOwnership.canApplyResult() &&
            !streamOwnership.signal.aborted
          ) {
            createAnchorForSubmittedMessage({
              ownership: anchorOwnership,
              submitAnchor,
            });
          }
          const streamError = await runStream({
            context,
            ownership: streamOwnership,
            request: (nextContext, signal) =>
              streamChatRun(
                apiUrl,
                thread.id,
                submitPlan.trimmedMessage,
                nextContext,
                submitPlan.humanMessage.id,
                signal,
              ),
          });
          if (!streamOwnership.canApplyResult()) {
            return;
          }
          if (streamError === null) {
            finishRun(threadRun);
          } else {
            failRun(threadRun, streamError);
          }
        } catch (error) {
          createAttemptsRef.current.delete(attempt);
          if (isAbortError(error) || !visibleDraftMatchesInitialDraft(draft)) {
            return;
          }
          const nextError = toError(error);
          logApiError("Chat request failed", error);
          setFirstThreadDraft((currentDraft) =>
            currentDraft === draft
              ? {
                  ...currentDraft,
                  error: nextError,
                  isLoading: false,
                }
              : currentDraft,
          );
        }
      })();
    },
    [
      apiUrl,
      captureWorkspaceHandoff,
      clearDraftForThread,
      createAnchorForSubmittedMessage,
      createAttemptCanContinue,
      createRunResultOwnership,
      createRunStreamOwnership,
      failRun,
      finishRun,
      onRestoreSubmittedText,
      projectId,
      queryClient,
      requestThreadNavigation,
      runStream,
      startThreadRun,
      visibleDraftMatchesInitialDraft,
    ],
  );

  return useMemo(
    () => ({
      clearVisibleFirstThreadDraft,
      cleanupFirstThreadScope,
      detachVisibleFirstThreadSurface,
      stopFirstThreadAttempt,
      submitFirstThread,
      visibleFirstThreadDraft,
    }),
    [
      clearVisibleFirstThreadDraft,
      cleanupFirstThreadScope,
      detachVisibleFirstThreadSurface,
      stopFirstThreadAttempt,
      submitFirstThread,
      visibleFirstThreadDraft,
    ],
  );
}

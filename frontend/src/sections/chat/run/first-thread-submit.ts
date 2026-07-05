"use client";

import { useCallback, useMemo, useRef, useState, type RefObject } from "react";
import type { QueryClient } from "@tanstack/react-query";

import { useLatestRef } from "@/hooks/use-latest-ref";
import {
  createProjectChatThreadForApi,
  streamChatRun,
  updateChatThreadWorkspaceStateForApi,
  type ChatThreadWorkspaceStateUpdateForApi,
} from "@/lib/chat-api";
import { setChatThreadDetailCache } from "@/hooks/use-server-state";
import type { ChatRunContext } from "@/lib/chat-scope";
import type { Message } from "@/lib/chat-types";
import { logApiError } from "@/lib/frontend-logger";
import { invalidateProjectThreads } from "@/lib/thread-list-cache";
import {
  cloneThreadWorkspacePayload,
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
  type AbortChatRunOptions,
  type ChatRunResultOwnership,
  type ChatRunReleaseReason,
  type ChatRunScope,
  type StartChatRunOptions,
  type ThreadChatRunScope,
} from "@/sections/chat/run/chat-run-lifecycle";
import type { SubmittedHumanMessage } from "@/sections/chat/messages/chat-message-transforms";

type NoThreadChatRunScope = ChatRunScope & { threadId: null };

export type FirstThreadDraft = {
  createdThreadId: string | null;
  error: Error | null;
  isLoading: boolean;
  messages: Message[];
  requestId: string;
  scope: NoThreadChatRunScope;
};

type FirstThreadAnchorOwner = {
  requestId: string;
  scope: ThreadChatRunScope;
};

type FirstThreadRunOwner = {
  requestId: string;
  run: ActiveThreadChatRun;
};

type FirstThreadLifecycle = {
  anchorOwner: FirstThreadAnchorOwner | null;
  createController: AbortController | null;
  currentRequestId: string | null;
  runOwner: FirstThreadRunOwner | null;
  submittedText: string | null;
};

type CreateAnchorForSubmittedMessage = (input: {
  ownership: ChatRunResultOwnership;
  submitAnchor: SubmitAnchorPlan;
}) => void;

type RunFirstThreadStream = (options: {
  context: ChatRunContext;
  ownership: ActiveChatRunStreamOwnership;
  request: ChatStreamRequest;
}) => Promise<Error | null>;

type StartRun = (
  scope: ThreadChatRunScope,
  options?: StartChatRunOptions,
) => ActiveThreadChatRun;

type AbortRun = (
  run: ActiveThreadChatRun,
  options?: AbortChatRunOptions,
) => ActiveThreadChatRun | null;

type CreateActiveRunStreamOwnership = (
  run: ActiveThreadChatRun,
) => ActiveChatRunStreamOwnership;

type CaptureWorkspaceState = () => ChatThreadWorkspaceStateUpdateForApi | null;

export function useFirstThreadSubmit({
  abortRun,
  apiUrl,
  captureWorkspaceState,
  createAnchorForSubmittedMessage,
  createActiveRunStreamOwnership,
  onRestoreSubmittedText,
  projectId,
  queryClient,
  requestThreadNavigation,
  runStream,
  startRun,
  visibleScope,
  visibleScopeRef,
}: {
  abortRun: AbortRun;
  apiUrl: string;
  captureWorkspaceState?: CaptureWorkspaceState;
  createAnchorForSubmittedMessage: CreateAnchorForSubmittedMessage;
  createActiveRunStreamOwnership: CreateActiveRunStreamOwnership;
  onRestoreSubmittedText?: (text: string) => void;
  projectId: string;
  queryClient: QueryClient;
  requestThreadNavigation: (threadId: string | null) => void;
  runStream: RunFirstThreadStream;
  startRun: StartRun;
  visibleScope: ChatRunScope;
  visibleScopeRef: RefObject<ChatRunScope>;
}) {
  const [firstThreadDraft, setFirstThreadDraft] =
    useState<FirstThreadDraft | null>(null);
  const firstThreadDraftRef = useLatestRef(firstThreadDraft);
  const firstThreadLifecycleRef = useRef<FirstThreadLifecycle>({
    anchorOwner: null,
    createController: null,
    currentRequestId: null,
    runOwner: null,
    submittedText: null,
  });
  const firstThreadRequestSequenceRef = useRef(0);

  const visibleFirstThreadDraft = useMemo(
    () =>
      firstThreadDraft && sameChatRunScope(firstThreadDraft.scope, visibleScope)
        ? firstThreadDraft
        : null,
    [firstThreadDraft, visibleScope],
  );

  const clearFirstThreadAnchorOwner = useCallback((requestId: string) => {
    const lifecycle = firstThreadLifecycleRef.current;
    if (lifecycle.anchorOwner?.requestId === requestId) {
      lifecycle.anchorOwner = null;
    }
  }, []);

  const clearFirstThreadRequest = useCallback(
    (
      requestId: string,
      {
        clearDraft,
      }: {
        clearDraft: boolean;
      },
    ) => {
      const lifecycle = firstThreadLifecycleRef.current;
      if (lifecycle.currentRequestId !== requestId) {
        return false;
      }
      lifecycle.currentRequestId = null;
      lifecycle.createController?.abort();
      lifecycle.createController = null;
      lifecycle.submittedText = null;
      if (clearDraft) {
        setFirstThreadDraft((currentDraft) =>
          currentDraft?.requestId === requestId ? null : currentDraft,
        );
      }
      return true;
    },
    [],
  );

  const clearFirstThreadRunOwner = useCallback((requestId: string) => {
    const lifecycle = firstThreadLifecycleRef.current;
    if (lifecycle.runOwner?.requestId === requestId) {
      lifecycle.runOwner = null;
    }
  }, []);

  const clearFirstThreadRunAndAnchorOwner = useCallback(
    (requestId: string) => {
      clearFirstThreadRunOwner(requestId);
      clearFirstThreadAnchorOwner(requestId);
    },
    [clearFirstThreadAnchorOwner, clearFirstThreadRunOwner],
  );

  const releaseFirstThreadRunOwner = useCallback(
    (requestId: string, reason: ChatRunReleaseReason) => {
      if (reason === "finish" || reason === "failure") {
        clearFirstThreadRunOwner(requestId);
        return;
      }
      clearFirstThreadRunAndAnchorOwner(requestId);
    },
    [clearFirstThreadRunAndAnchorOwner, clearFirstThreadRunOwner],
  );

  const dismissFailedFirstThreadRun = useCallback(
    (requestId: string) => {
      clearFirstThreadAnchorOwner(requestId);
      const clearedRequest = clearFirstThreadRequest(requestId, {
        clearDraft: true,
      });
      if (!clearedRequest) {
        setFirstThreadDraft((currentDraft) =>
          currentDraft?.requestId === requestId ? null : currentDraft,
        );
      }
    },
    [clearFirstThreadAnchorOwner, clearFirstThreadRequest],
  );

  const createFirstThreadAnchorOwnership = useCallback(
    (requestId: string, scope: ThreadChatRunScope): ChatRunResultOwnership => ({
      canApplyResult: () => {
        const firstThreadAnchorOwner =
          firstThreadLifecycleRef.current.anchorOwner;
        return (
          firstThreadAnchorOwner !== null &&
          firstThreadAnchorOwner.requestId === requestId &&
          sameChatRunScope(firstThreadAnchorOwner.scope, scope)
        );
      },
      scope,
    }),
    [],
  );

  const cleanupFirstThreadScope = useCallback(
    ({ cleanupScope }: { cleanupScope: ChatRunScope }) => {
      const currentDraft = firstThreadDraftRef.current;
      const firstThreadAnchorOwner =
        firstThreadLifecycleRef.current.anchorOwner;
      if (
        firstThreadAnchorOwner &&
        sameChatRunScope(firstThreadAnchorOwner.scope, cleanupScope) &&
        !sameChatRunScope(firstThreadAnchorOwner.scope, visibleScopeRef.current)
      ) {
        clearFirstThreadAnchorOwner(firstThreadAnchorOwner.requestId);
      }

      if (
        !currentDraft ||
        !sameChatRunScope(currentDraft.scope, cleanupScope)
      ) {
        return;
      }

      if (
        firstThreadLifecycleRef.current.currentRequestId ===
        currentDraft.requestId
      ) {
        const firstThreadAnchorOwner =
          firstThreadLifecycleRef.current.anchorOwner;
        if (
          firstThreadAnchorOwner?.requestId === currentDraft.requestId &&
          sameChatRunScope(
            firstThreadAnchorOwner.scope,
            visibleScopeRef.current,
          )
        ) {
          setFirstThreadDraft((draft) =>
            draft?.requestId === currentDraft.requestId ? null : draft,
          );
          return;
        }
        if (
          firstThreadAnchorOwner?.requestId === currentDraft.requestId &&
          !sameChatRunScope(
            firstThreadAnchorOwner.scope,
            visibleScopeRef.current,
          )
        ) {
          clearFirstThreadAnchorOwner(currentDraft.requestId);
        }
        clearFirstThreadRequest(currentDraft.requestId, {
          clearDraft: true,
        });
        return;
      }

      const latestFirstThreadAnchorOwner =
        firstThreadLifecycleRef.current.anchorOwner;
      if (
        latestFirstThreadAnchorOwner?.requestId === currentDraft.requestId &&
        !sameChatRunScope(
          latestFirstThreadAnchorOwner.scope,
          visibleScopeRef.current,
        )
      ) {
        clearFirstThreadAnchorOwner(currentDraft.requestId);
      }

      setFirstThreadDraft((draft) =>
        draft?.requestId === currentDraft.requestId ? null : draft,
      );
    },
    [
      clearFirstThreadAnchorOwner,
      clearFirstThreadRequest,
      firstThreadDraftRef,
      visibleScopeRef,
    ],
  );

  const stopFirstThreadAttempt = useCallback(() => {
    const lifecycle = firstThreadLifecycleRef.current;
    const requestId = lifecycle.currentRequestId;

    if (!requestId) {
      return false;
    }

    const submittedText = lifecycle.submittedText;
    if (submittedText === null) {
      return false;
    }

    const runOwner = lifecycle.runOwner;
    const runOwnership =
      runOwner?.requestId === requestId
        ? createActiveRunStreamOwnership(runOwner.run)
        : null;
    if (runOwner && runOwnership?.canApplyResult()) {
      const stoppedRun = abortRun(runOwner.run, { userStop: true });
      if (stoppedRun) {
        return true;
      }
    }

    clearFirstThreadRequest(requestId, { clearDraft: true });
    clearFirstThreadAnchorOwner(requestId);
    onRestoreSubmittedText?.(submittedText);
    requestThreadNavigation(null);
    return true;
  }, [
    abortRun,
    clearFirstThreadAnchorOwner,
    clearFirstThreadRequest,
    createActiveRunStreamOwnership,
    onRestoreSubmittedText,
    requestThreadNavigation,
  ]);

  const clearVisibleFirstThreadDraft = useCallback(() => {
    const currentDraft = firstThreadDraftRef.current;
    if (
      !currentDraft ||
      !sameChatRunScope(currentDraft.scope, visibleScopeRef.current)
    ) {
      return false;
    }

    const { requestId } = currentDraft;
    const clearedRequest = clearFirstThreadRequest(requestId, {
      clearDraft: true,
    });
    clearFirstThreadRunAndAnchorOwner(requestId);
    if (!clearedRequest) {
      setFirstThreadDraft((draft) =>
        draft?.requestId === requestId ? null : draft,
      );
    }
    return true;
  }, [
    clearFirstThreadRequest,
    clearFirstThreadRunAndAnchorOwner,
    firstThreadDraftRef,
    visibleScopeRef,
  ]);

  const supersedeFirstThreadAttempt = useCallback(() => {
    const lifecycle = firstThreadLifecycleRef.current;
    const requestId = lifecycle.currentRequestId;
    if (!requestId) {
      return false;
    }

    const runOwner = lifecycle.runOwner;
    const runOwnership =
      runOwner?.requestId === requestId
        ? createActiveRunStreamOwnership(runOwner.run)
        : null;
    if (runOwner && runOwnership?.canApplyResult()) {
      abortRun(runOwner.run);
    } else {
      clearFirstThreadRunAndAnchorOwner(requestId);
    }
    clearFirstThreadRequest(requestId, { clearDraft: false });
    return true;
  }, [
    abortRun,
    clearFirstThreadRequest,
    clearFirstThreadRunAndAnchorOwner,
    createActiveRunStreamOwnership,
  ]);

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
      const capturedWorkspaceState = captureWorkspaceState?.();
      const capturedWorkspacePayload = capturedWorkspaceState
        ? cloneThreadWorkspacePayload(capturedWorkspaceState)
        : null;

      if (supersedeFirstThreadAttempt()) {
        requestThreadNavigation(null);
      }
      const createController = new AbortController();
      const requestId = String(++firstThreadRequestSequenceRef.current);
      const lifecycle = firstThreadLifecycleRef.current;
      lifecycle.currentRequestId = requestId;
      lifecycle.createController = createController;
      lifecycle.submittedText = submitPlan.trimmedMessage;

      setFirstThreadDraft({
        createdThreadId: null,
        error: null,
        isLoading: true,
        messages: submitPlan.pendingMessages,
        requestId,
        scope: runScope,
      });

      void (async () => {
        if (
          firstThreadLifecycleRef.current.currentRequestId !== requestId ||
          !sameChatRunScope(visibleScopeRef.current, runScope)
        ) {
          return;
        }

        try {
          const thread = await createProjectChatThreadForApi(
            apiUrl,
            projectId,
            submitPlan.trimmedMessage,
            createController.signal,
          );
          if (
            firstThreadLifecycleRef.current.currentRequestId !== requestId ||
            createController.signal.aborted ||
            !sameChatRunScope(visibleScopeRef.current, runScope)
          ) {
            return;
          }

          if (
            firstThreadLifecycleRef.current.createController ===
            createController
          ) {
            firstThreadLifecycleRef.current.createController = null;
          }

          let threadForDetailCache = capturedWorkspacePayload
            ? {
                ...thread,
                workspaceState: threadWorkspaceStateWithSchemaVersion(
                  capturedWorkspacePayload,
                ),
              }
            : thread;
          if (capturedWorkspacePayload) {
            try {
              const persistedWorkspaceState =
                await updateChatThreadWorkspaceStateForApi(
                  apiUrl,
                  thread.id,
                  capturedWorkspacePayload,
                  createController.signal,
                );
              if (
                firstThreadLifecycleRef.current.currentRequestId !==
                  requestId ||
                createController.signal.aborted ||
                !sameChatRunScope(visibleScopeRef.current, runScope)
              ) {
                return;
              }
              threadForDetailCache = {
                ...threadForDetailCache,
                workspaceState: persistedWorkspaceState,
              };
            } catch (error) {
              if (createController.signal.aborted) {
                return;
              }
              logApiError("Failed to persist initial thread workspace", error);
            }
            if (
              firstThreadLifecycleRef.current.currentRequestId !== requestId ||
              !sameChatRunScope(visibleScopeRef.current, runScope)
            ) {
              return;
            }
          }

          setChatThreadDetailCache(queryClient, apiUrl, threadForDetailCache);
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
          setFirstThreadDraft((currentDraft) =>
            currentDraft?.requestId === requestId
              ? { ...currentDraft, createdThreadId: thread.id }
              : currentDraft,
          );

          const threadScope: ThreadChatRunScope = {
            apiUrl,
            projectId,
            threadId: thread.id,
          };

          const submittedText = firstThreadLifecycleRef.current.submittedText;
          const threadRun = startRun(threadScope, {
            onFailureDismissed: () => {
              dismissFailedFirstThreadRun(requestId);
            },
            onRelease: (reason) => {
              releaseFirstThreadRunOwner(requestId, reason);
            },
            onUserStop: () => {
              clearFirstThreadRequest(requestId, { clearDraft: true });
              onRestoreSubmittedText?.(
                submittedText ?? submitPlan.trimmedMessage,
              );
              requestThreadNavigation(null);
            },
          });
          firstThreadLifecycleRef.current.runOwner = {
            requestId,
            run: threadRun,
          };
          firstThreadLifecycleRef.current.anchorOwner = {
            requestId,
            scope: threadScope,
          };
          const streamOwnership = createActiveRunStreamOwnership(threadRun);
          const anchorOwnership = createFirstThreadAnchorOwnership(
            requestId,
            threadScope,
          );

          requestThreadNavigation(thread.id);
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
          if (firstThreadLifecycleRef.current.currentRequestId === requestId) {
            if (sameChatRunScope(visibleScopeRef.current, runScope)) {
              setFirstThreadDraft((currentDraft) =>
                currentDraft?.requestId === requestId
                  ? { ...currentDraft, error: streamError, isLoading: false }
                  : currentDraft,
              );
            }
            if (streamError === null) {
              clearFirstThreadRequest(requestId, { clearDraft: false });
            }
          }
        } catch (error) {
          if (isAbortError(error)) {
            clearFirstThreadRequest(requestId, { clearDraft: true });
            return;
          }
          if (
            firstThreadLifecycleRef.current.currentRequestId !== requestId ||
            !sameChatRunScope(visibleScopeRef.current, runScope)
          ) {
            return;
          }
          const nextError = toError(error);
          logApiError("Chat request failed", error);
          clearFirstThreadRequest(requestId, { clearDraft: false });
          setFirstThreadDraft((currentDraft) =>
            currentDraft?.requestId === requestId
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
      captureWorkspaceState,
      clearFirstThreadRequest,
      createAnchorForSubmittedMessage,
      createActiveRunStreamOwnership,
      createFirstThreadAnchorOwnership,
      dismissFailedFirstThreadRun,
      onRestoreSubmittedText,
      projectId,
      queryClient,
      requestThreadNavigation,
      releaseFirstThreadRunOwner,
      runStream,
      startRun,
      supersedeFirstThreadAttempt,
      visibleScopeRef,
    ],
  );

  return useMemo(
    () => ({
      clearVisibleFirstThreadDraft,
      cleanupFirstThreadScope,
      stopFirstThreadAttempt,
      submitFirstThread,
      visibleFirstThreadDraft,
    }),
    [
      clearVisibleFirstThreadDraft,
      cleanupFirstThreadScope,
      stopFirstThreadAttempt,
      submitFirstThread,
      visibleFirstThreadDraft,
    ],
  );
}

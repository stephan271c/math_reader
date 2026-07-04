"use client";

import { useCallback, useMemo, useRef, useState, type RefObject } from "react";
import type { QueryClient } from "@tanstack/react-query";

import { useLatestRef } from "@/hooks/use-latest-ref";
import type { ThreadWorkspaceHandoff } from "@/sections/pdf-viewer/workspace/thread-workspace-handoff";
import {
  createProjectChatThreadForApi,
  streamChatRun,
  updateChatThreadWorkspaceStateForApi,
  type ChatThreadWorkspaceStateUpdateForApi,
} from "@/lib/chat-api";
import type { ChatRunContext } from "@/lib/chat-scope";
import type { Message } from "@/lib/chat-types";
import { logApiError } from "@/lib/frontend-logger";
import { queryKeys } from "@/lib/query-keys";
import { upsertProjectThread } from "@/lib/thread-list-cache";
import type { SubmitAnchorPlan } from "@/sections/chat/api/chat-submit-anchor";
import {
  isAbortError,
  toError,
  type ChatStreamRequest,
} from "@/sections/chat/api/chat-stream-runner";
import { setThreadMessages } from "@/sections/chat/cache/chat-message-cache";
import {
  sameChatRunScope,
  type ActiveThreadChatRun,
  type AbortChatRunOptions,
  type ChatRunReleaseReason,
  type ChatRunScope,
  type StartChatRunOptions,
  type ThreadChatRunScope,
} from "@/sections/chat/hooks/use-active-chat-run";
import type { SubmittedHumanMessage } from "@/sections/chat/transforms/chat-message-transforms";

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

type CreateAnchorForSubmittedMessage = (input: {
  canHandleResult: () => boolean;
  scope: ThreadChatRunScope;
  submitAnchor: SubmitAnchorPlan;
}) => void;

type RunFirstThreadStream = (options: {
  context: ChatRunContext;
  request: ChatStreamRequest;
  run: ActiveThreadChatRun;
}) => Promise<Error | null>;

type StartRun = (
  scope: ThreadChatRunScope,
  options?: StartChatRunOptions,
) => ActiveThreadChatRun;

type AbortRun = (
  run: ActiveThreadChatRun,
  options?: AbortChatRunOptions,
) => ActiveThreadChatRun | null;

type CaptureWorkspaceState = () => ChatThreadWorkspaceStateUpdateForApi | null;

function workspaceStateWithSchemaVersion(
  workspaceState: ChatThreadWorkspaceStateUpdateForApi,
) {
  return {
    ...workspaceState,
    schemaVersion: 1 as const,
  };
}

export function useFirstThreadSubmit({
  abortRun,
  apiUrl,
  captureWorkspaceState,
  createAnchorForSubmittedMessage,
  isRunCurrent,
  onRestoreSubmittedText,
  projectId,
  queryClient,
  recordThreadWorkspaceHandoff,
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
  isRunCurrent: (run: ActiveThreadChatRun) => boolean;
  onRestoreSubmittedText?: (text: string) => void;
  projectId: string;
  queryClient: QueryClient;
  recordThreadWorkspaceHandoff?: (handoff: ThreadWorkspaceHandoff) => void;
  requestThreadNavigation: (threadId: string | null) => void;
  runStream: RunFirstThreadStream;
  startRun: StartRun;
  visibleScope: ChatRunScope;
  visibleScopeRef: RefObject<ChatRunScope>;
}) {
  const [firstThreadDraft, setFirstThreadDraft] =
    useState<FirstThreadDraft | null>(null);
  const firstThreadDraftRef = useLatestRef(firstThreadDraft);
  const currentFirstThreadRequestIdRef = useRef<string | null>(null);
  const firstThreadCreateControllerRef = useRef<AbortController | null>(null);
  const firstThreadAnchorOwnerRef = useRef<FirstThreadAnchorOwner | null>(null);
  const firstThreadRunOwnerRef = useRef<FirstThreadRunOwner | null>(null);
  const firstThreadRequestSequenceRef = useRef(0);
  const firstThreadSubmittedTextRef = useRef<string | null>(null);

  const visibleFirstThreadDraft = useMemo(
    () =>
      firstThreadDraft && sameChatRunScope(firstThreadDraft.scope, visibleScope)
        ? firstThreadDraft
        : null,
    [firstThreadDraft, visibleScope],
  );

  const clearFirstThreadAnchorOwner = useCallback((requestId: string) => {
    if (firstThreadAnchorOwnerRef.current?.requestId === requestId) {
      firstThreadAnchorOwnerRef.current = null;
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
      if (currentFirstThreadRequestIdRef.current !== requestId) {
        return false;
      }
      currentFirstThreadRequestIdRef.current = null;
      firstThreadCreateControllerRef.current?.abort();
      firstThreadCreateControllerRef.current = null;
      firstThreadSubmittedTextRef.current = null;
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
    if (firstThreadRunOwnerRef.current?.requestId === requestId) {
      firstThreadRunOwnerRef.current = null;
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
      clearFirstThreadRunOwner(requestId);
      if (reason === "finish" || reason === "failure") {
        return;
      }
      clearFirstThreadAnchorOwner(requestId);
    },
    [clearFirstThreadAnchorOwner, clearFirstThreadRunOwner],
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

  const canHandleFirstThreadAnchorResult = useCallback(
    (requestId: string, scope: ThreadChatRunScope) => () => {
      const firstThreadAnchorOwner = firstThreadAnchorOwnerRef.current;
      return (
        firstThreadAnchorOwner !== null &&
        firstThreadAnchorOwner.requestId === requestId &&
        sameChatRunScope(firstThreadAnchorOwner.scope, scope)
      );
    },
    [],
  );

  const cleanupFirstThreadScope = useCallback(
    ({ cleanupScope }: { cleanupScope: ChatRunScope }) => {
      const currentDraft = firstThreadDraftRef.current;
      const firstThreadAnchorOwner = firstThreadAnchorOwnerRef.current;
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

      if (currentFirstThreadRequestIdRef.current === currentDraft.requestId) {
        const firstThreadAnchorOwner = firstThreadAnchorOwnerRef.current;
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

      const latestFirstThreadAnchorOwner = firstThreadAnchorOwnerRef.current;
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
    const requestId = currentFirstThreadRequestIdRef.current;

    if (!requestId) {
      return false;
    }

    const submittedText = firstThreadSubmittedTextRef.current;
    if (submittedText === null) {
      return false;
    }

    const runOwner = firstThreadRunOwnerRef.current;
    if (runOwner?.requestId === requestId && isRunCurrent(runOwner.run)) {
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
    isRunCurrent,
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
    const requestId = currentFirstThreadRequestIdRef.current;
    if (!requestId) {
      return false;
    }

    const runOwner = firstThreadRunOwnerRef.current;
    if (runOwner?.requestId === requestId && isRunCurrent(runOwner.run)) {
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
    isRunCurrent,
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

      if (supersedeFirstThreadAttempt()) {
        requestThreadNavigation(null);
      }
      const createController = new AbortController();
      const requestId = String(++firstThreadRequestSequenceRef.current);
      currentFirstThreadRequestIdRef.current = requestId;
      firstThreadCreateControllerRef.current = createController;
      firstThreadSubmittedTextRef.current = submitPlan.trimmedMessage;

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
          currentFirstThreadRequestIdRef.current !== requestId ||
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
            currentFirstThreadRequestIdRef.current !== requestId ||
            createController.signal.aborted ||
            !sameChatRunScope(visibleScopeRef.current, runScope)
          ) {
            return;
          }

          if (firstThreadCreateControllerRef.current === createController) {
            firstThreadCreateControllerRef.current = null;
          }

          const capturedWorkspaceState = captureWorkspaceState?.() ?? null;
          let threadForCache = thread;
          let seedPersistenceSignature = false;
          if (capturedWorkspaceState) {
            threadForCache = {
              ...threadForCache,
              workspaceState: workspaceStateWithSchemaVersion(
                capturedWorkspaceState,
              ),
            };
            try {
              const persistedWorkspaceState =
                await updateChatThreadWorkspaceStateForApi(
                  apiUrl,
                  thread.id,
                  capturedWorkspaceState,
                  createController.signal,
                );
              if (
                currentFirstThreadRequestIdRef.current !== requestId ||
                createController.signal.aborted ||
                !sameChatRunScope(visibleScopeRef.current, runScope)
              ) {
                return;
              }
              seedPersistenceSignature = true;
              threadForCache = {
                ...threadForCache,
                workspaceState: persistedWorkspaceState,
              };
            } catch (error) {
              if (createController.signal.aborted) {
                return;
              }
              logApiError("Failed to persist initial thread workspace", error);
            }
            recordThreadWorkspaceHandoff?.({
              apiUrl,
              projectId: thread.project_id,
              seedPersistenceSignature,
              threadId: thread.id,
              workspaceState: capturedWorkspaceState,
            });
          }

          queryClient.setQueryData(
            queryKeys.chatThread(apiUrl, thread.id),
            threadForCache,
          );
          upsertProjectThread(
            queryClient,
            { apiUrl, projectId },
            threadForCache,
          );
          setThreadMessages(
            queryClient,
            apiUrl,
            thread.id,
            submitPlan.pendingMessages,
          );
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

          const submittedText = firstThreadSubmittedTextRef.current;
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
          firstThreadRunOwnerRef.current = {
            requestId,
            run: threadRun,
          };
          firstThreadAnchorOwnerRef.current = {
            requestId,
            scope: threadScope,
          };

          requestThreadNavigation(thread.id);
          if (
            submitAnchor &&
            isRunCurrent(threadRun) &&
            !threadRun.controller.signal.aborted
          ) {
            createAnchorForSubmittedMessage({
              canHandleResult: canHandleFirstThreadAnchorResult(
                requestId,
                threadScope,
              ),
              scope: threadScope,
              submitAnchor,
            });
          }
          const streamError = await runStream({
            context,
            request: (nextContext, signal) =>
              streamChatRun(
                apiUrl,
                thread.id,
                submitPlan.trimmedMessage,
                nextContext,
                submitPlan.humanMessage.id,
                signal,
              ),
            run: threadRun,
          });
          if (currentFirstThreadRequestIdRef.current === requestId) {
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
            currentFirstThreadRequestIdRef.current !== requestId ||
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
      canHandleFirstThreadAnchorResult,
      captureWorkspaceState,
      clearFirstThreadRequest,
      createAnchorForSubmittedMessage,
      dismissFailedFirstThreadRun,
      isRunCurrent,
      onRestoreSubmittedText,
      projectId,
      queryClient,
      recordThreadWorkspaceHandoff,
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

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
import type { ChatThread, Message } from "@/lib/chat-types";
import { logApiError } from "@/lib/frontend-logger";
import { queryKeys } from "@/lib/query-keys";
import { invalidateProjectThreads } from "@/lib/thread-list-cache";
import {
  clearThreadWorkspaceStatePendingPersistence,
  cloneThreadWorkspacePayload,
  markThreadWorkspaceStateAsPendingPersistence,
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

type FirstThreadWorkspaceCacheOwnerReleaseOptions = {
  clearPendingPersistence?: boolean;
};

type FirstThreadWorkspaceCacheOwner = {
  release: (options?: FirstThreadWorkspaceCacheOwnerReleaseOptions) => void;
  requestId: string;
  scope: ThreadChatRunScope;
};

type FirstThreadLifecycle = {
  anchorOwner: FirstThreadAnchorOwner | null;
  createController: AbortController | null;
  currentRequestId: string | null;
  runOwner: FirstThreadRunOwner | null;
  submittedText: string | null;
  workspaceCacheOwner: FirstThreadWorkspaceCacheOwner | null;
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
    workspaceCacheOwner: null,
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

  const releaseFirstThreadWorkspaceCacheOwner = useCallback(
    (requestId: string) => {
      const lifecycle = firstThreadLifecycleRef.current;
      if (lifecycle.workspaceCacheOwner?.requestId !== requestId) {
        return;
      }
      const { release } = lifecycle.workspaceCacheOwner;
      lifecycle.workspaceCacheOwner = null;
      release({ clearPendingPersistence: true });
    },
    [],
  );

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
        releaseFirstThreadWorkspaceCacheOwner(requestId);
      }
      if (clearDraft) {
        setFirstThreadDraft((currentDraft) =>
          currentDraft?.requestId === requestId ? null : currentDraft,
        );
      }
      return true;
    },
    [releaseFirstThreadWorkspaceCacheOwner],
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
      releaseFirstThreadWorkspaceCacheOwner(requestId);
    },
    [
      clearFirstThreadAnchorOwner,
      clearFirstThreadRunOwner,
      releaseFirstThreadWorkspaceCacheOwner,
    ],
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

  const replaceFirstThreadWorkspaceCacheOwner = useCallback(
    (owner: FirstThreadWorkspaceCacheOwner) => {
      const lifecycle = firstThreadLifecycleRef.current;
      const previousOwner = lifecycle.workspaceCacheOwner;
      if (previousOwner) {
        lifecycle.workspaceCacheOwner = null;
        previousOwner.release({ clearPendingPersistence: true });
      }
      lifecycle.workspaceCacheOwner = owner;
    },
    [],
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

  const preserveCreatedThreadWorkspaceCacheUntilSelectedThreadRefetch =
    useCallback(
      ({
        requestId,
        thread,
      }: {
        requestId: string;
        thread: ChatThread;
      }): FirstThreadWorkspaceCacheOwner => {
        const queryKey = queryKeys.chatThread(apiUrl, thread.id);
        let released = false;
        let unsubscribe: () => void = () => undefined;

        const release = ({
          clearPendingPersistence = false,
        }: FirstThreadWorkspaceCacheOwnerReleaseOptions = {}) => {
          if (clearPendingPersistence) {
            clearThreadWorkspaceStatePendingPersistence({
              apiUrl,
              threadId: thread.id,
            });
          }
          if (released) {
            return;
          }
          released = true;
          unsubscribe();
        };

        unsubscribe = queryClient.getQueryCache().subscribe((event) => {
          if (released || event.type !== "updated") {
            return;
          }
          if (event.action.type !== "success" || event.action.manual === true) {
            return;
          }
          const updatedKey = event.query.queryKey;
          if (
            !Array.isArray(updatedKey) ||
            updatedKey.length !== queryKey.length ||
            updatedKey.some((value, index) => value !== queryKey[index])
          ) {
            return;
          }

          const visibleScope = visibleScopeRef.current;
          if (
            visibleScope.apiUrl !== apiUrl ||
            visibleScope.projectId !== projectId
          ) {
            release();
            return;
          }
          if (visibleScope.threadId === null) {
            return;
          }
          if (visibleScope.threadId !== thread.id) {
            release();
            return;
          }

          const currentThread = queryClient.getQueryData<ChatThread>(queryKey);
          if (
            currentThread &&
            sameThreadWorkspaceState(
              currentThread.workspaceState,
              thread.workspaceState,
            )
          ) {
            release();
            return;
          }
          release();
          setChatThreadDetailCache(queryClient, apiUrl, {
            ...(currentThread ?? thread),
            workspaceState: thread.workspaceState,
          });
        });

        return {
          release,
          requestId,
          scope: { apiUrl, projectId, threadId: thread.id },
        };
      },
      [apiUrl, projectId, queryClient, visibleScopeRef],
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

      const firstThreadWorkspaceCacheOwner =
        firstThreadLifecycleRef.current.workspaceCacheOwner;
      if (
        firstThreadWorkspaceCacheOwner &&
        sameChatRunScope(firstThreadWorkspaceCacheOwner.scope, cleanupScope) &&
        !sameChatRunScope(
          firstThreadWorkspaceCacheOwner.scope,
          visibleScopeRef.current,
        )
      ) {
        releaseFirstThreadWorkspaceCacheOwner(
          firstThreadWorkspaceCacheOwner.requestId,
        );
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
      releaseFirstThreadWorkspaceCacheOwner,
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

          let threadForDetailCache = thread;
          let pendingWorkspaceThreadId: string | null = null;
          const clearPendingCapturedWorkspace = () => {
            if (!pendingWorkspaceThreadId) {
              return;
            }
            clearThreadWorkspaceStatePendingPersistence({
              apiUrl,
              threadId: pendingWorkspaceThreadId,
            });
            pendingWorkspaceThreadId = null;
          };
          if (capturedWorkspacePayload) {
            pendingWorkspaceThreadId = thread.id;
            threadForDetailCache = {
              ...threadForDetailCache,
              workspaceState: markThreadWorkspaceStateAsPendingPersistence({
                apiUrl,
                state: threadWorkspaceStateWithSchemaVersion(
                  capturedWorkspacePayload,
                ),
                threadId: thread.id,
              }),
            };
            try {
              const persistedWorkspaceState =
                await updateChatThreadWorkspaceStateForApi(
                  apiUrl,
                  thread.id,
                  capturedWorkspacePayload,
                  createController.signal,
                );
              clearPendingCapturedWorkspace();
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
                clearPendingCapturedWorkspace();
                return;
              }
              logApiError("Failed to persist initial thread workspace", error);
            }
            if (
              firstThreadLifecycleRef.current.currentRequestId !== requestId ||
              !sameChatRunScope(visibleScopeRef.current, runScope)
            ) {
              clearPendingCapturedWorkspace();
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

          if (capturedWorkspacePayload) {
            replaceFirstThreadWorkspaceCacheOwner(
              preserveCreatedThreadWorkspaceCacheUntilSelectedThreadRefetch({
                requestId,
                thread: threadForDetailCache,
              }),
            );
          }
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
      replaceFirstThreadWorkspaceCacheOwner,
      runStream,
      startRun,
      supersedeFirstThreadAttempt,
      visibleScopeRef,
      preserveCreatedThreadWorkspaceCacheUntilSelectedThreadRefetch,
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

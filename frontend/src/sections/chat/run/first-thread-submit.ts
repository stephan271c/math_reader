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
  type ChatRunReleaseReason,
  type ChatRunResultOwnership,
  type ChatRunScope,
  type StartChatRunOptions,
  type ThreadChatRunScope,
} from "@/sections/chat/run/chat-run-lifecycle";
import {
  activeFirstThreadAnchor,
  createFirstThreadAnchorOwnership,
  createFirstThreadLifecycle,
  currentFirstThreadOwner,
  currentFirstThreadOwnerForRequest,
  firstThreadCreationCanContinue,
  firstThreadDraftCanBePublished,
  firstThreadOwnerHasActiveRequest,
  firstThreadOwnerRequestId,
  firstThreadOwnerRun,
  firstThreadOwnerSubmittedText,
  promoteFirstThreadOwner,
  releaseFirstThreadOwner,
  releaseFirstThreadRun,
  retireFirstThreadAnchor,
  startFirstThreadOwner,
  type FirstThreadOwner,
  type NoThreadChatRunScope,
} from "@/sections/chat/run/first-thread-lifecycle";
import type { SubmittedHumanMessage } from "@/sections/chat/messages/chat-message-transforms";

export type FirstThreadDraft = {
  createdThreadId: string | null;
  error: Error | null;
  isLoading: boolean;
  messages: Message[];
  requestId: string;
  scope: NoThreadChatRunScope;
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
  const firstThreadLifecycleRef = useRef(createFirstThreadLifecycle());

  const visibleFirstThreadDraft = useMemo(
    () =>
      firstThreadDraft && sameChatRunScope(firstThreadDraft.scope, visibleScope)
        ? firstThreadDraft
        : null,
    [firstThreadDraft, visibleScope],
  );

  const clearFirstThreadRequest = useCallback(
    (
      owner: FirstThreadOwner,
      {
        clearDraft,
        retireAnchor: shouldRetireAnchor,
      }: {
        clearDraft: boolean;
        retireAnchor: boolean;
      },
    ) => {
      const released = releaseFirstThreadOwner(
        firstThreadLifecycleRef.current,
        owner,
        { retireAnchor: shouldRetireAnchor },
      );
      firstThreadLifecycleRef.current = released.lifecycle;
      if (!released.released) {
        return false;
      }
      released.controllerToAbort?.abort();
      if (clearDraft) {
        const requestId = firstThreadOwnerRequestId(owner);
        setFirstThreadDraft((currentDraft) =>
          currentDraft?.requestId === requestId ? null : currentDraft,
        );
      }
      return true;
    },
    [],
  );

  const releaseFirstThreadRunOwner = useCallback(
    (owner: FirstThreadOwner, reason: ChatRunReleaseReason) => {
      firstThreadLifecycleRef.current = releaseFirstThreadRun(
        firstThreadLifecycleRef.current,
        owner,
        reason,
      );
    },
    [],
  );

  const dismissFailedFirstThreadRun = useCallback(
    (owner: FirstThreadOwner) => {
      const requestId = firstThreadOwnerRequestId(owner);
      const clearedRequest = clearFirstThreadRequest(owner, {
        clearDraft: true,
        retireAnchor: true,
      });
      if (!clearedRequest) {
        setFirstThreadDraft((currentDraft) =>
          currentDraft?.requestId === requestId ? null : currentDraft,
        );
      }
    },
    [clearFirstThreadRequest],
  );

  const cleanupFirstThreadScope = useCallback(
    ({ cleanupScope }: { cleanupScope: ChatRunScope }) => {
      const currentDraft = firstThreadDraftRef.current;
      const firstThreadAnchor = activeFirstThreadAnchor(
        firstThreadLifecycleRef.current,
      );
      if (
        firstThreadAnchor &&
        sameChatRunScope(firstThreadAnchor.scope, cleanupScope) &&
        !sameChatRunScope(firstThreadAnchor.scope, visibleScopeRef.current)
      ) {
        firstThreadLifecycleRef.current = retireFirstThreadAnchor(
          firstThreadLifecycleRef.current,
          firstThreadAnchor.owner,
        );
      }

      if (
        !currentDraft ||
        !sameChatRunScope(currentDraft.scope, cleanupScope)
      ) {
        return;
      }

      const owner = currentFirstThreadOwnerForRequest(
        firstThreadLifecycleRef.current,
        currentDraft.requestId,
      );
      if (
        owner &&
        firstThreadOwnerHasActiveRequest(firstThreadLifecycleRef.current, owner)
      ) {
        const latestFirstThreadAnchor = activeFirstThreadAnchor(
          firstThreadLifecycleRef.current,
        );
        if (
          latestFirstThreadAnchor?.owner === owner &&
          sameChatRunScope(
            latestFirstThreadAnchor.scope,
            visibleScopeRef.current,
          )
        ) {
          setFirstThreadDraft((draft) =>
            draft?.requestId === currentDraft.requestId ? null : draft,
          );
          return;
        }
        if (
          latestFirstThreadAnchor?.owner === owner &&
          !sameChatRunScope(
            latestFirstThreadAnchor.scope,
            visibleScopeRef.current,
          )
        ) {
          firstThreadLifecycleRef.current = retireFirstThreadAnchor(
            firstThreadLifecycleRef.current,
            owner,
          );
        }
        clearFirstThreadRequest(owner, {
          clearDraft: true,
          retireAnchor: false,
        });
        return;
      }

      const latestFirstThreadAnchor = activeFirstThreadAnchor(
        firstThreadLifecycleRef.current,
      );
      if (
        latestFirstThreadAnchor?.owner === owner &&
        !sameChatRunScope(
          latestFirstThreadAnchor.scope,
          visibleScopeRef.current,
        )
      ) {
        firstThreadLifecycleRef.current = retireFirstThreadAnchor(
          firstThreadLifecycleRef.current,
          latestFirstThreadAnchor.owner,
        );
      }

      setFirstThreadDraft((draft) =>
        draft?.requestId === currentDraft.requestId ? null : draft,
      );
    },
    [clearFirstThreadRequest, firstThreadDraftRef, visibleScopeRef],
  );

  const stopFirstThreadAttempt = useCallback(() => {
    const owner = currentFirstThreadOwner(firstThreadLifecycleRef.current);
    if (
      !owner ||
      !firstThreadOwnerHasActiveRequest(firstThreadLifecycleRef.current, owner)
    ) {
      return false;
    }

    const submittedText = firstThreadOwnerSubmittedText(
      firstThreadLifecycleRef.current,
      owner,
    );
    if (submittedText === null) {
      return false;
    }

    const run = firstThreadOwnerRun(firstThreadLifecycleRef.current, owner);
    const runOwnership = run ? createActiveRunStreamOwnership(run) : null;
    if (run && runOwnership?.canApplyResult()) {
      const stoppedRun = abortRun(run, { userStop: true });
      if (stoppedRun) {
        return true;
      }
    }

    clearFirstThreadRequest(owner, {
      clearDraft: true,
      retireAnchor: true,
    });
    onRestoreSubmittedText?.(submittedText);
    requestThreadNavigation(null);
    return true;
  }, [
    abortRun,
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
    const owner = currentFirstThreadOwnerForRequest(
      firstThreadLifecycleRef.current,
      requestId,
    );
    const clearedRequest = owner
      ? clearFirstThreadRequest(owner, {
          clearDraft: true,
          retireAnchor: true,
        })
      : false;
    if (!clearedRequest) {
      setFirstThreadDraft((draft) =>
        draft?.requestId === requestId ? null : draft,
      );
    }
    return true;
  }, [clearFirstThreadRequest, firstThreadDraftRef, visibleScopeRef]);

  const supersedeFirstThreadAttempt = useCallback(() => {
    const owner = currentFirstThreadOwner(firstThreadLifecycleRef.current);
    if (
      !owner ||
      !firstThreadOwnerHasActiveRequest(firstThreadLifecycleRef.current, owner)
    ) {
      return false;
    }

    const run = firstThreadOwnerRun(firstThreadLifecycleRef.current, owner);
    const runOwnership = run ? createActiveRunStreamOwnership(run) : null;
    if (run && runOwnership?.canApplyResult()) {
      abortRun(run);
    }
    clearFirstThreadRequest(owner, {
      clearDraft: false,
      retireAnchor: true,
    });
    return true;
  }, [abortRun, clearFirstThreadRequest, createActiveRunStreamOwnership]);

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
      const started = startFirstThreadOwner(firstThreadLifecycleRef.current, {
        createController,
        draftScope: runScope,
        submittedText: submitPlan.trimmedMessage,
      });
      firstThreadLifecycleRef.current = started.lifecycle;
      const owner = started.owner;
      const requestId = firstThreadOwnerRequestId(owner);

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
          !firstThreadCreationCanContinue(
            firstThreadLifecycleRef.current,
            owner,
            visibleScopeRef.current,
          )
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
            !firstThreadCreationCanContinue(
              firstThreadLifecycleRef.current,
              owner,
              visibleScopeRef.current,
            )
          ) {
            return;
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
                !firstThreadCreationCanContinue(
                  firstThreadLifecycleRef.current,
                  owner,
                  visibleScopeRef.current,
                )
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
              !firstThreadCreationCanContinue(
                firstThreadLifecycleRef.current,
                owner,
                visibleScopeRef.current,
              )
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

          const submittedText = firstThreadOwnerSubmittedText(
            firstThreadLifecycleRef.current,
            owner,
          );
          const threadRun = startRun(threadScope, {
            onFailureDismissed: () => {
              dismissFailedFirstThreadRun(owner);
            },
            onRelease: (reason) => {
              releaseFirstThreadRunOwner(owner, reason);
            },
            onUserStop: () => {
              clearFirstThreadRequest(owner, {
                clearDraft: true,
                retireAnchor: true,
              });
              onRestoreSubmittedText?.(
                submittedText ?? submitPlan.trimmedMessage,
              );
              requestThreadNavigation(null);
            },
          });
          const promoted = promoteFirstThreadOwner(
            firstThreadLifecycleRef.current,
            owner,
            {
              run: threadRun,
              threadScope,
            },
          );
          firstThreadLifecycleRef.current = promoted.lifecycle;
          if (!promoted.owner) {
            return;
          }
          const streamOwnership = createActiveRunStreamOwnership(threadRun);
          const anchorOwnership = createFirstThreadAnchorOwnership(
            firstThreadLifecycleRef,
            promoted.owner,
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
          if (
            firstThreadDraftCanBePublished(
              firstThreadLifecycleRef.current,
              promoted.owner,
              visibleScopeRef.current,
            )
          ) {
            setFirstThreadDraft((currentDraft) =>
              currentDraft?.requestId === requestId
                ? { ...currentDraft, error: streamError, isLoading: false }
                : currentDraft,
            );
            if (streamError === null) {
              clearFirstThreadRequest(promoted.owner, {
                clearDraft: false,
                retireAnchor: false,
              });
            }
          } else if (
            streamError === null &&
            firstThreadOwnerHasActiveRequest(
              firstThreadLifecycleRef.current,
              promoted.owner,
            )
          ) {
            clearFirstThreadRequest(promoted.owner, {
              clearDraft: false,
              retireAnchor: false,
            });
          }
        } catch (error) {
          if (isAbortError(error)) {
            clearFirstThreadRequest(owner, {
              clearDraft: true,
              retireAnchor: true,
            });
            return;
          }
          if (
            !firstThreadDraftCanBePublished(
              firstThreadLifecycleRef.current,
              owner,
              visibleScopeRef.current,
            )
          ) {
            return;
          }
          const nextError = toError(error);
          logApiError("Chat request failed", error);
          clearFirstThreadRequest(owner, {
            clearDraft: false,
            retireAnchor: false,
          });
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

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
import { queryKeys } from "@/lib/query-keys";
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
  type ChatRunStreamOwnership,
  type ChatRunReleaseReason,
  type ChatRunResultOwnership,
  type ChatRunScope,
  type ThreadChatRunScope,
} from "@/sections/chat/run/chat-run-lifecycle";
import {
  activeFirstThreadAnchor,
  createFirstThreadAnchorOwnership,
  createFirstThreadLifecycle,
  currentFirstThreadOwnerForRequest,
  failFirstThreadRun,
  firstThreadCreationCanContinue,
  firstThreadDraftCanBePublished,
  firstThreadOwnerHasActiveRequest,
  firstThreadOwnerRequestId,
  firstThreadOwnerRun,
  firstThreadRunForScope,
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
  ownership: ChatRunStreamOwnership;
  request: ChatStreamRequest;
}) => Promise<Error | null>;

type CaptureWorkspaceState = () => ChatThreadWorkspaceStateUpdateForApi | null;

export function useFirstThreadSubmit({
  apiUrl,
  captureWorkspaceState,
  createAnchorForSubmittedMessage,
  onRestoreSubmittedText,
  projectId,
  queryClient,
  requestThreadNavigation,
  runStream,
  visibleScope,
  visibleScopeRef,
}: {
  apiUrl: string;
  captureWorkspaceState?: CaptureWorkspaceState;
  createAnchorForSubmittedMessage: CreateAnchorForSubmittedMessage;
  onRestoreSubmittedText?: (text: string) => void;
  projectId: string;
  queryClient: QueryClient;
  requestThreadNavigation: (threadId: string | null) => void;
  runStream: RunFirstThreadStream;
  visibleScope: ChatRunScope;
  visibleScopeRef: RefObject<ChatRunScope>;
}) {
  const [firstThreadDraft, setFirstThreadDraft] =
    useState<FirstThreadDraft | null>(null);
  const [firstThreadLifecycleVersion, setFirstThreadLifecycleVersion] =
    useState(0);
  const firstThreadDraftRef = useLatestRef(firstThreadDraft);
  const firstThreadLifecycleRef = useRef(createFirstThreadLifecycle());

  const publishFirstThreadLifecycleChange = useCallback(() => {
    setFirstThreadLifecycleVersion((version) => version + 1);
  }, []);

  const visibleFirstThreadDraft = useMemo(
    () =>
      firstThreadDraft && sameChatRunScope(firstThreadDraft.scope, visibleScope)
        ? firstThreadDraft
        : null,
    [firstThreadDraft, visibleScope],
  );

  const visibleFirstThreadRun = useMemo(
    () => firstThreadRunForScope(firstThreadLifecycleRef.current, visibleScope),
    [firstThreadLifecycleVersion, visibleScope],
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
      publishFirstThreadLifecycleChange();
      released.controllerToAbort?.abort();
      if (clearDraft) {
        const requestId = firstThreadOwnerRequestId(owner);
        setFirstThreadDraft((currentDraft) =>
          currentDraft?.requestId === requestId ? null : currentDraft,
        );
      }
      return true;
    },
    [publishFirstThreadLifecycleChange],
  );

  const visibleDraftMatchesRequest = useCallback(
    (requestId: string) => {
      const currentDraft = firstThreadDraftRef.current;
      return (
        currentDraft?.requestId === requestId &&
        sameChatRunScope(currentDraft.scope, visibleScopeRef.current)
      );
    },
    [firstThreadDraftRef, visibleScopeRef],
  );

  const releaseFirstThreadRunOwner = useCallback(
    (owner: FirstThreadOwner, reason: ChatRunReleaseReason) => {
      firstThreadLifecycleRef.current = releaseFirstThreadRun(
        firstThreadLifecycleRef.current,
        owner,
        reason,
      );
      publishFirstThreadLifecycleChange();
    },
    [publishFirstThreadLifecycleChange],
  );

  const failFirstThreadRunOwner = useCallback(
    (owner: FirstThreadOwner, error: Error) => {
      firstThreadLifecycleRef.current = failFirstThreadRun(
        firstThreadLifecycleRef.current,
        owner,
        error,
      );
      publishFirstThreadLifecycleChange();
    },
    [publishFirstThreadLifecycleChange],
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
        publishFirstThreadLifecycleChange();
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
        publishFirstThreadLifecycleChange();
      }

      setFirstThreadDraft((draft) =>
        draft?.requestId === currentDraft.requestId ? null : draft,
      );
    },
    [firstThreadDraftRef, publishFirstThreadLifecycleChange, visibleScopeRef],
  );

  const stopFirstThreadAttempt = useCallback(() => {
    const currentDraft = firstThreadDraftRef.current;
    if (
      !currentDraft ||
      !sameChatRunScope(currentDraft.scope, visibleScopeRef.current)
    ) {
      return false;
    }

    const owner = currentFirstThreadOwnerForRequest(
      firstThreadLifecycleRef.current,
      currentDraft.requestId,
    );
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
    const shouldRestoreSubmittedText = !run || !run.releaseState.released;
    if (run && !run.releaseState.released) {
      run.controller.abort();
      releaseFirstThreadRunOwner(owner, "user-stop");
    }

    clearFirstThreadRequest(owner, {
      clearDraft: true,
      retireAnchor: true,
    });
    if (shouldRestoreSubmittedText) {
      onRestoreSubmittedText?.(submittedText);
    }
    requestThreadNavigation(null);
    return true;
  }, [
    clearFirstThreadRequest,
    firstThreadDraftRef,
    onRestoreSubmittedText,
    requestThreadNavigation,
    releaseFirstThreadRunOwner,
    visibleScopeRef,
  ]);

  const stopVisibleFirstThreadRun = useCallback(
    ({ restoreSubmittedText }: { restoreSubmittedText: boolean }): boolean => {
      const visibleRun = firstThreadRunForScope(
        firstThreadLifecycleRef.current,
        visibleScopeRef.current,
      );
      if (!visibleRun) {
        return false;
      }

      const submittedText = firstThreadOwnerSubmittedText(
        firstThreadLifecycleRef.current,
        visibleRun.owner,
      );
      if (!visibleRun.run.releaseState.released) {
        visibleRun.run.controller.abort();
        releaseFirstThreadRunOwner(visibleRun.owner, "user-stop");
      }
      clearFirstThreadRequest(visibleRun.owner, {
        clearDraft: false,
        retireAnchor: true,
      });
      if (restoreSubmittedText && submittedText !== null) {
        onRestoreSubmittedText?.(submittedText);
      }
      return true;
    },
    [
      clearFirstThreadRequest,
      onRestoreSubmittedText,
      releaseFirstThreadRunOwner,
      visibleScopeRef,
    ],
  );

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

  const detachVisibleFirstThreadSurface = useCallback(() => {
    const visibleRun = firstThreadRunForScope(
      firstThreadLifecycleRef.current,
      visibleScopeRef.current,
    );
    if (visibleRun) {
      const requestId = firstThreadOwnerRequestId(visibleRun.owner);
      setFirstThreadDraft((draft) =>
        draft?.requestId === requestId ? null : draft,
      );
      return true;
    }

    const currentDraft = firstThreadDraftRef.current;
    if (
      !currentDraft ||
      !sameChatRunScope(currentDraft.scope, visibleScopeRef.current)
    ) {
      return false;
    }

    setFirstThreadDraft((draft) =>
      draft?.requestId === currentDraft.requestId ? null : draft,
    );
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
      const capturedWorkspaceState = captureWorkspaceState?.();
      const capturedWorkspacePayload = capturedWorkspaceState
        ? cloneThreadWorkspacePayload(capturedWorkspaceState)
        : null;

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

          const threadScope: ThreadChatRunScope = {
            apiUrl,
            projectId,
            threadId: thread.id,
          };

          const threadRun = createFirstThreadRun(threadScope);
          const promoted = promoteFirstThreadOwner(
            firstThreadLifecycleRef.current,
            owner,
            {
              run: threadRun,
              threadScope,
            },
          );
          firstThreadLifecycleRef.current = promoted.lifecycle;
          publishFirstThreadLifecycleChange();
          if (!promoted.owner) {
            return;
          }
          const streamOwnership = createFirstThreadStreamOwnership(
            firstThreadLifecycleRef,
            promoted.owner,
            threadRun,
          );
          const anchorOwnership = createFirstThreadAnchorOwnership(
            firstThreadLifecycleRef,
            promoted.owner,
            threadScope,
          );

          if (visibleDraftMatchesRequest(requestId)) {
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
          if (streamError === null) {
            releaseFirstThreadRunOwner(promoted.owner, "finish");
          } else {
            failFirstThreadRunOwner(promoted.owner, streamError);
          }
          if (
            firstThreadDraftCanBePublished(
              firstThreadLifecycleRef.current,
              promoted.owner,
              visibleScopeRef.current,
            ) &&
            visibleDraftMatchesRequest(requestId)
          ) {
            const visibleMessages =
              queryClient.getQueryData<Message[]>(
                queryKeys.threadMessages(apiUrl, thread.id),
              ) ?? submitPlan.pendingMessages;
            setFirstThreadDraft((currentDraft) =>
              currentDraft?.requestId === requestId
                ? {
                    ...currentDraft,
                    error: streamError,
                    isLoading: false,
                    messages: visibleMessages,
                  }
                : currentDraft,
            );
            if (streamError === null) {
              clearFirstThreadRequest(promoted.owner, {
                clearDraft: false,
                retireAnchor: false,
              });
            }
          } else if (
            streamError !== null &&
            sameChatRunScope(threadScope, visibleScopeRef.current)
          ) {
            return;
          } else if (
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
            ) ||
            !visibleDraftMatchesRequest(requestId)
          ) {
            clearFirstThreadRequest(owner, {
              clearDraft: false,
              retireAnchor: false,
            });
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
      failFirstThreadRunOwner,
      projectId,
      publishFirstThreadLifecycleChange,
      queryClient,
      requestThreadNavigation,
      releaseFirstThreadRunOwner,
      runStream,
      visibleDraftMatchesRequest,
      visibleScopeRef,
    ],
  );

  return useMemo(
    () => ({
      clearVisibleFirstThreadDraft,
      cleanupFirstThreadScope,
      detachVisibleFirstThreadSurface,
      stopFirstThreadAttempt,
      stopVisibleFirstThreadRun,
      submitFirstThread,
      visibleFirstThreadDraft,
      visibleFirstThreadRun,
    }),
    [
      clearVisibleFirstThreadDraft,
      cleanupFirstThreadScope,
      detachVisibleFirstThreadSurface,
      stopFirstThreadAttempt,
      stopVisibleFirstThreadRun,
      submitFirstThread,
      visibleFirstThreadDraft,
      visibleFirstThreadRun,
    ],
  );
}

function createFirstThreadRun(scope: ThreadChatRunScope): ActiveThreadChatRun {
  return {
    controller: new AbortController(),
    error: null,
    releaseState: { failureDismissed: false, released: false },
    scope,
  };
}

function createFirstThreadStreamOwnership(
  lifecycleRef: RefObject<ReturnType<typeof createFirstThreadLifecycle>>,
  owner: FirstThreadOwner,
  run: ActiveThreadChatRun,
): ActiveChatRunStreamOwnership {
  return {
    canApplyResult: () =>
      firstThreadOwnerHasActiveRequest(lifecycleRef.current, owner) &&
      !run.controller.signal.aborted,
    run,
    scope: run.scope,
    signal: run.controller.signal,
  };
}

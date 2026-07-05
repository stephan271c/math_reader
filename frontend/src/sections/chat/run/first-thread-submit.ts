"use client";

import {
  useCallback,
  useMemo,
  useRef,
  useState,
  type RefObject,
} from "react";
import type { QueryClient } from "@tanstack/react-query";

import { useLatestRef } from "@/hooks/use-latest-ref";
import {
  createProjectChatThreadForApi,
  streamChatRun,
  updateChatThreadWorkspaceStateForApi,
  type ChatThreadWorkspaceStateUpdateForApi,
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
  cloneThreadWorkspacePayload,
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
  type AbortChatRunOptions,
  type ActiveThreadChatRun,
  type ActiveChatRunStreamOwnership,
  type ChatRunReleaseReason,
  type ChatRunStreamOwnership,
  type ChatRunResultOwnership,
  type ChatRunScope,
  type StartChatRunOptions,
  type ThreadChatRunScope,
} from "@/sections/chat/run/chat-run-lifecycle";
import {
  createFirstThreadAnchorOwnership,
  createFirstThreadLifecycle,
  currentFirstThreadOwnerForRequest,
  firstThreadCreationCanContinue,
  firstThreadDraftCanBePublished,
  firstThreadOwnerHasActiveRequest,
  firstThreadOwnerRequestId,
  firstThreadOwnerThreadScope,
  firstThreadOwnerSubmittedText,
  promoteFirstThreadOwner,
  releaseFirstThreadOwner,
  startFirstThreadOwner,
  type FirstThreadOwner,
  type NoThreadChatRunScope,
} from "@/sections/chat/run/first-thread-lifecycle";
import type { SubmittedHumanMessage } from "@/sections/chat/messages/chat-message-transforms";

export type FirstThreadDraft = {
  error: Error | null;
  isLoading: boolean;
  messages: Message[];
  promotedThreadId: string | null;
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

type StartThreadRun = (
  scope: ThreadChatRunScope,
  options?: StartChatRunOptions,
) => ActiveThreadChatRun;

function shouldReleasePromotedFirstThreadOwner(
  reason: ChatRunReleaseReason,
): boolean {
  return (
    reason === "abort" ||
    reason === "scope-cleanup" ||
    reason === "supersede" ||
    reason === "user-stop"
  );
}

type AbortRunForScope = (
  scope: ChatRunScope,
  options?: AbortChatRunOptions,
) => ActiveThreadChatRun | null;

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
  abortRunForScope,
  apiUrl,
  captureWorkspaceState,
  createAnchorForSubmittedMessage,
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
  abortRunForScope: AbortRunForScope;
  apiUrl: string;
  captureWorkspaceState?: CaptureWorkspaceState;
  createAnchorForSubmittedMessage: CreateAnchorForSubmittedMessage;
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
  const [, setFirstThreadLifecycleVersion] = useState(0);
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

  const cleanupFirstThreadScope = useCallback(
    ({ cleanupScope }: { cleanupScope: ChatRunScope }) => {
      const currentDraft = firstThreadDraftRef.current;
      if (
        !currentDraft ||
        !sameChatRunScope(currentDraft.scope, cleanupScope)
      ) {
        return;
      }

      setFirstThreadDraft((draft) =>
        draft?.requestId === currentDraft.requestId ? null : draft,
      );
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

    const threadScope = firstThreadOwnerThreadScope(
      firstThreadLifecycleRef.current,
      owner,
    );
    const stoppedRun = threadScope
      ? abortRunForScope(threadScope, { userStop: true })
      : null;
    const shouldRestoreSubmittedText = !threadScope || !stoppedRun;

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
    abortRunForScope,
    clearFirstThreadRequest,
    firstThreadDraftRef,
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
        promotedThreadId: null,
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

          if (capturedWorkspacePayload && seededWorkspaceState) {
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
              patchInitialWorkspaceCache({
                apiUrl,
                expectedWorkspaceState: seededWorkspaceState,
                nextWorkspaceState: persistedWorkspaceState,
                queryClient,
                thread,
              });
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

          const promoted = promoteFirstThreadOwner(
            firstThreadLifecycleRef.current,
            owner,
            {
              threadScope,
            },
          );
          firstThreadLifecycleRef.current = promoted.lifecycle;
          publishFirstThreadLifecycleChange();
          if (!promoted.owner) {
            return;
          }
          const promotedOwner = promoted.owner;
          setFirstThreadDraft((currentDraft) =>
            currentDraft?.requestId === requestId
              ? {
                  ...currentDraft,
                  promotedThreadId: thread.id,
                }
              : currentDraft,
          );
          const threadRun = startThreadRun(threadScope, {
            blocksSameThreadSubmit: true,
            humanMessageId: submitPlan.humanMessage.id,
            onFailureDismissed: () => {
              clearFirstThreadRequest(promotedOwner, {
                clearDraft: true,
                retireAnchor: true,
              });
            },
            onRelease: (reason) => {
              if (!shouldReleasePromotedFirstThreadOwner(reason)) {
                return;
              }
              clearFirstThreadRequest(promotedOwner, {
                clearDraft: true,
                retireAnchor: true,
              });
            },
            onUserStop: () => {
              onRestoreSubmittedText?.(submitPlan.trimmedMessage);
            },
          });
          const streamOwnership = createRunStreamOwnership(threadRun);
          const anchorOwnership = createFirstThreadAnchorOwnership(
            firstThreadLifecycleRef,
            promotedOwner,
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
            finishRun(threadRun);
          } else {
            failRun(threadRun, streamError);
          }
          if (
            firstThreadDraftCanBePublished(
              firstThreadLifecycleRef.current,
              promotedOwner,
              visibleScopeRef.current,
            ) &&
            visibleDraftMatchesRequest(requestId)
          ) {
            setFirstThreadDraft((currentDraft) =>
              currentDraft?.requestId === requestId
                ? {
                    ...currentDraft,
                    error: streamError,
                    isLoading: false,
                  }
                : currentDraft,
            );
            if (streamError === null) {
              clearFirstThreadRequest(promotedOwner, {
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
              promotedOwner,
            )
          ) {
            clearFirstThreadRequest(promotedOwner, {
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
      createRunStreamOwnership,
      failRun,
      finishRun,
      onRestoreSubmittedText,
      projectId,
      publishFirstThreadLifecycleChange,
      queryClient,
      requestThreadNavigation,
      runStream,
      startThreadRun,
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

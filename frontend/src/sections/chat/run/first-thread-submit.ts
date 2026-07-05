"use client";

import { useCallback, useMemo, useRef, useState, type RefObject } from "react";
import type { QueryClient } from "@tanstack/react-query";

import { useLatestRef } from "@/hooks/use-latest-ref";
import {
  createProjectChatThreadForApi,
  streamChatRun,
  updateChatThreadWorkspaceStateForApi,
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
  createFirstThreadWorkspaceHandoffApplication,
  type FirstThreadWorkspaceHandoff,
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
  scope: NoThreadChatRunScope;
};

export type DurableFirstThreadAttachment = {
  scope: NoThreadChatRunScope;
  threadId: string;
};

type FirstThreadCreateAttempt = {
  createController: AbortController;
  draft: FirstThreadDraft;
  submittedText: string;
};

type DurableThreadRunAdmission = {
  apiUrl: string;
  humanMessageId: string;
  projectId: string;
  runId: string;
  threadId: string;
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

function createDurableThreadRunAdmission({
  humanMessageId,
  run,
}: {
  humanMessageId: string;
  run: ActiveThreadChatRun;
}): DurableThreadRunAdmission {
  return {
    apiUrl: run.scope.apiUrl,
    humanMessageId,
    projectId: run.scope.projectId,
    runId: run.id,
    threadId: run.scope.threadId,
  };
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
  const [durableFirstThreadAttachment, setDurableFirstThreadAttachment] =
    useState<DurableFirstThreadAttachment | null>(null);
  const firstThreadDraftRef = useLatestRef(firstThreadDraft);
  const durableFirstThreadAttachmentRef = useLatestRef(
    durableFirstThreadAttachment,
  );
  const createAttemptsRef = useRef<Set<FirstThreadCreateAttempt>>(new Set());

  const visibleFirstThreadDraft = useMemo(
    () =>
      firstThreadDraft && sameChatRunScope(firstThreadDraft.scope, visibleScope)
        ? firstThreadDraft
        : null,
    [firstThreadDraft, visibleScope],
  );

  const visibleDurableFirstThreadAttachment = useMemo(
    () =>
      durableFirstThreadAttachment &&
      sameChatRunScope(durableFirstThreadAttachment.scope, visibleScope)
        ? durableFirstThreadAttachment
        : null,
    [durableFirstThreadAttachment, visibleScope],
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

  const clearAttachmentForThread = useCallback((threadId: string) => {
    setDurableFirstThreadAttachment((currentAttachment) =>
      currentAttachment?.threadId === threadId ? null : currentAttachment,
    );
  }, []);

  const cleanupFirstThreadDraft = useCallback(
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

  const cleanupDurableFirstThreadAttachment = useCallback(
    ({ cleanupScope }: { cleanupScope: ChatRunScope }) => {
      const currentAttachment = durableFirstThreadAttachmentRef.current;
      if (
        !currentAttachment ||
        !sameChatRunScope(currentAttachment.scope, cleanupScope)
      ) {
        return;
      }

      setDurableFirstThreadAttachment((attachment) =>
        attachment === currentAttachment ? null : attachment,
      );
    },
    [durableFirstThreadAttachmentRef],
  );

  const cleanupFirstThreadScope = useCallback(
    ({ cleanupScope }: { cleanupScope: ChatRunScope }) => {
      cleanupFirstThreadDraft({ cleanupScope });
      cleanupDurableFirstThreadAttachment({ cleanupScope });
    },
    [cleanupDurableFirstThreadAttachment, cleanupFirstThreadDraft],
  );

  const stopFirstThreadAttempt = useCallback(() => {
    const currentDraft = firstThreadDraftRef.current;
    if (
      !currentDraft ||
      !sameChatRunScope(currentDraft.scope, visibleScopeRef.current)
    ) {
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
    let detached = false;

    if (
      currentDraft &&
      sameChatRunScope(currentDraft.scope, visibleScopeRef.current)
    ) {
      setFirstThreadDraft((draft) => (draft === currentDraft ? null : draft));
      detached = true;
    }

    const currentAttachment = durableFirstThreadAttachmentRef.current;
    if (
      currentAttachment &&
      sameChatRunScope(currentAttachment.scope, visibleScopeRef.current)
    ) {
      setDurableFirstThreadAttachment((attachment) =>
        attachment === currentAttachment ? null : attachment,
      );
      detached = true;
    }

    return detached;
  }, [durableFirstThreadAttachmentRef, firstThreadDraftRef, visibleScopeRef]);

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

      const createController = new AbortController();
      const draft: FirstThreadDraft = {
        error: null,
        isLoading: true,
        messages: submitPlan.pendingMessages,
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

          const workspaceHandoffApplication =
            createFirstThreadWorkspaceHandoffApplication({
              apiUrl,
              handoff: workspaceHandoff,
              persistWorkspaceState: (payload) =>
                updateChatThreadWorkspaceStateForApi(
                  apiUrl,
                  thread.id,
                  payload,
                ),
              projectId,
              queryClient,
              thread,
            });
          const threadForDetailCache = workspaceHandoffApplication.thread;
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
              clearAttachmentForThread(thread.id);
            },
            onUserStop: () => {
              onRestoreSubmittedText?.(submitPlan.trimmedMessage);
            },
          });
          const streamOwnership = createRunStreamOwnership(threadRun);
          const anchorOwnership = createRunResultOwnership(threadRun);
          const admittedRun = createDurableThreadRunAdmission({
            humanMessageId: submitPlan.humanMessage.id,
            run: threadRun,
          });
          const shouldAttachCreatedThread =
            visibleDraftMatchesInitialDraft(draft);
          if (shouldAttachCreatedThread) {
            setFirstThreadDraft((currentDraft) =>
              currentDraft === draft ? null : currentDraft,
            );
            setDurableFirstThreadAttachment({
              scope: runScope,
              threadId: admittedRun.threadId,
            });
          }

          void workspaceHandoffApplication.apply().catch((error) => {
            logApiError("Failed to persist initial thread workspace", error);
          });

          if (visibleDraftMatchesInitialDraft(draft)) {
            requestThreadNavigation(admittedRun.threadId);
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
                admittedRun.apiUrl,
                admittedRun.threadId,
                submitPlan.trimmedMessage,
                nextContext,
                admittedRun.humanMessageId,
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
      clearAttachmentForThread,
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
      visibleDurableFirstThreadAttachment,
      visibleFirstThreadDraft,
    }),
    [
      clearVisibleFirstThreadDraft,
      cleanupFirstThreadScope,
      detachVisibleFirstThreadSurface,
      stopFirstThreadAttempt,
      submitFirstThread,
      visibleDurableFirstThreadAttachment,
      visibleFirstThreadDraft,
    ],
  );
}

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
  createFirstThreadWorkspaceSnapshotApplication,
  type FirstThreadWorkspaceHandoff,
  type FirstThreadWorkspaceSnapshotApplication,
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
  type ChatRunAdmission,
  type ChatRunStreamOwnership,
  type ChatRunResultOwnership,
  type ChatRunScope,
  type StartChatRunOptions,
  type ThreadChatRunScope,
} from "@/sections/chat/run/chat-run-lifecycle";
import type { SubmittedHumanMessage } from "@/sections/chat/messages/chat-message-transforms";

export type NoThreadChatRunScope = ChatRunScope & { threadId: null };

export type FirstThreadDraft = {
  attemptId: string;
  error: Error | null;
  isLoading: boolean;
  messages: Message[];
  scope: NoThreadChatRunScope;
};

export type DurableFirstThreadDisplayAttachment = Readonly<{
  attemptId: string;
  scope: ChatRunScope;
  threadId: string;
}>;

type FirstThreadCreateAttempt = {
  attemptId: string;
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
) => ChatRunAdmission;

type CreatedFirstThreadHandoff = Readonly<{
  attemptId: string;
  displayAttachment: DurableFirstThreadDisplayAttachment | null;
  runAdmission: ChatRunAdmission;
  thread: ChatThread;
  workspaceSnapshot: FirstThreadWorkspaceSnapshotApplication;
}>;

function seedCreatedThreadCaches({
  apiUrl,
  messages,
  projectId,
  queryClient,
  thread,
}: {
  apiUrl: string;
  messages: Message[];
  projectId: string;
  queryClient: QueryClient;
  thread: ChatThread;
}): void {
  queryClient.setQueryData<ChatThread>(
    queryKeys.chatThread(apiUrl, thread.id),
    (currentThread) => currentThread ?? thread,
  );
  upsertProjectThread(
    queryClient,
    {
      apiUrl,
      projectId,
    },
    thread,
  );
  setThreadMessages(queryClient, apiUrl, thread.id, messages);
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
  void invalidateProjectThreads(queryClient, {
    apiUrl,
    projectId,
  }).catch((error) => {
    logApiError("Failed to refresh threads", error);
  });
}

function startCreatedThreadRun({
  admitThreadRun,
  apiUrl,
  clearAttachmentForThread,
  onRestoreSubmittedText,
  projectId,
  submitPlan,
  threadId,
}: {
  admitThreadRun: StartThreadRun;
  apiUrl: string;
  clearAttachmentForThread: (threadId: string) => void;
  onRestoreSubmittedText?: (text: string) => void;
  projectId: string;
  submitPlan: SubmittedHumanMessage;
  threadId: string;
}): ChatRunAdmission {
  const threadScope: ThreadChatRunScope = {
    apiUrl,
    projectId,
    threadId,
  };

  return admitThreadRun(threadScope, {
    blocksSameThreadSubmit: true,
    humanMessageId: submitPlan.humanMessage.id,
    onFailureDismissed: () => {
      clearAttachmentForThread(threadId);
    },
    onUserStop: () => {
      onRestoreSubmittedText?.(submitPlan.trimmedMessage);
    },
  });
}

function createCreatedThreadDisplayAttachment({
  admission,
  attemptId,
  canAttachForDisplay,
  displayScope,
}: {
  admission: ChatRunAdmission;
  attemptId: string;
  canAttachForDisplay: () => boolean;
  displayScope: NoThreadChatRunScope;
}): DurableFirstThreadDisplayAttachment | null {
  if (!canAttachForDisplay()) {
    return null;
  }

  return {
    attemptId,
    scope: displayScope,
    threadId: admission.scope.threadId,
  };
}

function createFirstThreadHandoff({
  admission,
  attemptId,
  displayAttachment,
  thread,
  workspaceSnapshot,
}: {
  admission: ChatRunAdmission;
  attemptId: string;
  displayAttachment: DurableFirstThreadDisplayAttachment | null;
  thread: ChatThread;
  workspaceSnapshot: FirstThreadWorkspaceSnapshotApplication;
}): CreatedFirstThreadHandoff {
  return {
    attemptId,
    displayAttachment,
    runAdmission: admission,
    thread,
    workspaceSnapshot,
  };
}

function applyFirstThreadWorkspaceHandoff({
  handoff,
}: {
  handoff: CreatedFirstThreadHandoff;
}): void {
  void handoff.workspaceSnapshot.apply().catch((error) => {
    logApiError("Failed to persist initial thread workspace", error);
  });
}

function attachCreatedThreadForDisplay({
  attachment,
  clearDraft,
  setDisplayAttachment,
}: {
  attachment: DurableFirstThreadDisplayAttachment | null;
  clearDraft: () => void;
  setDisplayAttachment: (
    attachment: DurableFirstThreadDisplayAttachment,
  ) => void;
}): void {
  if (!attachment) {
    return;
  }
  clearDraft();
  setDisplayAttachment(attachment);
}

function navigateToCreatedThreadIfCurrent({
  canNavigate,
  handoff,
  requestThreadNavigation,
}: {
  canNavigate: () => boolean;
  handoff: CreatedFirstThreadHandoff;
  requestThreadNavigation: (threadId: string | null) => void;
}): void {
  if (!canNavigate()) {
    return;
  }
  requestThreadNavigation(handoff.runAdmission.scope.threadId);
}

function maybeCreateAnchorForCreatedThread({
  createAnchorForSubmittedMessage,
  ownership,
  streamOwnership,
  submitAnchor,
}: {
  createAnchorForSubmittedMessage: CreateAnchorForSubmittedMessage;
  ownership: ChatRunResultOwnership;
  streamOwnership: ChatRunStreamOwnership;
  submitAnchor: SubmitAnchorPlan | null;
}): void {
  if (
    submitAnchor &&
    streamOwnership.canApplyResult() &&
    !streamOwnership.signal.aborted
  ) {
    createAnchorForSubmittedMessage({
      ownership,
      submitAnchor,
    });
  }
}

export function useFirstThreadSubmit({
  admitThreadRun,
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
  visibleScope,
  visibleScopeRef,
}: {
  admitThreadRun: StartThreadRun;
  apiUrl: string;
  captureWorkspaceHandoff?: CaptureWorkspaceHandoff;
  createAnchorForSubmittedMessage: CreateAnchorForSubmittedMessage;
  createRunResultOwnership: (
    admission: ChatRunAdmission,
  ) => ChatRunResultOwnership;
  createRunStreamOwnership: (
    admission: ChatRunAdmission,
  ) => ChatRunStreamOwnership;
  failRun: (admission: ChatRunAdmission, error: Error) => boolean;
  finishRun: (admission: ChatRunAdmission) => boolean;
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
  const [
    durableFirstThreadDisplayAttachment,
    setDurableFirstThreadDisplayAttachment,
  ] = useState<DurableFirstThreadDisplayAttachment | null>(null);
  const firstThreadDraftRef = useLatestRef(firstThreadDraft);
  const durableFirstThreadDisplayAttachmentRef = useLatestRef(
    durableFirstThreadDisplayAttachment,
  );
  const createAttemptsRef = useRef<Set<FirstThreadCreateAttempt>>(new Set());
  const nextAttemptIdRef = useRef(0);

  const visibleFirstThreadDraft = useMemo(
    () =>
      firstThreadDraft && sameChatRunScope(firstThreadDraft.scope, visibleScope)
        ? firstThreadDraft
        : null,
    [firstThreadDraft, visibleScope],
  );

  const visibleDurableFirstThreadDisplayAttachment = useMemo(
    () =>
      durableFirstThreadDisplayAttachment &&
      sameChatRunScope(
        durableFirstThreadDisplayAttachment.scope,
        visibleScope,
      )
        ? durableFirstThreadDisplayAttachment
        : null,
    [durableFirstThreadDisplayAttachment, visibleScope],
  );

  const createAttemptId = useCallback(() => {
    nextAttemptIdRef.current += 1;
    return String(nextAttemptIdRef.current);
  }, []);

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
    setDurableFirstThreadDisplayAttachment((currentAttachment) =>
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

  const cleanupDurableFirstThreadDisplayAttachment = useCallback(
    ({ cleanupScope }: { cleanupScope: ChatRunScope }) => {
      const currentAttachment = durableFirstThreadDisplayAttachmentRef.current;
      if (
        !currentAttachment ||
        !sameChatRunScope(currentAttachment.scope, cleanupScope)
      ) {
        return;
      }

      setDurableFirstThreadDisplayAttachment((attachment) =>
        attachment === currentAttachment ? null : attachment,
      );
    },
    [durableFirstThreadDisplayAttachmentRef],
  );

  const cleanupFirstThreadScope = useCallback(
    ({ cleanupScope }: { cleanupScope: ChatRunScope }) => {
      cleanupFirstThreadDraft({ cleanupScope });
      cleanupDurableFirstThreadDisplayAttachment({ cleanupScope });
    },
    [cleanupDurableFirstThreadDisplayAttachment, cleanupFirstThreadDraft],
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

    const currentAttachment = durableFirstThreadDisplayAttachmentRef.current;
    if (
      currentAttachment &&
      sameChatRunScope(currentAttachment.scope, visibleScopeRef.current)
    ) {
      setDurableFirstThreadDisplayAttachment((attachment) =>
        attachment === currentAttachment ? null : attachment,
      );
      detached = true;
    }

    return detached;
  }, [
    durableFirstThreadDisplayAttachmentRef,
    firstThreadDraftRef,
    visibleScopeRef,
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
      const attemptId = createAttemptId();
      const workspaceHandoff = captureWorkspaceHandoff?.() ?? null;

      const createController = new AbortController();
      const draft: FirstThreadDraft = {
        attemptId,
        error: null,
        isLoading: true,
        messages: submitPlan.pendingMessages,
        scope: runScope,
      };
      const attempt: FirstThreadCreateAttempt = {
        attemptId,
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

          const workspaceSnapshot =
            createFirstThreadWorkspaceSnapshotApplication({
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
          seedCreatedThreadCaches({
            apiUrl,
            messages: submitPlan.pendingMessages,
            projectId,
            queryClient,
            thread: workspaceSnapshot.thread,
          });
          refreshCreatedThreadList({ apiUrl, projectId, queryClient });

          const admission = startCreatedThreadRun({
            admitThreadRun,
            apiUrl,
            clearAttachmentForThread,
            onRestoreSubmittedText,
            projectId,
            threadId: thread.id,
            submitPlan,
          });
          const streamOwnership = createRunStreamOwnership(admission);
          const anchorOwnership = createRunResultOwnership(admission);
          const handoff = createFirstThreadHandoff({
            admission,
            attemptId,
            displayAttachment: createCreatedThreadDisplayAttachment({
              admission,
              attemptId,
              canAttachForDisplay: () => visibleDraftMatchesInitialDraft(draft),
              displayScope: runScope,
            }),
            thread,
            workspaceSnapshot,
          });

          attachCreatedThreadForDisplay({
            attachment: handoff.displayAttachment,
            clearDraft: () => {
              setFirstThreadDraft((currentDraft) =>
                currentDraft === draft ? null : currentDraft,
              );
            },
            setDisplayAttachment: setDurableFirstThreadDisplayAttachment,
          });

          applyFirstThreadWorkspaceHandoff({ handoff });
          navigateToCreatedThreadIfCurrent({
            canNavigate: () => visibleDraftMatchesInitialDraft(draft),
            handoff,
            requestThreadNavigation,
          });

          maybeCreateAnchorForCreatedThread({
            createAnchorForSubmittedMessage,
            ownership: anchorOwnership,
            streamOwnership,
            submitAnchor,
          });
          const streamError = await runStream({
            context,
            ownership: streamOwnership,
            request: (nextContext, signal) =>
              streamChatRun(
                handoff.runAdmission.scope.apiUrl,
                handoff.runAdmission.scope.threadId,
                submitPlan.trimmedMessage,
                nextContext,
                handoff.runAdmission.humanMessageId,
                signal,
              ),
          });
          if (!streamOwnership.canApplyResult()) {
            return;
          }
          if (streamError === null) {
            finishRun(handoff.runAdmission);
          } else {
            failRun(handoff.runAdmission, streamError);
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
      admitThreadRun,
      captureWorkspaceHandoff,
      clearAttachmentForThread,
      createAnchorForSubmittedMessage,
      createAttemptId,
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
      visibleDurableFirstThreadDisplayAttachment,
      visibleFirstThreadDraft,
    }),
    [
      clearVisibleFirstThreadDraft,
      cleanupFirstThreadScope,
      detachVisibleFirstThreadSurface,
      stopFirstThreadAttempt,
      submitFirstThread,
      visibleDurableFirstThreadDisplayAttachment,
      visibleFirstThreadDraft,
    ],
  );
}

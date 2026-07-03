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
import { createProjectChatThreadForApi, streamChatRun } from "@/lib/chat-api";
import type { ChatRunContext } from "@/lib/chat-scope";
import type { Message } from "@/lib/chat-types";
import { logApiError } from "@/lib/frontend-logger";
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
  type ChatRunScope,
  type ThreadChatRunScope,
} from "@/sections/chat/hooks/use-active-chat-run";
import type { SubmittedHumanMessage } from "@/sections/chat/transforms/chat-message-transforms";

type NoThreadChatRunScope = ChatRunScope & { threadId: null };

export type FirstThreadDraft = {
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

type FirstThreadStreamStopOwner = {
  controller: AbortController;
  requestId: string;
  restoreText: string;
  scope: ThreadChatRunScope;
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

type StartRun = (scope: ThreadChatRunScope) => {
  run: ActiveThreadChatRun;
  supersededRun: ActiveThreadChatRun | null;
};

type AbortRun = (run: ActiveThreadChatRun) => ActiveThreadChatRun | null;

export function useFirstThreadSubmit({
  apiUrl,
  createAnchorForSubmittedMessage,
  isRunCurrent,
  onRestoreSubmittedText,
  projectId,
  queryClient,
  requestThreadNavigation,
  runStream,
  startRun,
  visibleScope,
  visibleScopeRef,
}: {
  apiUrl: string;
  createAnchorForSubmittedMessage: CreateAnchorForSubmittedMessage;
  isRunCurrent: (run: ActiveThreadChatRun) => boolean;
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
  const currentFirstThreadRequestIdRef = useRef<string | null>(null);
  const firstThreadCreateControllerRef = useRef<AbortController | null>(null);
  const firstThreadAnchorOwnerRef = useRef<FirstThreadAnchorOwner | null>(null);
  const firstThreadStreamStopOwnerRef =
    useRef<FirstThreadStreamStopOwner | null>(null);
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

  const clearFirstThreadRunOwnership = useCallback(
    (run: ActiveThreadChatRun | null) => {
      const streamOwner = firstThreadStreamStopOwnerRef.current;
      if (
        run &&
        streamOwner &&
        streamOwner.controller === run.controller &&
        sameChatRunScope(streamOwner.scope, run.scope)
      ) {
        clearFirstThreadAnchorOwner(streamOwner.requestId);
        firstThreadStreamStopOwnerRef.current = null;
      }
    },
    [clearFirstThreadAnchorOwner],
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
    ({
      cleanupScope,
      stoppedRun,
    }: {
      cleanupScope: ChatRunScope;
      stoppedRun: ActiveThreadChatRun | null;
    }) => {
      clearFirstThreadRunOwnership(stoppedRun);

      const currentDraft = firstThreadDraftRef.current;
      if (
        !currentDraft ||
        !sameChatRunScope(currentDraft.scope, cleanupScope)
      ) {
        return;
      }

      if (currentFirstThreadRequestIdRef.current === currentDraft.requestId) {
        clearFirstThreadRequest(currentDraft.requestId, {
          clearDraft: true,
        });
        return;
      }

      setFirstThreadDraft((draft) =>
        draft?.requestId === currentDraft.requestId ? null : draft,
      );
    },
    [
      clearFirstThreadRequest,
      clearFirstThreadRunOwnership,
      firstThreadDraftRef,
    ],
  );

  const releaseFirstThreadRunOwnership = useCallback(
    (run: ActiveThreadChatRun | null) => {
      clearFirstThreadRunOwnership(run);
    },
    [clearFirstThreadRunOwnership],
  );

  const stopFirstThreadRun = useCallback(
    (run: ActiveThreadChatRun, abortRun: AbortRun) => {
      const streamOwner = firstThreadStreamStopOwnerRef.current;
      if (
        !streamOwner ||
        streamOwner.controller !== run.controller ||
        !sameChatRunScope(streamOwner.scope, run.scope)
      ) {
        return false;
      }

      const stoppedRun = abortRun(run);
      if (!stoppedRun) {
        return true;
      }

      clearFirstThreadAnchorOwner(streamOwner.requestId);
      firstThreadStreamStopOwnerRef.current = null;
      clearFirstThreadRequest(streamOwner.requestId, { clearDraft: true });
      onRestoreSubmittedText?.(streamOwner.restoreText);
      requestThreadNavigation(null);
      return true;
    },
    [
      clearFirstThreadAnchorOwner,
      clearFirstThreadRequest,
      onRestoreSubmittedText,
      requestThreadNavigation,
    ],
  );

  const stopPendingFirstThreadRequest = useCallback(() => {
    const requestId = currentFirstThreadRequestIdRef.current;

    if (!requestId) {
      return false;
    }

    const submittedText = firstThreadSubmittedTextRef.current;
    if (submittedText === null) {
      return false;
    }

    clearFirstThreadRequest(requestId, { clearDraft: true });
    onRestoreSubmittedText?.(submittedText);
    requestThreadNavigation(null);
    return true;
  }, [
    clearFirstThreadRequest,
    onRestoreSubmittedText,
    requestThreadNavigation,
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

      const previousFirstThreadRequestId =
        currentFirstThreadRequestIdRef.current;
      if (previousFirstThreadRequestId !== null) {
        requestThreadNavigation(null);
      }
      firstThreadCreateControllerRef.current?.abort();
      const createController = new AbortController();
      const requestId = String(++firstThreadRequestSequenceRef.current);
      currentFirstThreadRequestIdRef.current = requestId;
      firstThreadCreateControllerRef.current = createController;
      firstThreadSubmittedTextRef.current = submitPlan.trimmedMessage;

      setFirstThreadDraft({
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

          upsertProjectThread(queryClient, { apiUrl, projectId }, thread);
          setThreadMessages(
            queryClient,
            apiUrl,
            thread.id,
            submitPlan.pendingMessages,
          );

          const threadScope: ThreadChatRunScope = {
            apiUrl,
            projectId,
            threadId: thread.id,
          };

          const submittedText = firstThreadSubmittedTextRef.current;
          const { run: threadRun } = startRun(threadScope);
          firstThreadAnchorOwnerRef.current = {
            requestId,
            scope: threadScope,
          };

          requestThreadNavigation(thread.id);
          if (submittedText) {
            firstThreadStreamStopOwnerRef.current = {
              controller: threadRun.controller,
              requestId,
              restoreText: submittedText,
              scope: threadRun.scope,
            };
          }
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
          if (
            currentFirstThreadRequestIdRef.current === requestId &&
            sameChatRunScope(visibleScopeRef.current, runScope)
          ) {
            setFirstThreadDraft((currentDraft) =>
              currentDraft?.requestId === requestId
                ? { ...currentDraft, error: streamError, isLoading: false }
                : currentDraft,
            );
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
      clearFirstThreadRequest,
      createAnchorForSubmittedMessage,
      isRunCurrent,
      projectId,
      queryClient,
      requestThreadNavigation,
      runStream,
      startRun,
      visibleScopeRef,
    ],
  );

  return useMemo(
    () => ({
      cleanupFirstThreadScope,
      releaseFirstThreadRunOwnership,
      stopFirstThreadRun,
      stopPendingFirstThreadRequest,
      submitFirstThread,
      visibleFirstThreadDraft,
    }),
    [
      cleanupFirstThreadScope,
      releaseFirstThreadRunOwnership,
      stopFirstThreadRun,
      stopPendingFirstThreadRequest,
      submitFirstThread,
      visibleFirstThreadDraft,
    ],
  );
}

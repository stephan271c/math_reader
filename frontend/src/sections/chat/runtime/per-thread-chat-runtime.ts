"use client";

import { useAuiState, type AppendMessage } from "@assistant-ui/react";
import {
  useChatRuntime,
  type UseChatRuntimeOptions,
} from "@assistant-ui/react-ai-sdk";
import { useQueryClient } from "@tanstack/react-query";
import type { CreateUIMessage, UseChatOptions } from "@ai-sdk/react";
import type { UIMessage } from "ai";
import {
  useCallback,
  useEffect,
  useRef,
  useState,
  type RefObject,
} from "react";
import { v4 as uuidv4 } from "uuid";

import { useThreadMessages } from "@/hooks/use-server-state";
import type { CanonicalThreadId } from "@/lib/chat/canonical-thread-id";
import { canonicalThreadId } from "@/lib/chat/canonical-thread-id";
import { invalidateChatAnchorMutationScope } from "@/lib/chat/threads/anchor-cache";
import { reconcileCleanChatHistory } from "@/lib/chat/threads/history-cache";
import type { PdfChatMessage } from "@/lib/chat/types";
import { logApiError } from "@/lib/frontend-logger";
import { queryKeys } from "@/lib/query-keys";
import {
  buildMathReaderStreamAction,
  canonicalHistoryTailCursor,
  chatAnchorMutationScope,
  canonicalMessageRepository,
  mathReaderRunContext,
  prepareMathReaderStreamRequest,
  type AgentSettingsInput,
} from "./stream-request";
import type { ResumableChatScope } from "./resumable-chat";
import {
  useResumableChatSession,
  type CanonicalHistorySettlement,
  type ChatStopOutcome,
} from "./resumable-chat-session";
import type { SessionChatRuntimeCleanupIndex } from "./session-chat-runtime";
import type {
  ThreadOwnership,
  ThreadOwnershipDirectory,
  ThreadRouteOwner,
} from "./thread-ownership";

const CHAT_UI_THROTTLE_MS = 50;

export type RegisterStopHandler = (
  localThreadId: string,
  handler: () => Promise<ChatStopOutcome>,
) => () => void;

export type PerThreadChatRuntimePorts = Readonly<{
  apiUrl: string;
  chatUiThrottleMs?: number | null;
  consumePendingCreatedThreadNavigation: (
    localThreadId: string,
    remoteThreadId: CanonicalThreadId,
  ) => void;
  ownershipForCanonical: (
    owner: ThreadRouteOwner,
    canonicalThreadId: CanonicalThreadId,
  ) => ThreadOwnership | null;
  onStreamReaderSettled?: (threadId: CanonicalThreadId) => void;
  projectId: string;
  registerStopHandler: RegisterStopHandler;
  sessionRuntimeCleanupIndex: SessionChatRuntimeCleanupIndex;
  settingsRef: RefObject<AgentSettingsInput>;
  threadOwnerships: ThreadOwnershipDirectory;
}>;

/**
 * Owns one mounted thread's immutable scope, hydration, stream lifecycle, and
 * canonical settlement. Its captured API/project defaults never follow the
 * currently visible route after this assistant-ui thread has mounted.
 */
export function usePerThreadChatRuntime({
  apiUrl,
  chatUiThrottleMs,
  consumePendingCreatedThreadNavigation,
  ownershipForCanonical,
  onStreamReaderSettled,
  projectId,
  registerStopHandler,
  sessionRuntimeCleanupIndex,
  settingsRef,
  threadOwnerships,
}: PerThreadChatRuntimePorts) {
  const queryClient = useQueryClient();
  const localThreadId = useAuiState((state) => state.threadListItem.id);
  const remoteId = useAuiState((state) => state.threadListItem.remoteId);
  const remoteCanonicalId = remoteId ? canonicalThreadId(remoteId) : null;
  const metadataProjectId = useAuiState((state) => {
    const custom = state.threadListItem.custom;
    if (!custom || typeof custom !== "object") return undefined;
    const value = (custom as { projectId?: unknown }).projectId;
    return typeof value === "string" ? value : undefined;
  });
  const isRunning = useAuiState((state) => state.thread.isRunning);
  const [[initialApiUrl, initialProjectId]] = useState(
    () => [apiUrl, projectId] as const,
  );
  const readOwnership = useCallback(() => {
    return (
      threadOwnerships.get(localThreadId) ??
      (remoteCanonicalId
        ? ownershipForCanonical(
            {
              apiUrl: initialApiUrl,
              projectId: metadataProjectId ?? initialProjectId,
            },
            remoteCanonicalId,
          )
        : null)
    );
  }, [
    initialApiUrl,
    initialProjectId,
    localThreadId,
    metadataProjectId,
    ownershipForCanonical,
    remoteCanonicalId,
    threadOwnerships,
  ]);
  const ownership = readOwnership();
  const ownedApiUrl = ownership?.apiUrl ?? initialApiUrl;
  const ownedProjectId =
    ownership?.projectId ?? metadataProjectId ?? initialProjectId;
  const messagesQuery = useThreadMessages(ownedApiUrl, remoteCanonicalId, {
    enabled: remoteCanonicalId !== null,
    staleTime: Infinity,
  });
  const hydratedAtRef = useRef(0);
  const initialHydrationImportedRef = useRef(false);
  const settlementAttemptRef = useRef(0);
  const pendingCleanSettlementRef = useRef<number | null>(null);
  const resumableScope = (
    remoteCanonicalId
      ? { apiUrl: ownedApiUrl, threadId: remoteCanonicalId }
      : ownership?.lifecycle.state === "ready"
        ? {
            apiUrl: ownership.apiUrl,
            threadId: ownership.lifecycle.canonicalThreadId,
          }
        : null
  ) satisfies ResumableChatScope | null;

  const resolveCanonicalThreadId = useCallback((): CanonicalThreadId => {
    if (remoteCanonicalId) return remoteCanonicalId;
    const lifecycle = readOwnership()?.lifecycle;
    if (lifecycle?.state !== "ready") {
      throw new Error("Chat thread initialization did not settle.");
    }
    return lifecycle.canonicalThreadId;
  }, [readOwnership, remoteCanonicalId]);

  const settleCanonicalHistory = useCallback(
    (threadId: CanonicalThreadId, settlement: CanonicalHistorySettlement) => {
      const settlementAttempt = ++settlementAttemptRef.current;
      const owner = ownershipForCanonical(
        { apiUrl: ownedApiUrl, projectId: ownedProjectId },
        threadId,
      );
      const targetApiUrl = owner?.apiUrl ?? ownedApiUrl;
      const targetProjectId = owner?.projectId ?? ownedProjectId;
      void invalidateChatAnchorMutationScope(
        queryClient,
        targetApiUrl,
        settlement.anchorMutationScope,
      );
      if (targetProjectId) {
        void queryClient.invalidateQueries({
          queryKey: queryKeys.projectThreadsRoot(targetApiUrl, targetProjectId),
        });
      }
      const messagesKey = queryKeys.threadMessages(targetApiUrl, threadId);
      if (settlement.kind === "reconcile") {
        void queryClient.invalidateQueries({
          queryKey: messagesKey,
          exact: true,
        });
        return;
      }
      if (pendingCleanSettlementRef.current !== null) {
        void queryClient.invalidateQueries({
          queryKey: messagesKey,
          exact: true,
        });
        return;
      }
      pendingCleanSettlementRef.current = settlementAttempt;
      void reconcileCleanChatHistory(
        queryClient,
        targetApiUrl,
        threadId,
        settlement,
        {
          isCurrent: () => settlementAttemptRef.current === settlementAttempt,
        },
      )
        .then(() => {
          if (settlementAttemptRef.current !== settlementAttempt) return;
          if (!settlement.requireExistingMessage) {
            hydratedAtRef.current =
              queryClient.getQueryState(messagesKey)?.dataUpdatedAt ?? 0;
          }
        })
        .catch((error: unknown) => {
          logApiError("Failed to reconcile completed chat history", error);
          void queryClient.invalidateQueries({
            queryKey: messagesKey,
            exact: true,
          });
        })
        .finally(() => {
          if (pendingCleanSettlementRef.current === settlementAttempt) {
            pendingCleanSettlementRef.current = null;
          }
        });
    },
    [ownedApiUrl, ownedProjectId, ownershipForCanonical, queryClient],
  );

  const resumableSession = useResumableChatSession(
    resumableScope,
    {
      resolveSubmissionScope() {
        const canonicalId = resolveCanonicalThreadId();
        const owner = readOwnership();
        return {
          apiUrl: owner?.apiUrl ?? ownedApiUrl,
          threadId: canonicalId,
        };
      },
      prepareSendMessagesRequest(options, scope) {
        const action = buildMathReaderStreamAction({
          fallbackSettings: settingsRef.current,
          messages: options.messages,
          requestMetadata: options.requestMetadata,
          trigger: options.trigger,
        });
        return {
          anchorMutationScope: chatAnchorMutationScope(action),
          request: prepareMathReaderStreamRequest({
            action,
            apiUrl: scope.apiUrl,
            canonicalThreadId: scope.threadId,
          }),
          tailCursor: canonicalHistoryTailCursor(action, options.messages),
        };
      },
      onSubmissionStarted(scope) {
        consumePendingCreatedThreadNavigation(localThreadId, scope.threadId);
      },
      settleCanonicalHistory,
    },
    {
      onTerminalObservationEnd: ({ scope }) =>
        onStreamReaderSettled?.(scope.threadId),
    },
  );

  // The pinned adapter forwards unclaimed options to useChat, but its public
  // option alias has not yet included useChat's stable throttle field.
  const chatRuntimeOptions = {
    transport: resumableSession.transport,
    generateId: uuidv4,
    toCreateMessage: createPdfChatMessage,
    onFinish: resumableSession.handleSettlement,
    ...(chatUiThrottleMs === null
      ? {}
      : { throttle: chatUiThrottleMs ?? CHAT_UI_THROTTLE_MS }),
  } satisfies UseChatRuntimeOptions<PdfChatMessage> &
    Partial<Pick<UseChatOptions<PdfChatMessage>, "throttle">>;
  const runtime = useChatRuntime<PdfChatMessage>(chatRuntimeOptions);

  const stopActiveRun = useCallback(
    () => resumableSession.stop(() => runtime.thread.cancelRun()),
    [resumableSession, runtime],
  );

  useEffect(
    () => registerStopHandler(localThreadId, stopActiveRun),
    [localThreadId, registerStopHandler, stopActiveRun],
  );

  useEffect(() => {
    if (!remoteCanonicalId || !ownedProjectId) return;
    return sessionRuntimeCleanupIndex.register(
      {
        apiUrl: ownedApiUrl,
        projectId: ownedProjectId,
        threadId: remoteCanonicalId,
      },
      () =>
        resumableSession.detachAfterDeletion(() => runtime.thread.cancelRun()),
    );
  }, [
    ownedApiUrl,
    ownedProjectId,
    remoteCanonicalId,
    resumableSession,
    runtime,
    sessionRuntimeCleanupIndex,
  ]);

  useEffect(() => {
    if (!remoteCanonicalId) return;
    if (
      messagesQuery.data &&
      messagesQuery.dataUpdatedAt &&
      messagesQuery.dataUpdatedAt !== hydratedAtRef.current &&
      (!isRunning ||
        (!initialHydrationImportedRef.current &&
          resumableSession.hasRefreshRecoveryCandidate()))
    ) {
      hydratedAtRef.current = messagesQuery.dataUpdatedAt;
      runtime.thread.importExternalState(
        canonicalMessageRepository(messagesQuery.data),
      );
      initialHydrationImportedRef.current = true;
      resumableSession.releaseHydration("ready");
      return;
    }
    if (messagesQuery.isError && !messagesQuery.data) {
      resumableSession.releaseHydration("failed");
    }
  }, [
    isRunning,
    messagesQuery.data,
    messagesQuery.dataUpdatedAt,
    messagesQuery.isError,
    remoteCanonicalId,
    resumableSession,
    runtime,
  ]);

  return runtime;
}

export function createPdfChatMessage<UI_MESSAGE extends UIMessage = UIMessage>(
  message: AppendMessage,
): CreateUIMessage<UI_MESSAGE> {
  const context = mathReaderRunContext(message.runConfig);
  const sourceId = message.sourceId?.trim();
  return {
    id: uuidv4(),
    role: message.role,
    parts: message.content
      .filter((part) => part.type === "text")
      .map((part) => ({ type: "text" as const, text: part.text })),
    metadata: {
      ...(context?.selections.length ? { selections: context.selections } : {}),
      ...(sourceId
        ? {
            backend_message_id: sourceId,
            edit_target_message_id: sourceId,
          }
        : {}),
    },
  } as unknown as CreateUIMessage<UI_MESSAGE>;
}

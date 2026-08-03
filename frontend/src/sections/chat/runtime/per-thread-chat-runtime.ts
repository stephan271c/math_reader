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
  useSyncExternalStore,
  type RefObject,
} from "react";
import { toast } from "sonner";
import { v4 as uuidv4 } from "uuid";

import {
  loadOlderChatThreadMessages,
  synchronizeChatThreadMessages,
  useThreadMessages,
} from "@/hooks/use-server-state";
import type { CanonicalThreadId } from "@/lib/chat/canonical-thread-id";
import { canonicalThreadId } from "@/lib/chat/canonical-thread-id";
import {
  invalidateChatAnchorMutationScope,
  type ChatAnchorMutationScope,
} from "@/lib/chat/threads/anchor-cache";
import type { CanonicalChatHistory } from "@/lib/chat/threads/history-cache";
import type { PdfChatMessage } from "@/lib/chat/types";
import { queryKeys } from "@/lib/query-keys";
import {
  buildMathReaderStreamAction,
  canonicalMessageRepository,
  mathReaderRunContext,
  prepareMathReaderStreamRequest,
  type AgentSettingsInput,
} from "./stream-request";
import type { ResumableChatScope } from "./resumable-chat";
import {
  useResumableChatSession,
  type ChatStopOutcome,
} from "./resumable-chat-session";
import { ChatThreadObservationState } from "./chat-thread-observation";
import type { ChatThreadPresentationStore } from "./chat-thread-presentation";
import type { SessionCleanupRegistry } from "./session-chat-runtime";
import type {
  ThreadOwnership,
  ThreadOwnershipDirectory,
  ThreadRouteOwner,
} from "./thread-ownership";

const INCOMPLETE_RESPONSE_NOTICE =
  "The assistant did not complete a response. You can retry this message.";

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
  projectId: string;
  registerStopHandler: RegisterStopHandler;
  sessionCleanupRegistry: SessionCleanupRegistry;
  settingsRef: RefObject<AgentSettingsInput>;
  presentationStore: ChatThreadPresentationStore;
  threadOwnerships: ThreadOwnershipDirectory;
}>;

/**
 * Owns one mounted thread's immutable scope, canonical projection, and
 * disposable stream readers. Its captured API/project defaults never follow the
 * currently visible route after this assistant-ui thread has mounted.
 */
export function usePerThreadChatRuntime({
  apiUrl,
  chatUiThrottleMs,
  consumePendingCreatedThreadNavigation,
  ownershipForCanonical,
  projectId,
  registerStopHandler,
  sessionCleanupRegistry,
  settingsRef,
  presentationStore,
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
  const ownsPromotedCanonicalRuntime =
    ownership?.lifecycle.state === "ready" &&
    ownership.localThreadId !== ownership.lifecycle.canonicalThreadId;
  const ownedApiUrl = ownership?.apiUrl ?? initialApiUrl;
  const ownedProjectId =
    ownership?.projectId ?? metadataProjectId ?? initialProjectId;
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
  const observedCanonicalId = resumableScope?.threadId ?? null;
  const observedApiUrl = resumableScope?.apiUrl ?? ownedApiUrl;
  const [observationState] = useState(() => new ChatThreadObservationState());
  const [isLoadingOlderMessages, setIsLoadingOlderMessages] = useState(false);
  const messagesQuery = useThreadMessages(observedApiUrl, observedCanonicalId, {
    enabled: observedCanonicalId !== null,
    requiredCanonicalRevision: () =>
      observedCanonicalId
        ? observationState.newestCanonicalRevision(observedCanonicalId)
        : -1,
    // One initial fetch plus three Query-owned retries bounds convergence at
    // the same four HTTP attempts as the former two-phase workflow.
    retry: 3,
    retryDelay: 0,
    staleTime: Infinity,
  });
  const observationSnapshot = useSyncExternalStore(
    observationState.subscribe,
    observationState.getSnapshot,
    observationState.getSnapshot,
  );
  const importedHistoryRef = useRef<
    Readonly<{ history: CanonicalChatHistory; sequence: number }> | undefined
  >(undefined);
  const initialHydrationImportedRef = useRef(false);
  const requestedHistoryTargetRef = useRef<
    | Readonly<{
        apiUrl: string;
        revision: number;
        threadId: CanonicalThreadId;
      }>
    | undefined
  >(undefined);
  const historySynchronizationRef = useRef<
    | Readonly<{
        abortController: AbortController;
        apiUrl: string;
        threadId: CanonicalThreadId;
      }>
    | undefined
  >(undefined);
  const ownedSubmissionRef = useRef(false);
  const ownedAnchorMutationScopeRef = useRef<ChatAnchorMutationScope>({
    kind: "unknown",
  });
  const sawRunningObservationRef = useRef(false);
  const incompleteCheckRef = useRef<
    Readonly<{ revision: number; sequence: number }> | undefined
  >(undefined);

  const resolveCanonicalThreadId = useCallback((): CanonicalThreadId => {
    if (remoteCanonicalId) return remoteCanonicalId;
    const lifecycle = readOwnership()?.lifecycle;
    if (lifecycle?.state !== "ready") {
      throw new Error("Chat thread initialization did not settle.");
    }
    return lifecycle.canonicalThreadId;
  }, [readOwnership, remoteCanonicalId]);

  const resumableSession = useResumableChatSession(resumableScope, {
    observation: observationState,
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
      ownedAnchorMutationScopeRef.current =
        action.kind === "submit"
          ? {
              kind: "exact",
              targets: action.selections.flatMap((selection) =>
                selection.pages.map((page) => ({
                  documentId: selection.document_id,
                  pageIndex: page.page_index,
                })),
              ),
            }
          : { kind: "unknown" };
      return prepareMathReaderStreamRequest({
        action,
        apiUrl: scope.apiUrl,
        canonicalThreadId: scope.threadId,
      });
    },
    onSubmissionStarted(scope) {
      ownedSubmissionRef.current = true;
      consumePendingCreatedThreadNavigation(localThreadId, scope.threadId);
    },
  });

  // Leave production unthrottled so every streamed UI-message chunk can paint.
  // The optional value exists only for focused scheduling tests. The pinned
  // adapter forwards unclaimed options to useChat, but its public option alias
  // has not yet included useChat's stable throttle field.
  const chatRuntimeOptions = {
    transport: resumableSession.transport,
    generateId: uuidv4,
    toCreateMessage: createPdfChatMessage,
    ...(typeof chatUiThrottleMs === "number"
      ? { throttle: chatUiThrottleMs }
      : {}),
  } satisfies UseChatRuntimeOptions<PdfChatMessage> &
    Partial<Pick<UseChatOptions<PdfChatMessage>, "throttle">>;
  const runtime = useChatRuntime<PdfChatMessage>(chatRuntimeOptions);
  const streamConnection = useSyncExternalStore(
    resumableSession.subscribeConnection,
    resumableSession.getConnection,
    resumableSession.getConnection,
  );
  const mustAwaitRunningOrParserSettlement = useCallback(
    () =>
      ownedSubmissionRef.current &&
      !sawRunningObservationRef.current &&
      isRunning &&
      resumableSession.hasPendingOrActiveStreamCapability(),
    [isRunning, resumableSession],
  );

  const stopActiveRun = useCallback(
    () => resumableSession.stop(() => runtime.thread.cancelRun()),
    [resumableSession, runtime],
  );

  const loadOlderMessages = useCallback(async () => {
    if (!observedCanonicalId || isLoadingOlderMessages) return;
    setIsLoadingOlderMessages(true);
    try {
      await loadOlderChatThreadMessages(
        queryClient,
        observedApiUrl,
        observedCanonicalId,
      );
    } finally {
      setIsLoadingOlderMessages(false);
    }
  }, [
    isLoadingOlderMessages,
    observedApiUrl,
    observedCanonicalId,
    queryClient,
  ]);

  useEffect(
    () => registerStopHandler(localThreadId, stopActiveRun),
    [localThreadId, registerStopHandler, stopActiveRun],
  );

  useEffect(() => {
    if (!observedCanonicalId) {
      observationState.disconnect();
      return;
    }
    observationState.connect({
      apiUrl: observedApiUrl,
      threadId: observedCanonicalId,
    });
    return () => observationState.disconnect();
  }, [observationState, observedApiUrl, observedCanonicalId]);

  useEffect(
    () => () => {
      historySynchronizationRef.current?.abortController.abort();
      historySynchronizationRef.current = undefined;
    },
    [observedApiUrl, observedCanonicalId],
  );

  useEffect(() => {
    presentationStore.set(localThreadId, {
      activity: observationSnapshot.observation?.activity ?? "idle",
      hasMoreOlderMessages: messagesQuery.data?.hasMoreOlder ?? false,
      isLoadingOlderMessages,
      loadOlderMessages,
      observationConnection: observationSnapshot.connection,
      streamConnection,
    });
  }, [
    localThreadId,
    isLoadingOlderMessages,
    loadOlderMessages,
    messagesQuery.data?.hasMoreOlder,
    observationSnapshot.connection,
    observationSnapshot.observation?.activity,
    presentationStore,
    streamConnection,
  ]);

  useEffect(
    () => () => presentationStore.delete(localThreadId),
    [localThreadId, presentationStore],
  );

  useEffect(() => {
    if (!remoteCanonicalId || !ownedProjectId) return;
    return sessionCleanupRegistry.register(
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
    sessionCleanupRegistry,
  ]);

  useEffect(() => {
    const observation = observationSnapshot.observation;
    if (!observation) return;
    if (observation.activity === "running") {
      if (ownedSubmissionRef.current) {
        sawRunningObservationRef.current = true;
      }
      if (isRunning && !resumableSession.hasPendingOrActiveStreamCapability()) {
        runtime.thread.cancelRun();
      }
      return;
    }
    if (observationState.getSnapshot().observation !== observation) return;
    if (mustAwaitRunningOrParserSettlement()) return;

    resumableSession.acceptIdleObservation(observation.threadId);
    if (isRunning) runtime.thread.cancelRun();
    const ownedSubmissionWasRunning = sawRunningObservationRef.current;
    ownedSubmissionRef.current = false;
    if (!ownedSubmissionWasRunning) return;
    sawRunningObservationRef.current = false;
    incompleteCheckRef.current = {
      revision: observation.canonicalRevision,
      sequence: observationSnapshot.sequence,
    };
    const anchorMutationScope = ownedAnchorMutationScopeRef.current;
    ownedAnchorMutationScopeRef.current = { kind: "unknown" };
    void invalidateChatAnchorMutationScope(
      queryClient,
      ownedApiUrl,
      anchorMutationScope,
    );
    if (ownedProjectId) {
      void queryClient.invalidateQueries({
        queryKey: queryKeys.projectThreadsRoot(ownedApiUrl, ownedProjectId),
      });
    }
  }, [
    isRunning,
    observationSnapshot.observation,
    observationSnapshot.sequence,
    observationState,
    mustAwaitRunningOrParserSettlement,
    ownedApiUrl,
    ownedProjectId,
    queryClient,
    resumableSession,
    runtime,
  ]);

  useEffect(() => {
    const history = messagesQuery.data;
    const pending = incompleteCheckRef.current;
    const observation = observationSnapshot.observation;
    if (!history || !observation || observation.activity !== "idle") return;
    const noticeId = `chat-incomplete:${observedApiUrl}:${observation.threadId}`;
    const lastCanonicalMessage = history.messages.at(-1);
    if (lastCanonicalMessage?.role === "assistant") {
      toast.dismiss(noticeId);
    }
    if (
      !pending ||
      pending.sequence !== observationSnapshot.sequence ||
      history.canonicalRevision < pending.revision
    ) {
      return;
    }
    incompleteCheckRef.current = undefined;
    if (lastCanonicalMessage?.role !== "user") return;
    toast.warning(INCOMPLETE_RESPONSE_NOTICE, { id: noticeId });
  }, [
    messagesQuery.data,
    observationSnapshot.observation,
    observationSnapshot.sequence,
    observedApiUrl,
  ]);

  useEffect(() => {
    const observation = observationSnapshot.observation;
    const loadedRevision = messagesQuery.data?.canonicalRevision ?? -1;
    if (
      !observedCanonicalId ||
      !observation ||
      (observation.activity === "running" &&
        resumableSession.hasActiveStreamCapability())
    ) {
      return;
    }
    if (loadedRevision >= observation.canonicalRevision) {
      requestedHistoryTargetRef.current = undefined;
      return;
    }
    const requestedTarget = requestedHistoryTargetRef.current;
    const currentTarget = {
      apiUrl: observedApiUrl,
      revision: observation.canonicalRevision,
      threadId: observedCanonicalId,
    } as const;
    if (messagesQuery.isFetching) {
      if (
        !requestedTarget ||
        requestedTarget.apiUrl !== observedApiUrl ||
        requestedTarget.threadId !== observedCanonicalId
      ) {
        requestedHistoryTargetRef.current = currentTarget;
      }
      return;
    }
    if (historySynchronizationRef.current) return;
    if (
      requestedTarget?.apiUrl === observedApiUrl &&
      requestedTarget.threadId === observedCanonicalId &&
      requestedTarget.revision === observation.canonicalRevision
    ) {
      return;
    }
    requestedHistoryTargetRef.current = currentTarget;
    const abortController = new AbortController();
    historySynchronizationRef.current = {
      abortController,
      apiUrl: observedApiUrl,
      threadId: observedCanonicalId,
    };
    void synchronizeChatThreadMessages(
      queryClient,
      observedApiUrl,
      observedCanonicalId,
      loadedRevision,
      abortController.signal,
    )
      .catch(() => {
        if (abortController.signal.aborted) return;
        // A revision gap or invalid boundary recovers through one bounded cold
        // page. Network errors use the same Query-owned retry policy.
        void queryClient.invalidateQueries(
          {
            exact: true,
            queryKey: queryKeys.threadMessages(
              observedApiUrl,
              observedCanonicalId,
            ),
            refetchType: "active",
          },
          { cancelRefetch: false },
        );
      })
      .finally(() => {
        const active = historySynchronizationRef.current;
        if (active?.abortController === abortController) {
          historySynchronizationRef.current = undefined;
        }
      });
  }, [
    messagesQuery.data?.canonicalRevision,
    messagesQuery.isFetching,
    observationSnapshot.observation,
    observedCanonicalId,
    observedApiUrl,
    queryClient,
    resumableSession,
  ]);

  useEffect(() => {
    const history = messagesQuery.data;
    const observation = observationSnapshot.observation;
    if (!history) {
      if (messagesQuery.isError) resumableSession.releaseHydration("failed");
      return;
    }
    const observationCanHandoff =
      !(
        observation?.activity === "idle" && mustAwaitRunningOrParserSettlement()
      ) &&
      (observation?.activity === "idle" ||
        (observation?.activity === "running" &&
          !resumableSession.hasPendingOrActiveStreamCapability())) &&
      history.canonicalRevision >= observation.canonicalRevision;
    // A promoted draft still owns the parser repository under its original
    // local ID. Its first canonical history read may be empty or human-only,
    // so only the authoritative idle handoff may import that history.
    const initialHydrationCanImport =
      !initialHydrationImportedRef.current &&
      !ownsPromotedCanonicalRuntime &&
      (!isRunning || resumableSession.hasActiveStreamCapability());
    const observationAlreadyImported =
      importedHistoryRef.current?.history === history &&
      importedHistoryRef.current.sequence === observationSnapshot.sequence;
    if (
      !initialHydrationCanImport &&
      (!observationCanHandoff || observationAlreadyImported)
    ) {
      return;
    }
    const importCanonicalHistory = () => {
      runtime.thread.importExternalState(
        canonicalMessageRepository(history.messages),
      );
      importedHistoryRef.current = {
        history,
        sequence: observationSnapshot.sequence,
      };
      initialHydrationImportedRef.current = true;
      resumableSession.releaseHydration("ready");
    };
    if (initialHydrationCanImport) {
      importCanonicalHistory();
      return;
    }
    // Let assistant-ui publish its final cancellation/parser snapshot before
    // replacing that ephemeral repository with the canonical SQL transcript.
    const timeout = globalThis.setTimeout(importCanonicalHistory, 0);
    return () => globalThis.clearTimeout(timeout);
  }, [
    isRunning,
    messagesQuery.data,
    messagesQuery.isError,
    mustAwaitRunningOrParserSettlement,
    observationSnapshot.observation,
    observationSnapshot.sequence,
    ownsPromotedCanonicalRuntime,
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
            edit_target_message_id: sourceId,
          }
        : {}),
    },
  } as unknown as CreateUIMessage<UI_MESSAGE>;
}

"use client";

import { useAuiState, type AppendMessage } from "@assistant-ui/react";
import { flushTapSync } from "@assistant-ui/tap";
import type { UseChatRuntimeOptions } from "@assistant-ui/react-ai-sdk";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import type { CreateUIMessage } from "@ai-sdk/react";
import type { UIMessage } from "ai";
import {
  useCallback,
  useEffect,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
  useSyncExternalStore,
} from "react";
import { toast } from "sonner";
import { v4 as uuidv4 } from "uuid";

import {
  loadOlderChatThreadMessages,
  useThreadMessages,
} from "@/hooks/use-server-state";
import type { CanonicalThreadId } from "@/lib/chat/canonical-thread-id";
import { canonicalThreadId } from "@/lib/chat/canonical-thread-id";
import {
  invalidateChatAnchorMutationScope,
  type ChatAnchorMutationScope,
} from "@/lib/chat/threads/anchor-cache";
import { invalidateLlmCatalogsBestEffort } from "@/lib/chat/model-catalog-cache";
import type { CanonicalChatHistory } from "@/lib/chat/threads/history-cache";
import {
  invalidateThreadSelectionHighlightMutationScope,
  type ThreadSelectionHighlightMutationScope,
} from "@/lib/chat/threads/selection-highlight-cache";
import type {
  PdfChatMessage,
  SavedArtifactDisplayData,
} from "@/lib/chat/types";
import { refreshSavedArtifact } from "@/lib/chat/saved-artifact-results";
import { chatDraftStore } from "@/lib/chat/drafts";
import { aiSdkPdfChatDataPartSchemas } from "@/lib/chat/ai-sdk-data-part-schemas";
import { updateLlmTaskSelection } from "@/lib/api/llm-task-selections";
import { queryKeys } from "@/lib/query-keys";
import {
  supportedReasoningEffort,
  type ReasoningEffort,
} from "@/lib/chat/reasoning-control";
import {
  buildMathReaderStreamAction,
  canonicalMessageRepository,
  mathReaderRunContext,
  prepareMathReaderStreamRequest,
} from "./stream-request";
import type { ResumableChatScope } from "./resumable-chat";
import {
  useResumableChatSession,
  type ChatStopOutcome,
  type ResumableChatSessionDependencies,
} from "./resumable-chat-session";
import { ChatThreadObservationState } from "./chat-thread-observation";
import type { ChatThreadPresentationStore } from "./chat-thread-presentation";
import type { SessionCleanupRegistry } from "./session-chat-runtime";
import type { SubmissionSettlement } from "./chat-runtime-coordinator";
import type {
  ThreadOwnership,
  ThreadOwnershipDirectory,
  ThreadRouteOwner,
} from "./thread-ownership";
import { loadChatModelCatalog } from "./chat-model-selection";
import { useChatRuntimeWithClearError } from "./use-chat-runtime-with-clear-error";

const INCOMPLETE_RESPONSE_NOTICE =
  "The assistant did not complete a response. You can retry this message.";
const LIVE_MODEL_E2E_USES_EPHEMERAL_SELECTION =
  process.env.NEXT_PUBLIC_LIVE_MODEL_E2E === "1";

export function responseLostIdleSettlement(
  startCanonicalRevision: number | undefined,
  idleCanonicalRevision: number,
  responseLossObservationSequence: number,
  idleObservationSequence: number,
): "admitted" | "retired" | null {
  if (idleObservationSequence <= responseLossObservationSequence) return null;
  if (startCanonicalRevision === undefined) return null;
  if (idleCanonicalRevision > startCanonicalRevision) return "admitted";
  return idleCanonicalRevision === startCanonicalRevision ? "retired" : null;
}

export function canonicalHistoryImportIsAllowed({
  hasPendingTranscriptRestore,
  initialHydrationCanImport,
  observationAlreadyImported,
  observationCanHandoff,
}: Readonly<{
  hasPendingTranscriptRestore: boolean;
  initialHydrationCanImport: boolean;
  observationAlreadyImported: boolean;
  observationCanHandoff: boolean;
}>): boolean {
  if (hasPendingTranscriptRestore) return observationCanHandoff;
  return (
    initialHydrationCanImport ||
    (observationCanHandoff && !observationAlreadyImported)
  );
}

export function canonicalHistoryHandoffIsCurrent({
  activity,
  hasPendingOrActiveStreamCapability,
  historyCanonicalRevision,
  mustAwaitRunningOrParserSettlement,
  observationCanonicalRevision,
}: Readonly<{
  activity: "idle" | "running" | null;
  hasPendingOrActiveStreamCapability: boolean;
  historyCanonicalRevision: number;
  mustAwaitRunningOrParserSettlement: boolean;
  observationCanonicalRevision: number | null;
}>): boolean {
  if (activity === null || observationCanonicalRevision === null) return false;
  return (
    !(activity === "idle" && mustAwaitRunningOrParserSettlement) &&
    (activity === "idle" ||
      (activity === "running" && !hasPendingOrActiveStreamCapability)) &&
    historyCanonicalRevision >= observationCanonicalRevision
  );
}

export type RegisterStopHandler = (
  localThreadId: string,
  handler: () => Promise<ChatStopOutcome>,
) => () => void;

export type PerThreadChatRuntimePorts = Readonly<{
  apiUrl: string;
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
  presentationStore: ChatThreadPresentationStore;
  reportSubmissionSettlement: (settlement: SubmissionSettlement) => void;
  threadOwnerships: ThreadOwnershipDirectory;
}>;

/**
 * Owns one mounted thread's immutable scope, canonical projection, and
 * disposable stream readers. Its configured API transport and captured project
 * never follow the
 * currently visible route after this assistant-ui thread has mounted.
 */
export function usePerThreadChatRuntime(
  {
    apiUrl,
    consumePendingCreatedThreadNavigation,
    ownershipForCanonical,
    projectId,
    registerStopHandler,
    sessionCleanupRegistry,
    presentationStore,
    reportSubmissionSettlement,
    threadOwnerships,
  }: PerThreadChatRuntimePorts,
  resumableChatSessionDependencies?: ResumableChatSessionDependencies,
) {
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
  const [initialApiUrl] = useState(apiUrl);
  const [initialProjectId] = useState(projectId);
  function readOwnership() {
    return (
      threadOwnerships.get(localThreadId) ??
      (remoteCanonicalId
        ? ownershipForCanonical(
            {
              projectId: metadataProjectId ?? initialProjectId,
            },
            remoteCanonicalId,
          )
        : null)
    );
  }
  const ownership = readOwnership();
  const ownsPromotedCanonicalRuntime =
    ownership?.lifecycle.state === "ready" &&
    ownership.localThreadId !== ownership.lifecycle.canonicalThreadId;
  const ownedProjectId =
    ownership?.projectId ?? metadataProjectId ?? initialProjectId;
  const chatModelCatalogQuery = useQuery({
    queryKey: queryKeys.llmChatModelCatalog(),
    queryFn: () => loadChatModelCatalog(initialApiUrl),
    staleTime: 30_000,
  });
  const [modelKey, setModelKey] = useState<string | null | undefined>(
    undefined,
  );
  const [reasoningEffort, setReasoningEffort] =
    useState<ReasoningEffort | null>(null);
  const selectionSaveQueueRef = useRef<Promise<void>>(Promise.resolve());
  const hasModelOverrideRef = useRef(false);
  const resumableScope = (
    remoteCanonicalId
      ? { threadId: remoteCanonicalId }
      : ownership?.lifecycle.state === "ready"
        ? {
            threadId: ownership.lifecycle.canonicalThreadId,
          }
        : null
  ) satisfies ResumableChatScope | null;
  const observedCanonicalId = resumableScope?.threadId ?? null;
  const observedApiUrl = initialApiUrl;
  const [observationState] = useState(
    () => new ChatThreadObservationState(initialApiUrl),
  );
  const [isLoadingOlderMessages, setIsLoadingOlderMessages] = useState(false);
  const [hasAcceptedLocalHumanMessage, setHasAcceptedLocalHumanMessage] =
    useState(false);
  const [transcriptRestoreRequestId, setTranscriptRestoreRequestId] =
    useState(0);
  const messagesQuery = useThreadMessages(observedApiUrl, observedCanonicalId, {
    enabled: observedCanonicalId !== null,
    requiredCanonicalRevision: () =>
      observedCanonicalId
        ? observationState.newestCanonicalRevision(observedCanonicalId)
        : -1,
    // One initial fetch plus three Query-owned retries bounds cold-page
    // convergence at four HTTP attempts.
    retry: 3,
    retryDelay: 0,
    staleTime: Infinity,
  });
  const refreshedArtifactReceiptsRef = useRef(new Set<string>());
  const reconcileSavedArtifact = useCallback(
    (receipt: SavedArtifactDisplayData) => {
      const receiptKey = JSON.stringify([
        receipt.project_id,
        receipt.artifact_id,
        receipt.updated_at,
      ]);
      if (refreshedArtifactReceiptsRef.current.has(receiptKey)) return;
      refreshedArtifactReceiptsRef.current.add(receiptKey);
      void refreshSavedArtifact(queryClient, receipt);
    },
    [queryClient],
  );
  useEffect(() => {
    for (const message of messagesQuery.data?.messages ?? []) {
      for (const part of message.parts) {
        if (part.type === "data-saved-artifact-result") {
          reconcileSavedArtifact(part.data);
        }
      }
    }
  }, [messagesQuery.data?.messages, reconcileSavedArtifact]);
  useEffect(() => {
    const historyReady =
      observedCanonicalId === null || messagesQuery.isSuccess;
    const catalog = chatModelCatalogQuery.data;
    if (!catalog || !historyReady || hasModelOverrideRef.current) return;
    const availableKeys = new Set(
      catalog.options
        .filter((option) => option.available)
        .map((option) => option.key),
    );
    const nextModelKey =
      catalog.persistedOptionKey &&
      availableKeys.has(catalog.persistedOptionKey)
        ? catalog.persistedOptionKey
        : null;
    setModelKey(nextModelKey);
    const option = catalog.options.find(
      (candidate) => candidate.key === nextModelKey,
    );
    setReasoningEffort(
      supportedReasoningEffort(
        option?.reasoningControl ?? null,
        nextModelKey === catalog.persistedOptionKey
          ? catalog.persistedReasoningEffort
          : null,
      ),
    );
  }, [
    chatModelCatalogQuery.data,
    messagesQuery.isSuccess,
    observedCanonicalId,
  ]);
  const observationSnapshot = useSyncExternalStore(
    observationState.subscribe,
    observationState.getSnapshot,
    observationState.getSnapshot,
  );
  const importedHistoryRef = useRef<
    Readonly<{ history: CanonicalChatHistory; sequence: number }> | undefined
  >(undefined);
  const initialHydrationImportedRef = useRef(false);
  const lastRestoredRequestIdRef = useRef(0);
  const requestedHistoryTargetRef = useRef<
    | Readonly<{
        revision: number;
        threadId: CanonicalThreadId;
      }>
    | undefined
  >(undefined);
  const ownedSubmissionRef = useRef(false);
  const ownedSubmissionStopRequestedRef = useRef(false);
  const ownedAnchorMutationScopeRef = useRef<ChatAnchorMutationScope>({
    kind: "unknown",
  });
  const ownedSelectionHighlightMutationScopeRef =
    useRef<ThreadSelectionHighlightMutationScope>({ kind: "unknown" });
  const sawRunningObservationRef = useRef(false);
  const selectionGeometryFreshnessInvalidatedRef = useRef(false);
  const handoffSubmissionRef = useRef<
    | Readonly<{
        id: string;
        responseLossObservationSequence?: number;
        state: "prepared" | "started" | "response-lost" | "admitted";
        startCanonicalRevision?: number;
      }>
    | undefined
  >(undefined);
  const incompleteCheckRef = useRef<
    Readonly<{ revision: number; sequence: number }> | undefined
  >(undefined);

  function resolveCanonicalThreadId(): CanonicalThreadId {
    if (remoteCanonicalId) return remoteCanonicalId;
    const lifecycle = readOwnership()?.lifecycle;
    if (lifecycle?.state !== "ready") {
      throw new Error("Chat thread initialization did not settle.");
    }
    return lifecycle.canonicalThreadId;
  }
  const invalidateOwnedSelectionGeometry = useCallback(
    async (threadId: CanonicalThreadId) => {
      if (selectionGeometryFreshnessInvalidatedRef.current) return;
      selectionGeometryFreshnessInvalidatedRef.current = true;
      await Promise.all([
        invalidateChatAnchorMutationScope(
          queryClient,
          ownedAnchorMutationScopeRef.current,
        ),
        invalidateThreadSelectionHighlightMutationScope(queryClient, {
          projectId: ownedProjectId,
          scope: ownedSelectionHighlightMutationScopeRef.current,
          threadId,
        }),
      ]);
    },
    [ownedProjectId, queryClient],
  );

  const resumableSession = useResumableChatSession(
    initialApiUrl,
    resumableScope,
    {
      observation: observationState,
      resolveSubmissionScope() {
        const canonicalId = resolveCanonicalThreadId();
        return {
          threadId: canonicalId,
        };
      },
      prepareSendMessagesRequest(options, scope) {
        const localSubmissionId =
          mathReaderRunContext(options.requestMetadata)?.localSubmissionId ??
          options.messages.at(-1)?.metadata?.local_submission_id;
        handoffSubmissionRef.current = localSubmissionId
          ? { id: localSubmissionId, state: "prepared" }
          : undefined;
        const action = buildMathReaderStreamAction({
          messages: options.messages,
          requestMetadata: options.requestMetadata,
          trigger: options.trigger,
        });
        if (
          action.kind !== "submit" &&
          chatDraftStore.getSnapshot(
            chatDraftStore.scope(ownedProjectId, scope.threadId),
          ).annotations.length
        ) {
          // The adapter may already have made an optimistic edit. Restore
          // the authoritative source as soon as the rejected parser settles.
          setTranscriptRestoreRequestId((requestId) => requestId + 1);
          throw new Error(
            "Send or remove the pending chat annotations before editing or regenerating their source response.",
          );
        }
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
        ownedSelectionHighlightMutationScopeRef.current =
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
          apiUrl: initialApiUrl,
          canonicalThreadId: scope.threadId,
        });
      },
      onSubmissionStarted(scope) {
        ownedSubmissionRef.current = true;
        ownedSubmissionStopRequestedRef.current = false;
        selectionGeometryFreshnessInvalidatedRef.current = false;
        const handoff = handoffSubmissionRef.current;
        if (handoff) {
          const startCanonicalRevision =
            observationState.newestCanonicalRevision(scope.threadId);
          handoffSubmissionRef.current = {
            ...handoff,
            state: "started",
            ...(startCanonicalRevision >= 0 ? { startCanonicalRevision } : {}),
          };
        }
        consumePendingCreatedThreadNavigation(localThreadId, scope.threadId);
      },
      onSubmissionPreparationFailed(scope) {
        const handoff = handoffSubmissionRef.current;
        if (!handoff) return;
        reportSubmissionSettlement({
          outcome: "rejected",
          projectId: ownedProjectId,
          submissionId: handoff.id,
          threadId: scope.threadId,
        });
        handoffSubmissionRef.current = undefined;
      },
      onSubmissionPreDispatchRetired(scope, localSubmissionId, reason) {
        handoffSubmissionRef.current = undefined;
        if (localSubmissionId) {
          reportSubmissionSettlement({
            outcome: "retired",
            projectId: ownedProjectId,
            submissionId: localSubmissionId,
            threadId: scope.threadId,
          });
        }
        setTranscriptRestoreRequestId((requestId) => requestId + 1);
        void queryClient.invalidateQueries({
          exact: true,
          queryKey: queryKeys.threadMessages(scope.threadId),
          refetchType: "active",
        });
        if (reason === "timeout") {
          toast.error("Message was not sent.", {
            description:
              "The request did not start. Your draft and selections were restored.",
          });
        }
      },
      onSubmissionResponse(scope, response) {
        const handoff = handoffSubmissionRef.current;
        if (!response.ok) {
          if (handoff) {
            reportSubmissionSettlement({
              outcome: "rejected",
              projectId: ownedProjectId,
              submissionId: handoff.id,
              threadId: scope.threadId,
            });
            handoffSubmissionRef.current = undefined;
          }
          return;
        }
        setHasAcceptedLocalHumanMessage(true);
        if (handoff && handoff.state !== "admitted") {
          handoffSubmissionRef.current = { ...handoff, state: "admitted" };
          reportSubmissionSettlement({
            outcome: "admitted",
            projectId: ownedProjectId,
            submissionId: handoff.id,
            threadId: scope.threadId,
          });
        }
        void invalidateOwnedSelectionGeometry(scope.threadId);
      },
      onSubmissionError() {
        const handoff = handoffSubmissionRef.current;
        if (!handoff || handoff.state === "admitted") return;
        handoffSubmissionRef.current = {
          ...handoff,
          responseLossObservationSequence:
            observationState.getSnapshot().sequence,
          state: "response-lost",
        };
      },
    },
    resumableChatSessionDependencies,
  );

  const chatRuntimeOptions = {
    dataPartSchemas: aiSdkPdfChatDataPartSchemas,
    onData(part) {
      if (part.type === "data-saved-artifact-result") {
        reconcileSavedArtifact(part.data);
      }
    },
    generateId: uuidv4,
    toCreateMessage: createPdfChatMessage,
    transport: resumableSession.transport,
  } satisfies UseChatRuntimeOptions<PdfChatMessage>;
  const { clearError: clearChatError, runtime } =
    useChatRuntimeWithClearError<PdfChatMessage>(
      localThreadId,
      chatRuntimeOptions,
    );
  useLayoutEffect(() => {
    const scope = chatDraftStore.bindRuntime(
      ownedProjectId,
      localThreadId,
      remoteCanonicalId,
    );
    const composer = runtime.thread.composer;
    // Restore before paint and before subscribing so an empty mount never
    // overwrites a saved prompt. The alias follows local-to-canonical promotion.
    composer.setText(chatDraftStore.getSnapshot(scope).prompt);
    const unsubscribeComposer = composer.subscribe(() => {
      chatDraftStore.setPrompt(scope, composer.getState().text);
    });
    const unsubscribeDraft = chatDraftStore.subscribe(() => {
      const prompt = chatDraftStore.getSnapshot(scope).prompt;
      if (composer.getState().text !== prompt) {
        // Capture clears the draft before the submission's React flush. Flush
        // this tap update now; the later setText may already be a no-op.
        flushTapSync(() => composer.setText(prompt));
      }
    });
    return () => {
      unsubscribeComposer();
      unsubscribeDraft();
    };
  }, [localThreadId, ownedProjectId, remoteCanonicalId, runtime]);
  const streamConnection = useSyncExternalStore(
    resumableSession.subscribeConnection,
    resumableSession.getConnection,
    resumableSession.getConnection,
  );
  const modelPickerLocked =
    isRunning ||
    observationSnapshot.observation?.activity === "running" ||
    resumableSession.hasPendingOrActiveStreamCapability();
  const selectedModel =
    chatModelCatalogQuery.data?.options.find(
      (option) => option.key === modelKey,
    ) ?? null;
  const selectedReasoningEffort = supportedReasoningEffort(
    selectedModel?.reasoningControl ?? null,
    reasoningEffort,
  );
  const persistModelSelection = useCallback(
    (
      option: NonNullable<typeof selectedModel>,
      nextReasoningEffort: ReasoningEffort | null,
    ) => {
      // The user-invoked live-provider lane must exercise the real picker and
      // per-turn route without changing the user's saved agent_chat default.
      if (LIVE_MODEL_E2E_USES_EPHEMERAL_SELECTION) return;
      selectionSaveQueueRef.current = selectionSaveQueueRef.current
        .then(async () => {
          await updateLlmTaskSelection(initialApiUrl, "agent_chat", {
            providerSlug: option.route.providerSlug,
            remoteModelId: option.route.remoteModelId,
            reasoningEffort: nextReasoningEffort,
          });
          await invalidateLlmCatalogsBestEffort(queryClient, [
            queryKeys.llmTaskSelections(),
          ]);
        })
        .catch(() => {
          toast.error("Unable to save the chat model selection.");
        });
    },
    [initialApiUrl, queryClient],
  );
  const selectModel = useCallback(
    (key: string) => {
      if (modelPickerLocked) return;
      const option = chatModelCatalogQuery.data?.options.find(
        (candidate) => candidate.key === key,
      );
      if (option) {
        const nextReasoningEffort = supportedReasoningEffort(
          option.reasoningControl,
          null,
        );
        hasModelOverrideRef.current = true;
        setModelKey(option.key);
        setReasoningEffort(nextReasoningEffort);
        persistModelSelection(option, nextReasoningEffort);
      }
    },
    [
      chatModelCatalogQuery.data?.options,
      modelPickerLocked,
      persistModelSelection,
    ],
  );
  const selectReasoningEffort = useCallback(
    (effort: ReasoningEffort) => {
      if (
        modelPickerLocked ||
        !selectedModel?.reasoningControl?.options.includes(effort)
      ) {
        return;
      }
      hasModelOverrideRef.current = true;
      setReasoningEffort(effort);
      persistModelSelection(selectedModel, effort);
    },
    [modelPickerLocked, persistModelSelection, selectedModel],
  );
  const refetchModels = useCallback(async () => {
    if (modelPickerLocked) return;
    await queryClient.refetchQueries({
      exact: true,
      queryKey: queryKeys.llmChatModelCatalog(),
      type: "active",
    });
  }, [modelPickerLocked, queryClient]);
  const modelSelection = useMemo(
    () => ({
      error: chatModelCatalogQuery.isError,
      isLoading: chatModelCatalogQuery.isPending,
      isLocked: modelPickerLocked,
      options: chatModelCatalogQuery.data?.options ?? [],
      refetch: refetchModels,
      reasoningEffort: selectedReasoningEffort,
      select: selectModel,
      selectReasoningEffort,
      selected: selectedModel,
    }),
    [
      chatModelCatalogQuery.data?.options,
      chatModelCatalogQuery.isError,
      chatModelCatalogQuery.isPending,
      modelPickerLocked,
      refetchModels,
      selectReasoningEffort,
      selectModel,
      selectedModel,
      selectedReasoningEffort,
    ],
  );
  const mustAwaitRunningOrParserSettlement = useCallback(
    () =>
      ownedSubmissionRef.current &&
      !sawRunningObservationRef.current &&
      isRunning &&
      resumableSession.hasPendingOrActiveStreamCapability(),
    [isRunning, resumableSession],
  );
  const stopActiveRun = useCallback(() => {
    if (ownedSubmissionRef.current) {
      ownedSubmissionStopRequestedRef.current = true;
      incompleteCheckRef.current = undefined;
    }
    return resumableSession.stop(() => runtime.thread.cancelRun());
  }, [resumableSession, runtime]);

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
      threadId: observedCanonicalId,
    });
    return () => observationState.disconnect();
  }, [observationState, observedApiUrl, observedCanonicalId]);

  useEffect(
    () =>
      observationState.subscribeAcceptedObservations((observation) => {
        if (!ownedProjectId) return;
        void queryClient.invalidateQueries({
          queryKey: queryKeys.projectThreadsRoot(ownedProjectId),
        });
        if (observation.activity === "idle") {
          // A write can commit before its receipt reaches either the stream or
          // history. Canonical settlement refreshes the list and active detail
          // queries even when a stopped/failed response lost that receipt.
          void queryClient.invalidateQueries({
            queryKey: queryKeys.projectArtifacts(ownedProjectId),
          });
        }
      }),
    [observationState, ownedProjectId, queryClient],
  );

  useEffect(() => {
    presentationStore.set(localThreadId, {
      activity: observationSnapshot.observation?.activity ?? "idle",
      canonicalRevision:
        observationSnapshot.observation?.canonicalRevision ??
        messagesQuery.data?.canonicalRevision ??
        null,
      canonicalThreadId: observedCanonicalId,
      hasAcceptedHumanMessage:
        hasAcceptedLocalHumanMessage ||
        Boolean(
          messagesQuery.data?.messages.some(
            (message) => message.role === "user",
          ),
        ),
      hasMoreOlderMessages: messagesQuery.data?.hasMoreOlder ?? false,
      isLoadingOlderMessages,
      loadOlderMessages,
      modelSelection,
      observationConnection: observationSnapshot.connection,
      streamConnection,
    });
  }, [
    localThreadId,
    hasAcceptedLocalHumanMessage,
    isLoadingOlderMessages,
    loadOlderMessages,
    messagesQuery.data?.hasMoreOlder,
    messagesQuery.data?.canonicalRevision,
    messagesQuery.data?.messages,
    modelSelection,
    observationSnapshot.connection,
    observationSnapshot.observation?.activity,
    observationSnapshot.observation?.canonicalRevision,
    observedCanonicalId,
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
        projectId: ownedProjectId,
        threadId: remoteCanonicalId,
      },
      () =>
        resumableSession.detachAfterDeletion(() => runtime.thread.cancelRun()),
    );
  }, [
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
        const handoff = handoffSubmissionRef.current;
        if (handoff && handoff.state !== "admitted") {
          handoffSubmissionRef.current = { ...handoff, state: "admitted" };
          reportSubmissionSettlement({
            outcome: "admitted",
            projectId: ownedProjectId,
            submissionId: handoff.id,
            threadId: observation.threadId,
          });
        }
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
    const ownedSubmissionWasStopped = ownedSubmissionStopRequestedRef.current;
    const handoffSubmission = handoffSubmissionRef.current;
    handoffSubmissionRef.current = undefined;
    ownedSubmissionRef.current = false;
    ownedSubmissionStopRequestedRef.current = false;
    if (!ownedSubmissionWasRunning) {
      if (handoffSubmission?.state === "response-lost") {
        const responseLossSequence =
          handoffSubmission.responseLossObservationSequence;
        if (responseLossSequence === undefined) {
          handoffSubmissionRef.current = handoffSubmission;
          return;
        }
        const outcome = responseLostIdleSettlement(
          handoffSubmission.startCanonicalRevision,
          observation.canonicalRevision,
          responseLossSequence,
          observationSnapshot.sequence,
        );
        if (!outcome) {
          handoffSubmissionRef.current = handoffSubmission;
          return;
        }
        void (async () => {
          await invalidateOwnedSelectionGeometry(observation.threadId);
          reportSubmissionSettlement({
            outcome,
            projectId: ownedProjectId,
            submissionId: handoffSubmission.id,
            threadId: observation.threadId,
          });
        })();
      }
      return;
    }
    sawRunningObservationRef.current = false;
    incompleteCheckRef.current = ownedSubmissionWasStopped
      ? undefined
      : {
          revision: observation.canonicalRevision,
          sequence: observationSnapshot.sequence,
        };
    void invalidateOwnedSelectionGeometry(observation.threadId);
    ownedAnchorMutationScopeRef.current = { kind: "unknown" };
    ownedSelectionHighlightMutationScopeRef.current = { kind: "unknown" };
  }, [
    isRunning,
    invalidateOwnedSelectionGeometry,
    observationSnapshot.observation,
    observationSnapshot.sequence,
    observationState,
    mustAwaitRunningOrParserSettlement,
    initialApiUrl,
    ownedProjectId,
    reportSubmissionSettlement,
    resumableSession,
    runtime,
  ]);

  useEffect(() => {
    const history = messagesQuery.data;
    const pending = incompleteCheckRef.current;
    const observation = observationSnapshot.observation;
    if (!history || !observation || observation.activity !== "idle") return;
    const noticeId = `chat-incomplete:${observation.threadId}`;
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
      revision: observation.canonicalRevision,
      threadId: observedCanonicalId,
    } as const;
    if (
      requestedTarget?.threadId === observedCanonicalId &&
      requestedTarget.revision === observation.canonicalRevision
    ) {
      return;
    }
    requestedHistoryTargetRef.current = currentTarget;
    void queryClient.invalidateQueries({
      exact: true,
      queryKey: queryKeys.threadMessages(observedCanonicalId),
      refetchType: "active",
    });
  }, [
    messagesQuery.data?.canonicalRevision,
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
    const observationCanHandoff = canonicalHistoryHandoffIsCurrent({
      activity: observation?.activity ?? null,
      hasPendingOrActiveStreamCapability:
        resumableSession.hasPendingOrActiveStreamCapability(),
      historyCanonicalRevision: history.canonicalRevision,
      mustAwaitRunningOrParserSettlement: mustAwaitRunningOrParserSettlement(),
      observationCanonicalRevision: observation?.canonicalRevision ?? null,
    });
    // A promoted draft still owns the parser repository under its original
    // local ID. Its first canonical history read may be empty or human-only,
    // so only the authoritative idle handoff may import that history.
    const initialHydrationCanImport =
      !initialHydrationImportedRef.current &&
      !ownsPromotedCanonicalRuntime &&
      !ownedSubmissionRef.current &&
      (!isRunning || resumableSession.hasActiveStreamCapability());
    const observationAlreadyImported =
      importedHistoryRef.current?.history === history &&
      importedHistoryRef.current.sequence === observationSnapshot.sequence;
    const hasPendingTranscriptRestore =
      lastRestoredRequestIdRef.current < transcriptRestoreRequestId;
    // A deliberate rollback may re-import the same cached history, but it
    // never outranks current process activity or the newest observed SQL
    // revision. Leave the restore request pending until those owners agree.
    if (
      !canonicalHistoryImportIsAllowed({
        hasPendingTranscriptRestore,
        initialHydrationCanImport,
        observationAlreadyImported,
        observationCanHandoff,
      })
    ) {
      return;
    }
    const importCanonicalHistory = () => {
      const draftScope = chatDraftStore.bindRuntime(
        ownedProjectId,
        localThreadId,
        observedCanonicalId,
      );
      for (const settlement of chatDraftStore.reconcileHistory(
        draftScope,
        history.messages,
        {
          rejectUnmatched:
            observation?.activity === "idle" &&
            observationCanHandoff &&
            !ownedSubmissionRef.current,
        },
      )) {
        if (observedCanonicalId)
          reportSubmissionSettlement({
            ...settlement,
            projectId: ownedProjectId,
            threadId: observedCanonicalId,
          });
      }
      const repository = canonicalMessageRepository(history.messages);
      clearChatError();
      runtime.thread.importExternalState(repository);
      importedHistoryRef.current = {
        history,
        sequence: observationSnapshot.sequence,
      };
      lastRestoredRequestIdRef.current = transcriptRestoreRequestId;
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
    clearChatError,
    transcriptRestoreRequestId,
    messagesQuery.data,
    messagesQuery.isError,
    mustAwaitRunningOrParserSettlement,
    observationSnapshot.observation,
    observationSnapshot.sequence,
    ownsPromotedCanonicalRuntime,
    resumableSession,
    runtime,
    localThreadId,
    ownedProjectId,
    observedCanonicalId,
    reportSubmissionSettlement,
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
      ...(context?.localSubmissionId
        ? { local_submission_id: context.localSubmissionId }
        : {}),
      ...(context?.selections.length ? { selections: context.selections } : {}),
      ...(context?.chatAnnotations?.length
        ? { chat_annotations: context.chatAnnotations }
        : {}),
      ...(sourceId
        ? {
            edit_target_message_id: sourceId,
          }
        : {}),
    },
  } as unknown as CreateUIMessage<UI_MESSAGE>;
}

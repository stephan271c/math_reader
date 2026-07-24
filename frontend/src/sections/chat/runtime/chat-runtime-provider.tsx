"use client";

/* eslint-disable react-refresh/only-export-components -- runtime context and hooks are one feature boundary. */

import {
  AssistantRuntimeProvider,
  type AppendMessage,
  type AssistantRuntime,
  type RemoteThreadListAdapter,
  useAuiState,
  useRemoteThreadListRuntime,
} from "@assistant-ui/react";
import {
  useChatRuntime,
  type UseChatRuntimeOptions,
} from "@assistant-ui/react-ai-sdk";
import { useQueryClient } from "@tanstack/react-query";
import type { CreateUIMessage, UseChatOptions } from "@ai-sdk/react";
import type { UIMessage } from "ai";
import {
  createContext,
  use,
  useCallback,
  useEffect,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
  type ReactNode,
  type RefObject,
} from "react";
import { v4 as uuidv4 } from "uuid";

import { useLatestRef } from "@/hooks/use-latest-ref";
import {
  fetchChatThreadDetail,
  setChatThreadDetailCache,
  useThreadMessages,
} from "@/hooks/use-server-state";
import {
  deleteProjectChatThreadForApi,
  ensureProjectChatThreadForApi,
  updateChatThreadTitleForApi,
} from "@/lib/api/chat";
import type { PdfChatMessage } from "@/lib/chat/types";
import {
  canonicalThreadId,
  type CanonicalThreadId,
} from "@/lib/chat/canonical-thread-id";
import { logApiError } from "@/lib/frontend-logger";
import { queryKeys } from "@/lib/query-keys";
import { invalidateChatAnchorMutationScope } from "@/lib/chat/threads/anchor-cache";
import { reconcileCleanChatHistory } from "@/lib/chat/threads/history-cache";
import { SELECTED_PROJECT_THREAD_HISTORY_PROFILE } from "@/lib/chat/threads/history-cache";
import {
  invalidateProjectThreads,
  projectThreadDirectoryForQuery,
  upsertProjectThread,
} from "@/lib/chat/threads/list-cache";
import { removeDeletedThreadFromCache } from "@/lib/chat/threads/destructive-cache";
import { useWorkspaceCaptureRef } from "@/sections/chat/run/chat-surface-context";
import { useAgentSettingsSnapshot } from "@/sections/chat/run/agent-settings";
import { useWorkspaceNavigation } from "@/sections/workspace/workspace-navigation";
import { useWorkspaceScope } from "@/sections/workspace/workspace-scope";
import {
  buildMathReaderStreamAction,
  canonicalHistoryTailCursor,
  chatAnchorMutationScope,
  canonicalMessageRepository,
  mathReaderRunContext,
  prepareMathReaderStreamRequest,
  type AgentSettingsInput,
} from "./stream-request";
import {
  beginThreadInitialization,
  completeThreadInitialization,
  consumeThreadNavigationIntent,
  sameThreadOwner,
  ThreadOwnershipDirectory,
  type ThreadOwnership,
  type ThreadRouteOwner,
} from "./thread-ownership";
import {
  SessionChatRuntimeDestructiveActionsProvider,
  SessionChatRuntimeCleanupIndex,
} from "./session-chat-runtime";
import type { ResumableChatScope } from "./resumable-chat";
import {
  useResumableChatSession,
  type CanonicalHistorySettlement,
  type ChatStopOutcome,
} from "./resumable-chat-session";
import {
  createChatRuntimeCoordinator,
  type ChatNavigationIntent,
  type ChatRuntimeCoordinatorRuntimePort,
  type DraftTransitionOutcome,
  type SubmitToLocalThreadInput,
  type SubmitToLocalThreadResult,
} from "./chat-runtime-coordinator";

export type { MathReaderRunContext } from "./stream-request";
export type { ChatStopOutcome } from "./resumable-chat-session";
export type {
  DraftTransitionOutcome,
  SubmitToLocalThreadInput,
  SubmitToLocalThreadResult,
} from "./chat-runtime-coordinator";

type PendingThreadNavigation = ThreadRouteOwner &
  Readonly<{
    threadId: CanonicalThreadId;
  }>;

type ChatRuntimeContextValue = Readonly<{
  startNewDraft: () => Promise<DraftTransitionOutcome>;
  stopRun: (localThreadId: string) => Promise<ChatStopOutcome>;
  submitToLocalThread: (
    input: SubmitToLocalThreadInput,
  ) => Promise<SubmitToLocalThreadResult>;
}>;

type ChatRuntimeProviderImplementationProps<TController> = Readonly<{
  children?: ReactNode;
  inspection?: Readonly<{
    createController: (runtime: AssistantRuntime) => TController;
    onController: (controller: TController | null) => void;
  }>;
}>;

type ChatRuntimeProviderProps = Readonly<{ children?: ReactNode }>;

type ChatRuntimeProviderTestBoundaryProps<TController> = Readonly<{
  children?: ReactNode;
  createController: (runtime: AssistantRuntime) => TController;
  onController: (controller: TController | null) => void;
}>;

type RegisterStopHandler = (
  localThreadId: string,
  handler: () => Promise<ChatStopOutcome>,
) => () => void;

const ChatRuntimeContext = createContext<ChatRuntimeContextValue | null>(null);
const CHAT_UI_THROTTLE_MS = 50;

function coordinatorRuntimePort(
  runtime: AssistantRuntime,
): ChatRuntimeCoordinatorRuntimePort {
  return {
    getMainItemState: () => runtime.threads.mainItem.getState(),
    getSelectedThreadState: () => runtime.thread.getState(),
    getThread: (localThreadId) => runtime.threads.getById(localThreadId),
    getThreadItem(localThreadId) {
      const item = runtime.threads.getItemById(localThreadId);
      return {
        getState: () => item.getState(),
        async initialize() {
          await item.initialize();
        },
      };
    },
    switchToNewThread: () => runtime.threads.switchToNewThread(),
    switchToThread: (threadId) => runtime.threads.switchToThread(threadId),
  };
}

export function useMathReaderChatRuntime(): ChatRuntimeContextValue {
  const value = use(ChatRuntimeContext);
  if (!value) {
    throw new Error("Chat runtime hooks require ChatRuntimeProvider.");
  }
  return value;
}

export function ChatRuntimeProvider({ children }: ChatRuntimeProviderProps) {
  return (
    <ChatRuntimeProviderImplementation>
      {children}
    </ChatRuntimeProviderImplementation>
  );
}

export function ChatRuntimeProviderTestBoundary<TController>({
  children,
  createController,
  onController,
}: ChatRuntimeProviderTestBoundaryProps<TController>) {
  const inspection = useMemo(
    () => ({ createController, onController }),
    [createController, onController],
  );
  return (
    <ChatRuntimeProviderImplementation inspection={inspection}>
      {children}
    </ChatRuntimeProviderImplementation>
  );
}

function ChatRuntimeProviderImplementation<TController>({
  children,
  inspection,
}: ChatRuntimeProviderImplementationProps<TController>) {
  const queryClient = useQueryClient();
  const {
    apiUrl,
    requestedProjectId: projectId,
    threadId,
  } = useWorkspaceScope();
  const { selectCreatedChatThread } = useWorkspaceNavigation();
  const selectCreatedChatThreadRef = useLatestRef(selectCreatedChatThread);
  const captureWorkspaceRef = useWorkspaceCaptureRef();
  const agentSettings = useAgentSettingsSnapshot();
  const agentSettingsRef = useLatestRef(agentSettings);
  const scopeRef = useLatestRef({ apiUrl, projectId, threadId });
  const navigationIntentRef = useRef<ChatNavigationIntent>({
    apiUrl,
    generation: 0,
    projectId,
    threadId,
  });
  const projectThreadDirectory = useMemo(
    () =>
      projectThreadDirectoryForQuery(
        queryClient,
        { apiUrl, projectId },
        SELECTED_PROJECT_THREAD_HISTORY_PROFILE,
      ),
    [apiUrl, projectId, queryClient],
  );
  const [threadOwnerships] = useState(() => new ThreadOwnershipDirectory());
  const pendingThreadNavigationRef = useRef<PendingThreadNavigation | null>(
    null,
  );
  const [sessionRuntimeCleanupIndex] = useState(
    () => new SessionChatRuntimeCleanupIndex(),
  );
  const stopHandlersRef = useRef(
    new Map<string, () => Promise<ChatStopOutcome>>(),
  );
  const runtimeRef = useRef<AssistantRuntime | null>(null);

  const registerStopHandler = useCallback<RegisterStopHandler>(
    (localThreadId, handler) => {
      stopHandlersRef.current.set(localThreadId, handler);
      return () => {
        if (stopHandlersRef.current.get(localThreadId) === handler) {
          stopHandlersRef.current.delete(localThreadId);
        }
      };
    },
    [],
  );
  const stopRun = useCallback(async (localThreadId: string) => {
    return (
      (await stopHandlersRef.current.get(localThreadId)?.()) ?? "unconfirmed"
    );
  }, []);

  const ownershipForCanonical = useCallback(
    (owner: ThreadRouteOwner, targetThreadId: CanonicalThreadId) =>
      threadOwnerships.getCanonical(owner, targetThreadId),
    [threadOwnerships],
  );

  const claimOwnership = useCallback(
    (
      localThreadId: string,
      owner: ThreadRouteOwner,
      canonicalId: CanonicalThreadId | null,
    ) => threadOwnerships.claim(localThreadId, owner, canonicalId),
    [threadOwnerships],
  );

  useLayoutEffect(() => {
    const previous = navigationIntentRef.current;
    if (
      previous.apiUrl === apiUrl &&
      previous.projectId === projectId &&
      previous.threadId === threadId
    ) {
      return;
    }
    navigationIntentRef.current = {
      apiUrl,
      generation: previous.generation + 1,
      projectId,
      threadId,
    };
  }, [apiUrl, projectId, threadId]);

  const navigateToOwnedThread = useCallback(
    (owner: ThreadRouteOwner, nextThreadId: CanonicalThreadId) => {
      const visibleScope = scopeRef.current;
      if (owner.apiUrl !== visibleScope.apiUrl) return;
      if (
        owner.projectId === visibleScope.projectId &&
        nextThreadId === visibleScope.threadId
      ) {
        return;
      }
      const pendingNavigation = pendingThreadNavigationRef.current;
      if (
        pendingNavigation?.apiUrl === owner.apiUrl &&
        pendingNavigation.projectId === owner.projectId &&
        pendingNavigation.threadId === nextThreadId
      ) {
        return;
      }

      const navigation = {
        apiUrl: owner.apiUrl,
        projectId: owner.projectId,
        threadId: nextThreadId,
      } satisfies PendingThreadNavigation;
      pendingThreadNavigationRef.current = navigation;
      void (async () => {
        try {
          await selectCreatedChatThreadRef.current(
            navigation.projectId,
            navigation.threadId,
          );
        } catch (error) {
          logApiError("Failed to navigate to initialized chat thread", error);
        } finally {
          if (pendingThreadNavigationRef.current === navigation) {
            pendingThreadNavigationRef.current = null;
          }
        }
      })();
    },
    [scopeRef, selectCreatedChatThreadRef],
  );

  const consumePendingCreatedThreadNavigation = useCallback(
    (localThreadId: string, nextThreadId: CanonicalThreadId) => {
      const currentScope = scopeRef.current;
      const ownership =
        threadOwnerships.get(localThreadId) ??
        ownershipForCanonical(currentScope, nextThreadId);
      if (
        !ownership ||
        ownership.lifecycle.state !== "ready" ||
        !ownership.lifecycle.pendingNavigationIntent
      ) {
        return;
      }
      const intent = ownership.lifecycle.pendingNavigationIntent;
      threadOwnerships.set(consumeThreadNavigationIntent(ownership));
      const current = navigationIntentRef.current;
      if (
        localThreadId !== ownership.localThreadId ||
        runtimeRef.current?.threads.mainItem.getState().id !==
          ownership.localThreadId ||
        current.apiUrl !== ownership.apiUrl ||
        current.projectId !== ownership.projectId ||
        current.threadId !== intent.visibleThreadId ||
        current.generation !== intent.generation
      ) {
        return;
      }
      navigateToOwnedThread(ownership, nextThreadId);
    },
    [navigateToOwnedThread, ownershipForCanonical, scopeRef, threadOwnerships],
  );

  const adapter = useMemo<RemoteThreadListAdapter>(
    () => ({
      async list({ after } = {}) {
        if (!projectId) return { threads: [] };
        const page = await projectThreadDirectory.list(after);
        for (const thread of page.threads) {
          claimOwnership(
            thread.id,
            { apiUrl, projectId: thread.project_id },
            thread.id,
          );
        }
        return {
          threads: page.threads.map((thread) => ({
            status: "regular" as const,
            remoteId: thread.id,
            title: thread.title,
            lastMessageAt: new Date(thread.updated_at),
            custom: { projectId: thread.project_id },
          })),
          nextCursor: page.nextCursor,
        };
      },
      async initialize(localThreadId) {
        const scope = { apiUrl, projectId };
        const existing = threadOwnerships.get(localThreadId);
        const ownership =
          existing ?? claimOwnership(localThreadId, scope, null);
        if (!ownership.projectId) {
          throw new Error("Select a project before starting a chat.");
        }
        const capturedWorkspace = captureWorkspaceRef.current?.();
        const workspaceState = capturedWorkspace?.payload;
        if (!workspaceState) {
          throw new Error("The reader workspace is not ready for chat.");
        }
        const pendingOwnership =
          ownership.lifecycle.state === "initializing"
            ? ownership
            : beginThreadInitialization(
                ownership,
                canonicalThreadId(uuidv4()),
                {
                  generation: navigationIntentRef.current.generation,
                  visibleThreadId: navigationIntentRef.current.threadId,
                },
                "New chat",
              );
        const pending = pendingOwnership.lifecycle;
        if (pending.state !== "initializing") {
          throw new Error("Chat thread initialization did not begin.");
        }
        threadOwnerships.set(pendingOwnership);
        try {
          const thread = await ensureProjectChatThreadForApi(
            ownership.apiUrl,
            ownership.projectId,
            pending.candidateRemoteId,
            {
              title: pending.title,
              workspaceState,
            },
          );
          const current = threadOwnerships.get(localThreadId) ?? ownership;
          const settledThreadId = thread.id;
          threadOwnerships.set(
            completeThreadInitialization(
              current,
              settledThreadId,
              workspaceState,
            ),
          );
          try {
            setChatThreadDetailCache(queryClient, ownership.apiUrl, thread);
            upsertProjectThread(queryClient, ownership, thread);
          } catch (error) {
            logApiError("Failed to publish the initialized chat thread", error);
          }
          return { remoteId: settledThreadId, externalId: undefined };
        } catch (error) {
          if (
            threadOwnerships.get(localThreadId)?.lifecycle.state !== "ready"
          ) {
            threadOwnerships.set(pendingOwnership);
          }
          throw error;
        }
      },
      async fetch(remoteId) {
        const scope = { apiUrl, projectId };
        const requestedThreadId = canonicalThreadId(remoteId);
        const thread = await fetchChatThreadDetail(
          queryClient,
          scope.apiUrl,
          requestedThreadId,
        );
        claimOwnership(
          thread.id,
          { apiUrl: scope.apiUrl, projectId: thread.project_id },
          thread.id,
        );
        return {
          status: "regular",
          remoteId: thread.id,
          title: thread.title,
          lastMessageAt: new Date(thread.updated_at),
          custom: { projectId: thread.project_id },
        };
      },
      async rename(remoteId, title) {
        const targetThreadId = canonicalThreadId(remoteId);
        const owner = threadOwnerships.findCanonical(targetThreadId);
        if (!owner) {
          throw new Error(
            "Cannot rename a chat thread before its canonical owner is registered.",
          );
        }
        const renamed = await updateChatThreadTitleForApi(
          owner.apiUrl,
          targetThreadId,
          title,
        );
        setChatThreadDetailCache(queryClient, owner.apiUrl, renamed);
        upsertProjectThread(queryClient, owner, renamed);
      },
      async delete(remoteId) {
        const targetThreadId = canonicalThreadId(remoteId);
        const owner = threadOwnerships.findCanonical(targetThreadId);
        if (!owner) {
          throw new Error(
            "Cannot delete a chat thread before its canonical owner is registered.",
          );
        }
        await deleteProjectChatThreadForApi(
          owner.apiUrl,
          owner.projectId,
          targetThreadId,
        );
        threadOwnerships.delete(owner.localThreadId);
        try {
          removeDeletedThreadFromCache(queryClient, {
            apiUrl: owner.apiUrl,
            projectId: owner.projectId,
            threadId: targetThreadId,
          });
        } catch (error) {
          logApiError("Failed to remove deleted chat thread from cache", error);
        }
        try {
          await invalidateProjectThreads(queryClient, owner);
        } catch (error) {
          logApiError("Failed to refresh chat threads after deletion", error);
        }
      },
      archive() {
        return Promise.resolve();
      },
      unarchive() {
        return Promise.resolve();
      },
      generateTitle() {
        return Promise.resolve(
          new ReadableStream({
            start(controller) {
              controller.close();
            },
          }),
        );
      },
    }),
    [
      apiUrl,
      captureWorkspaceRef,
      claimOwnership,
      projectId,
      projectThreadDirectory,
      queryClient,
      threadOwnerships,
    ],
  );

  const runtime = useRemoteThreadListRuntime({
    adapter,
    threadId: threadId ?? undefined,
    onThreadIdChange: (nextThreadId) => {
      const scope = scopeRef.current;
      if (!nextThreadId || nextThreadId === scope.threadId) return;
      const canonicalId = canonicalThreadId(nextThreadId);
      const ownership = ownershipForCanonical(scope, canonicalId);
      if (
        !ownership ||
        ownership.lifecycle.state !== "ready" ||
        ownership.lifecycle.pendingNavigationIntent
      ) {
        return;
      }
      navigateToOwnedThread(ownership, canonicalId);
    },
    runtimeHook: function MathReaderThreadRuntime() {
      return useMathReaderThreadRuntime(
        apiUrl,
        projectId,
        agentSettingsRef,
        sessionRuntimeCleanupIndex,
        registerStopHandler,
        consumePendingCreatedThreadNavigation,
        ownershipForCanonical,
        threadOwnerships,
      );
    },
  });
  useLayoutEffect(() => {
    runtimeRef.current = runtime;
    return () => {
      if (runtimeRef.current === runtime) runtimeRef.current = null;
    };
  }, [runtime]);
  const [initialThreadId] = useState(threadId);
  const getCoordinatorRuntime = useCallback(() => {
    const current = runtimeRef.current;
    return current ? coordinatorRuntimePort(current) : null;
  }, []);
  const readAgentSettings = useCallback(
    () => agentSettingsRef.current,
    [agentSettingsRef],
  );
  const readNavigationIntent = useCallback(
    () => navigationIntentRef.current,
    [],
  );
  const readScope = useCallback(() => scopeRef.current, [scopeRef]);
  const readWorkspaceCapture = useCallback(
    () => captureWorkspaceRef.current?.() ?? null,
    [captureWorkspaceRef],
  );

  const { submitToLocalThread, transitionToDraft } = useMemo(() => {
    // The factory stores these lazy readers; it does not invoke them during
    // render. React's ref lint cannot distinguish that dependency contract.
    // eslint-disable-next-line react-hooks/refs
    return createChatRuntimeCoordinator({
      claimOwnership,
      createThreadId: () => canonicalThreadId(uuidv4()),
      getRuntime: getCoordinatorRuntime,
      logError: logApiError,
      ownershipForCanonical: (canonicalId) =>
        ownershipForCanonical(readScope(), canonicalId),
      readAgentSettings,
      readNavigationIntent,
      readScope,
      readWorkspaceCapture,
      threadOwnerships,
    });
  }, [
    claimOwnership,
    getCoordinatorRuntime,
    ownershipForCanonical,
    readAgentSettings,
    readNavigationIntent,
    readScope,
    readWorkspaceCapture,
    threadOwnerships,
  ]);

  const testController = useMemo(
    () => inspection?.createController(runtime) ?? null,
    [inspection, runtime],
  );

  useLayoutEffect(() => {
    if (!testController) return;
    inspection?.onController(testController);
    return () => inspection?.onController(null);
  }, [inspection, testController]);

  useEffect(() => {
    if (!initialThreadId) return;
    void runtime.threads.switchToThread(initialThreadId).catch((error) => {
      logApiError("Failed to select the initial chat thread", error);
    });
  }, [initialThreadId, runtime]);

  const startNewDraft = useCallback(async () => {
    const scope = scopeRef.current;
    const intent = {
      apiUrl: scope.apiUrl,
      generation: navigationIntentRef.current.generation + 1,
      projectId: scope.projectId,
      threadId: null,
    } satisfies ChatNavigationIntent;
    navigationIntentRef.current = intent;
    return transitionToDraft(intent);
  }, [scopeRef, transitionToDraft]);

  useEffect(() => {
    if (threadId !== null) return;
    let selected;
    try {
      selected = runtime.threads.mainItem.getState();
    } catch {
      return;
    }
    const target = { apiUrl, projectId } satisfies ThreadRouteOwner;
    const ownership =
      threadOwnerships.get(selected.id) ??
      (selected.remoteId
        ? ownershipForCanonical(target, canonicalThreadId(selected.remoteId))
        : null);
    if (!ownership) {
      claimOwnership(
        selected.id,
        target,
        selected.remoteId ? canonicalThreadId(selected.remoteId) : null,
      );
      return;
    }
    if (
      sameThreadOwner(ownership, target) &&
      ownership.lifecycle.state !== "ready"
    ) {
      return;
    }
    void transitionToDraft(navigationIntentRef.current);
  }, [
    apiUrl,
    claimOwnership,
    ownershipForCanonical,
    projectId,
    runtime,
    threadId,
    threadOwnerships,
    transitionToDraft,
  ]);

  return (
    <ChatRuntimeContext.Provider
      value={{ startNewDraft, stopRun, submitToLocalThread }}
    >
      <SessionChatRuntimeDestructiveActionsProvider
        actions={sessionRuntimeCleanupIndex}
      >
        <AssistantRuntimeProvider runtime={runtime}>
          {children}
        </AssistantRuntimeProvider>
      </SessionChatRuntimeDestructiveActionsProvider>
    </ChatRuntimeContext.Provider>
  );
}

function useMathReaderThreadRuntime(
  apiUrl: string,
  projectId: string,
  settingsRef: RefObject<AgentSettingsInput>,
  sessionRuntimeCleanupIndex: SessionChatRuntimeCleanupIndex,
  registerStopHandler: RegisterStopHandler,
  consumePendingCreatedThreadNavigation: (
    localThreadId: string,
    remoteThreadId: CanonicalThreadId,
  ) => void,
  ownershipForCanonical: (
    owner: ThreadRouteOwner,
    canonicalThreadId: CanonicalThreadId,
  ) => ThreadOwnership | null,
  threadOwnerships: ThreadOwnershipDirectory,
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

  const resumableSession = useResumableChatSession(resumableScope, {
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
  });

  // The pinned adapter forwards unclaimed options to useChat, but its public
  // option alias has not yet included useChat's stable throttle field.
  const chatRuntimeOptions = {
    transport: resumableSession.transport,
    generateId: uuidv4,
    toCreateMessage: createPdfChatMessage,
    onFinish: resumableSession.handleSettlement,
    throttle: CHAT_UI_THROTTLE_MS,
  } satisfies UseChatRuntimeOptions<PdfChatMessage> &
    Pick<UseChatOptions<PdfChatMessage>, "throttle">;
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

function createPdfChatMessage<UI_MESSAGE extends UIMessage = UIMessage>(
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

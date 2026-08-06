"use client";

/* eslint-disable react-refresh/only-export-components -- runtime context and hooks are one feature boundary. */

import {
  AssistantRuntimeProvider,
  type AssistantRuntime,
  type MessageFormatRepository,
  useRemoteThreadListRuntime,
} from "@assistant-ui/react";
import { flushTapSync } from "@assistant-ui/tap";
import { useQueryClient } from "@tanstack/react-query";
import {
  createContext,
  use,
  useCallback,
  useEffect,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
  useSyncExternalStore,
  type ReactNode,
} from "react";
import { flushSync } from "react-dom";
import { v4 as uuidv4 } from "uuid";

import { useLatestRef } from "@/hooks/use-latest-ref";
import {
  canonicalThreadId,
  type CanonicalThreadId,
} from "@/lib/chat/canonical-thread-id";
import type { PdfChatMessage } from "@/lib/chat/types";
import { logApiError } from "@/lib/frontend-logger";
import { SELECTED_PROJECT_THREAD_HISTORY_PROFILE } from "@/lib/chat/threads/history-cache";
import { projectThreadDirectoryForQuery } from "@/lib/chat/threads/list-cache";
import { useWorkspaceCaptureRef } from "@/sections/chat/run/chat-surface-context";
import { useAgentSettingsSnapshot } from "@/sections/chat/run/agent-settings";
import { useWorkspaceNavigation } from "@/sections/workspace/workspace-navigation";
import { useWorkspaceScope } from "@/sections/workspace/workspace-scope";
import {
  consumeThreadNavigationIntent,
  sameThreadOwner,
  ThreadOwnershipDirectory,
  type ThreadRouteOwner,
} from "./thread-ownership";
import {
  SessionCleanupProvider,
  SessionCleanupRegistry,
} from "./session-chat-runtime";
import type {
  ChatStopOutcome,
  ResumableChatSessionFactory,
} from "./resumable-chat-session";
import {
  usePerThreadChatRuntime,
  type RegisterStopHandler,
} from "./per-thread-chat-runtime";
import {
  ChatThreadPresentationStore,
  type ChatThreadPresentation,
} from "./chat-thread-presentation";
import { createRemoteThreadAdapter } from "./remote-thread-adapter";
import {
  createChatRuntimeCoordinator,
  type ChatNavigationIntent,
  type ChatRuntimeCoordinatorRuntimePort,
  type DraftTransitionOutcome,
  type SubmitToLocalThreadInput,
  type SubmitToLocalThreadResult,
  type SubmissionDraftRollback,
  type SubmissionSettlement,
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
  presentationStore: ChatThreadPresentationStore;
  registerSubmissionSettlementHandler: (
    handler: (settlement: SubmissionSettlement) => void,
  ) => () => void;
  startNewDraft: () => Promise<DraftTransitionOutcome>;
  stopRun: (localThreadId: string) => Promise<ChatStopOutcome>;
  submitToLocalThread: (
    input: SubmitToLocalThreadInput,
  ) => Promise<SubmitToLocalThreadResult>;
}>;

type ChatRuntimeProviderImplementationProps<TController> = Readonly<{
  children?: ReactNode;
  inspection?: Readonly<{
    chatUiThrottleMs?: number | null;
    createController: (runtime: AssistantRuntime) => TController;
    createResumableChatSession?: ResumableChatSessionFactory;
    onController: (controller: TController | null) => void;
    recordCanonicalImport?: (
      repository: MessageFormatRepository<PdfChatMessage>,
    ) => void;
  }>;
}>;

type ChatRuntimeProviderProps = Readonly<{ children?: ReactNode }>;

type ChatRuntimeProviderTestBoundaryProps<TController> = Readonly<{
  chatUiThrottleMs?: number | null;
  children?: ReactNode;
  createController: (runtime: AssistantRuntime) => TController;
  createResumableChatSession?: ResumableChatSessionFactory;
  onController: (controller: TController | null) => void;
  recordCanonicalImport?: (
    repository: MessageFormatRepository<PdfChatMessage>,
  ) => void;
}>;

const ChatRuntimeContext = createContext<ChatRuntimeContextValue | null>(null);
const fallbackPresentationStore = new ChatThreadPresentationStore();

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

export function useMathReaderChatThreadPresentation(
  localThreadId: string,
): ChatThreadPresentation {
  const presentationStore =
    use(ChatRuntimeContext)?.presentationStore ?? fallbackPresentationStore;
  return useSyncExternalStore(
    presentationStore.subscribe,
    () => presentationStore.get(localThreadId),
    () => presentationStore.get(localThreadId),
  );
}

export function ChatRuntimeProvider({ children }: ChatRuntimeProviderProps) {
  return (
    <ChatRuntimeProviderImplementation>
      {children}
    </ChatRuntimeProviderImplementation>
  );
}

export function ChatRuntimeProviderTestBoundary<TController>({
  chatUiThrottleMs,
  children,
  createController,
  createResumableChatSession,
  onController,
  recordCanonicalImport,
}: ChatRuntimeProviderTestBoundaryProps<TController>) {
  const inspection = useMemo(
    () => ({
      chatUiThrottleMs,
      createController,
      createResumableChatSession,
      onController,
      recordCanonicalImport,
    }),
    [
      chatUiThrottleMs,
      createController,
      createResumableChatSession,
      onController,
      recordCanonicalImport,
    ],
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
  const [sessionCleanupRegistry] = useState(() => new SessionCleanupRegistry());
  const [presentationStore] = useState(() => new ChatThreadPresentationStore());
  const stopHandlersRef = useRef(
    new Map<string, () => Promise<ChatStopOutcome>>(),
  );
  const runtimeRef = useRef<AssistantRuntime | null>(null);
  const submissionDraftRollbacksRef = useRef(
    new Map<string, SubmissionDraftRollback>(),
  );
  const submissionSettlementHandlersRef = useRef(
    new Set<(settlement: SubmissionSettlement) => void>(),
  );

  const registerSubmissionSettlementHandler = useCallback(
    (handler: (settlement: SubmissionSettlement) => void) => {
      submissionSettlementHandlersRef.current.add(handler);
      return () => submissionSettlementHandlersRef.current.delete(handler);
    },
    [],
  );
  const commitComposerText = useCallback(
    (composer: SubmissionDraftRollback["composer"], text: string) => {
      flushSync(() => flushTapSync(() => composer.setText(text)));
    },
    [],
  );
  const retainSubmissionDraft = useCallback(
    (rollback: SubmissionDraftRollback) => {
      submissionDraftRollbacksRef.current.set(rollback.submissionId, rollback);
    },
    [],
  );
  const reportSubmissionSettlement = useCallback(
    (settlement: SubmissionSettlement) => {
      const rollback = submissionDraftRollbacksRef.current.get(
        settlement.submissionId,
      );
      if (
        rollback?.apiUrl === settlement.apiUrl &&
        rollback.projectId === settlement.projectId &&
        rollback.threadId === settlement.threadId
      ) {
        submissionDraftRollbacksRef.current.delete(settlement.submissionId);
        if (
          settlement.outcome !== "admitted" &&
          rollback.composer.getState().text === ""
        ) {
          commitComposerText(rollback.composer, rollback.text);
        }
      }
      for (const handler of submissionSettlementHandlersRef.current) {
        handler(settlement);
      }
    },
    [commitComposerText],
  );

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
  const captureWorkspace = useCallback(
    () => captureWorkspaceRef.current?.() ?? null,
    [captureWorkspaceRef],
  );
  const readNavigationIntent = useCallback(
    () => navigationIntentRef.current,
    [],
  );

  const adapter = useMemo(() => {
    // The adapter stores these lazy readers; it does not invoke them during
    // render. React's ref lint cannot distinguish that dependency contract.
    // eslint-disable-next-line react-hooks/refs
    return createRemoteThreadAdapter({
      captureWorkspace,
      claimOwnership,
      createCreationToken: uuidv4,
      cleanupActions: sessionCleanupRegistry,
      directory: projectThreadDirectory,
      ownerships: threadOwnerships,
      queryClient,
      readNavigationIntent,
      scope: { apiUrl, projectId },
    });
  }, [
    apiUrl,
    captureWorkspace,
    claimOwnership,
    projectThreadDirectory,
    projectId,
    queryClient,
    readNavigationIntent,
    sessionCleanupRegistry,
    threadOwnerships,
  ]);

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
      return usePerThreadChatRuntime(
        {
          apiUrl,
          chatUiThrottleMs: inspection?.chatUiThrottleMs,
          consumePendingCreatedThreadNavigation,
          ownershipForCanonical,
          projectId,
          recordCanonicalImport: inspection?.recordCanonicalImport,
          registerStopHandler,
          sessionCleanupRegistry,
          settingsRef: agentSettingsRef,
          presentationStore,
          reportSubmissionSettlement,
          threadOwnerships,
        },
        inspection?.createResumableChatSession,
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
      commitComposerText,
      createCreationToken: uuidv4,
      createSubmissionId: uuidv4,
      getRuntime: getCoordinatorRuntime,
      logError: logApiError,
      ownershipForCanonical: (canonicalId) =>
        ownershipForCanonical(readScope(), canonicalId),
      readAgentSettings,
      readNavigationIntent,
      readScope,
      readWorkspaceCapture,
      retainSubmissionDraft,
      reportSubmissionSettlement,
      threadOwnerships,
    });
  }, [
    claimOwnership,
    commitComposerText,
    getCoordinatorRuntime,
    ownershipForCanonical,
    readAgentSettings,
    readNavigationIntent,
    readScope,
    readWorkspaceCapture,
    retainSubmissionDraft,
    reportSubmissionSettlement,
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
      value={{
        presentationStore,
        registerSubmissionSettlementHandler,
        startNewDraft,
        stopRun,
        submitToLocalThread,
      }}
    >
      <SessionCleanupProvider actions={sessionCleanupRegistry}>
        <AssistantRuntimeProvider runtime={runtime}>
          {children}
        </AssistantRuntimeProvider>
      </SessionCleanupProvider>
    </ChatRuntimeContext.Provider>
  );
}

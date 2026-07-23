"use client";

/* eslint-disable react-refresh/only-export-components -- runtime context and hooks are one feature boundary. */

import {
  AssistantRuntimeProvider,
  type AppendMessage,
  type AssistantRuntime,
  type ComposerState,
  type RemoteThreadListAdapter,
  type ThreadMessage,
  useAuiState,
  useRemoteThreadListRuntime,
} from "@assistant-ui/react";
import { useChatRuntime } from "@assistant-ui/react-ai-sdk";
import { useQueryClient } from "@tanstack/react-query";
import type { CreateUIMessage } from "@ai-sdk/react";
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
import { useThreadMessages } from "@/hooks/use-server-state";
import {
  deleteProjectChatThreadForApi,
  ensureProjectChatThreadForApi,
  getChatThreadForApi,
  listProjectChatThreadsForApi,
  updateChatThreadTitleForApi,
} from "@/lib/api/chat";
import type { PdfChatMessage } from "@/lib/chat/types";
import { backendSelectionsForChat } from "@/lib/chat/scope";
import {
  canonicalThreadId,
  type CanonicalThreadId,
} from "@/lib/chat/canonical-thread-id";
import { logApiError } from "@/lib/frontend-logger";
import { queryKeys } from "@/lib/query-keys";
import {
  sameVisibleWorkspaceScope,
  type VisibleWorkspaceScope,
} from "@/lib/workspace/visible-scope";
import type { PendingSelectionEntry } from "@/providers/selection";
import { useWorkspaceCaptureRef } from "@/sections/chat/run/chat-surface-context";
import { useAgentSettingsSnapshot } from "@/sections/chat/run/agent-settings";
import { useWorkspaceNavigation } from "@/sections/workspace/workspace-navigation";
import { useWorkspaceScope } from "@/sections/workspace/workspace-scope";
import {
  buildMathReaderStreamAction,
  canonicalMessageRepository,
  mathReaderRunContext,
  prepareMathReaderStreamRequest,
  type AgentSettingsInput,
  type MathReaderRunContext,
} from "./stream-request";
import {
  beginThreadInitialization,
  claimThreadOwnership,
  completeThreadInitialization,
  consumeThreadNavigationIntent,
  sameThreadOwner,
  type ThreadOwnership,
  type ThreadRouteOwner,
} from "./thread-ownership";
import {
  SessionChatRuntimeDestructiveActionsProvider,
  SessionChatRuntimeCleanupIndex,
} from "./session-chat-runtime";
import {
  deleteCanonicalThread,
  renameCanonicalThread,
} from "./canonical-thread-actions";
import type { ResumableChatScope } from "./resumable-chat";
import {
  useResumableChatSession,
  type ChatStopOutcome,
} from "./resumable-chat-session";

export type { MathReaderRunContext } from "./stream-request";
export type { ChatStopOutcome } from "./resumable-chat-session";

type ThreadNavigationIntent = Readonly<{
  apiUrl: string;
  generation: number;
  projectId: string;
  threadId: CanonicalThreadId | null;
}>;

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

export type DraftTransitionOutcome = "ready" | "superseded" | "failed";

export type SubmitToLocalThreadInput = Readonly<{
  localThreadId: string;
  readPendingSelections: () => readonly PendingSelectionEntry[];
}>;

export type SubmitToLocalThreadResult =
  | Readonly<{
      type: "submitted";
      pendingEntryIds: readonly string[];
    }>
  | Readonly<{ type: "ignored" }>
  | Readonly<{
      type: "blocked";
      reason: "opening" | "missing-project" | "workspace-not-ready";
    }>
  | Readonly<{
      type: "failed";
      error: unknown;
      wasDraft: boolean;
    }>;

export type ChatRuntimeObservedThread = Readonly<{
  composer: Pick<ComposerState, "canSend" | "runConfig" | "text">;
  isRunning: boolean;
  messages: readonly ThreadMessage[];
}>;

export type ChatRuntimeTestController = Readonly<{
  appendRunToSelected: (prompt: string, context: MathReaderRunContext) => void;
  cancelThread: (threadId: string) => void;
  deleteThreadItem: (threadId: string) => Promise<void>;
  failNextSubmitAppend: (error: Error) => void;
  failNextSwitchToNewThread: (error: Error) => void;
  getSelectedThread: () => Readonly<{
    localThreadId: string;
    remoteThreadId: string | undefined;
  }>;
  getThread: (threadId: string) => ChatRuntimeObservedThread;
  getThreadList: () => Readonly<{
    archivedThreadIds: readonly string[];
    mainThreadId: string;
    newThreadId: string | undefined;
    threadIds: readonly string[];
  }>;
  reloadSelectedMessageIfIdle: (messageId: string) => boolean;
  sendComposer: (threadId: string) => void;
  sessionIdentity: object;
  setComposerText: (threadId: string, text: string) => void;
  switchToThread: (threadId: string) => Promise<void>;
}>;

type ChatRuntimeProviderProps = Readonly<{
  children?: ReactNode;
  onTestController?: (controller: ChatRuntimeTestController | null) => void;
}>;

type RegisterStopHandler = (
  localThreadId: string,
  handler: () => Promise<ChatStopOutcome>,
) => () => void;

const ChatRuntimeContext = createContext<ChatRuntimeContextValue | null>(null);

function sameOwner(left: ThreadRouteOwner, right: ThreadRouteOwner) {
  return sameThreadOwner(left, right);
}

function sameNavigationIntent(
  left: ThreadNavigationIntent,
  right: ThreadNavigationIntent,
) {
  return (
    sameOwner(left, right) &&
    left.generation === right.generation &&
    left.threadId === right.threadId
  );
}

export function useMathReaderChatRuntime(): ChatRuntimeContextValue {
  const value = use(ChatRuntimeContext);
  if (!value) {
    throw new Error("Chat runtime hooks require ChatRuntimeProvider.");
  }
  return value;
}

export function ChatRuntimeProvider({
  children,
  onTestController,
}: ChatRuntimeProviderProps) {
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
  const navigationIntentRef = useRef<ThreadNavigationIntent>({
    apiUrl,
    generation: 0,
    projectId,
    threadId,
  });
  const [threadOwnerships] = useState(() => new Map<string, ThreadOwnership>());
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
  const testFaultsRef = useRef<{
    submitAppend?: Error;
    switchToNewThread?: Error;
  }>({});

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
    (targetThreadId: CanonicalThreadId) =>
      [...threadOwnerships.values()].find(
        (ownership) =>
          ownership.lifecycle.state === "ready" &&
          ownership.lifecycle.canonicalThreadId === targetThreadId,
      ) ?? null,
    [threadOwnerships],
  );

  const claimOwnership = useCallback(
    (
      localThreadId: string,
      owner: ThreadRouteOwner,
      canonicalId: CanonicalThreadId | null,
    ) => {
      const current =
        threadOwnerships.get(localThreadId) ??
        (canonicalId ? ownershipForCanonical(canonicalId) : null) ??
        undefined;
      const ownership = claimThreadOwnership(
        localThreadId,
        owner,
        canonicalId,
        current,
      );
      threadOwnerships.set(ownership.localThreadId, ownership);
      return ownership;
    },
    [ownershipForCanonical, threadOwnerships],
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

  const prepareRun = useCallback(
    (
      localThreadId: string,
      remoteThreadId: string | undefined,
      title: string,
      scope: VisibleWorkspaceScope,
    ) => {
      const canonicalId = remoteThreadId
        ? canonicalThreadId(remoteThreadId)
        : null;
      const scopedCanonicalId = scope.threadId;
      const existing =
        threadOwnerships.get(localThreadId) ??
        (canonicalId ? ownershipForCanonical(canonicalId) : null);
      if (
        existing &&
        (!sameOwner(existing, scope) ||
          (scopedCanonicalId !== null &&
            (existing.lifecycle.state !== "ready" ||
              existing.lifecycle.canonicalThreadId !== scopedCanonicalId)) ||
          (scopedCanonicalId === null && existing.lifecycle.state === "ready"))
      ) {
        return false;
      }
      const runtime = runtimeRef.current;
      if (!runtime) return false;
      const mainItem = runtime.threads.mainItem;
      if (mainItem.getState().id !== localThreadId) return false;
      const ownership =
        existing ?? claimOwnership(localThreadId, scope, canonicalId);
      if (ownership.lifecycle.state === "ready") return true;
      if (mainItem.getState().status !== "new") return false;
      const navigationIntent = navigationIntentRef.current;
      threadOwnerships.set(
        localThreadId,
        beginThreadInitialization(
          ownership,
          canonicalThreadId(uuidv4()),
          {
            generation: navigationIntent.generation,
            visibleThreadId: navigationIntent.threadId,
          },
          title,
        ),
      );
      return true;
    },
    [claimOwnership, ownershipForCanonical, threadOwnerships],
  );

  const submitToLocalThread = useCallback(
    async ({
      localThreadId,
      readPendingSelections,
    }: SubmitToLocalThreadInput): Promise<SubmitToLocalThreadResult> => {
      const runtime = runtimeRef.current;
      if (!runtime) return { type: "blocked", reason: "opening" };

      const actionScope = {
        apiUrl: scopeRef.current.apiUrl,
        projectId: scopeRef.current.projectId,
        threadId: scopeRef.current.threadId,
      } satisfies VisibleWorkspaceScope;
      if (!actionScope.projectId) {
        return { type: "blocked", reason: "missing-project" };
      }

      let remoteThreadId: string | undefined;
      try {
        const initialThread = runtime.threads.getById(localThreadId);
        const initialComposerState = initialThread.composer.getState();
        const initialPending = readPendingSelections();
        if (
          initialThread.getState().isRunning ||
          !initialComposerState.canSend ||
          initialPending.some((entry) => entry.status === "resolving")
        ) {
          return { type: "ignored" };
        }

        const title = initialComposerState.text.trim();
        if (!title) return { type: "ignored" };

        remoteThreadId = runtime.threads
          .getItemById(localThreadId)
          .getState().remoteId;
        if (!prepareRun(localThreadId, remoteThreadId, title, actionScope)) {
          return { type: "blocked", reason: "opening" };
        }

        if (!remoteThreadId) {
          await runtime.threads.getItemById(localThreadId).initialize();
        }

        // The route may have switched while initialization was pending. The
        // local ID remains a stable alias after initialization, so always
        // reacquire the exact thread that began this transaction.
        const submittingThread = runtime.threads.getById(localThreadId);
        const submittingComposer = submittingThread.composer;
        const composerState = submittingComposer.getState();
        const submittedText = composerState.text.trim();
        const pending = readPendingSelections();
        if (
          submittingThread.getState().isRunning ||
          !composerState.canSend ||
          pending.some((entry) => entry.status === "resolving") ||
          !submittedText
        ) {
          return { type: "ignored" };
        }

        const liveWorkspaceCapture = captureWorkspaceRef.current?.() ?? null;
        const ownership = threadOwnerships.get(localThreadId);
        const acknowledgedWorkspaceState =
          ownership?.lifecycle.state === "ready"
            ? ownership.lifecycle.workspaceState
            : null;
        const workspaceState =
          liveWorkspaceCapture &&
          sameVisibleWorkspaceScope(liveWorkspaceCapture.scope, actionScope)
            ? liveWorkspaceCapture.payload
            : acknowledgedWorkspaceState;
        if (!workspaceState) {
          return { type: "blocked", reason: "workspace-not-ready" };
        }

        const context: MathReaderRunContext = {
          selections: backendSelectionsForChat(
            pending.map((entry) => entry.selection),
          ),
          settings: agentSettingsRef.current,
          workspaceState,
        };
        const injectedAppendFailure = testFaultsRef.current.submitAppend;
        delete testFaultsRef.current.submitAppend;
        if (injectedAppendFailure) throw injectedAppendFailure;

        submittingThread.append({
          role: "user",
          content: [{ type: "text", text: submittedText }],
          runConfig: { custom: { mathReader: context } },
        });
        submittingComposer.setText("");
        return {
          type: "submitted",
          pendingEntryIds: pending.map((entry) => entry.id),
        };
      } catch (error) {
        return { type: "failed", error, wasDraft: !remoteThreadId };
      }
    },
    [
      agentSettingsRef,
      captureWorkspaceRef,
      prepareRun,
      scopeRef,
      threadOwnerships,
    ],
  );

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
      const ownership = ownershipForCanonical(nextThreadId);
      if (
        !ownership ||
        ownership.lifecycle.state !== "ready" ||
        !ownership.lifecycle.pendingNavigationIntent
      ) {
        return;
      }
      const intent = ownership.lifecycle.pendingNavigationIntent;
      threadOwnerships.set(
        ownership.localThreadId,
        consumeThreadNavigationIntent(ownership),
      );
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
    [navigateToOwnedThread, ownershipForCanonical, threadOwnerships],
  );

  const adapter = useMemo<RemoteThreadListAdapter>(
    () => ({
      async list() {
        const scope = scopeRef.current;
        if (!scope.projectId) return { threads: [] };
        const threads = await queryClient.fetchQuery({
          queryKey: queryKeys.projectThreads(scope.apiUrl, scope.projectId),
          queryFn: ({ signal }) =>
            listProjectChatThreadsForApi(scope.apiUrl, scope.projectId, {
              signal,
            }),
        });
        for (const thread of threads) {
          claimOwnership(
            thread.id,
            { apiUrl: scope.apiUrl, projectId: thread.project_id },
            thread.id,
          );
        }
        return {
          threads: threads.map((thread) => ({
            status: "regular" as const,
            remoteId: thread.id,
            title: thread.title,
            lastMessageAt: new Date(thread.updated_at),
            custom: { projectId: thread.project_id },
          })),
        };
      },
      async initialize(localThreadId) {
        const scope = scopeRef.current;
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
        threadOwnerships.set(localThreadId, pendingOwnership);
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
            localThreadId,
            completeThreadInitialization(
              current,
              settledThreadId,
              workspaceState,
            ),
          );
          return { remoteId: settledThreadId, externalId: undefined };
        } catch (error) {
          threadOwnerships.set(localThreadId, pendingOwnership);
          throw error;
        }
      },
      async fetch(remoteId) {
        const scope = scopeRef.current;
        const requestedThreadId = canonicalThreadId(remoteId);
        const thread = await getChatThreadForApi(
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
        await renameCanonicalThread(
          canonicalThreadId(remoteId),
          title,
          ownershipForCanonical,
          updateChatThreadTitleForApi,
        );
      },
      async delete(remoteId) {
        await deleteCanonicalThread(
          canonicalThreadId(remoteId),
          ownershipForCanonical,
          deleteProjectChatThreadForApi,
          (localThreadId) => threadOwnerships.delete(localThreadId),
        );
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
      captureWorkspaceRef,
      claimOwnership,
      ownershipForCanonical,
      queryClient,
      scopeRef,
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
      const ownership = ownershipForCanonical(canonicalId);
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

  const switchToNewThread = useCallback(async () => {
    const injectedFailure = testFaultsRef.current.switchToNewThread;
    delete testFaultsRef.current.switchToNewThread;
    if (injectedFailure) throw injectedFailure;
    await runtime.threads.switchToNewThread();
  }, [runtime]);

  const testController = useMemo<ChatRuntimeTestController>(() => {
    const observeThread = (threadId: string): ChatRuntimeObservedThread => {
      const thread = runtime.threads.getById(threadId);
      const state = thread.getState();
      const composer = thread.composer.getState();
      return {
        composer: {
          canSend: composer.canSend,
          runConfig: composer.runConfig,
          text: composer.text,
        },
        isRunning: state.isRunning,
        messages: state.messages,
      };
    };
    return {
      appendRunToSelected(prompt, context) {
        runtime.thread.append({
          role: "user",
          content: [{ type: "text", text: prompt }],
          runConfig: { custom: { mathReader: context } },
        });
      },
      cancelThread(threadId) {
        runtime.threads.getById(threadId).cancelRun();
      },
      deleteThreadItem(threadId) {
        return runtime.threads.getItemById(threadId).delete();
      },
      failNextSubmitAppend(error) {
        testFaultsRef.current.submitAppend = error;
      },
      failNextSwitchToNewThread(error) {
        testFaultsRef.current.switchToNewThread = error;
      },
      getSelectedThread() {
        const state = runtime.threads.mainItem.getState();
        return {
          localThreadId: state.id,
          remoteThreadId: state.remoteId,
        };
      },
      getThread: observeThread,
      getThreadList() {
        const state = runtime.threads.getState();
        return {
          archivedThreadIds: state.archivedThreadIds,
          mainThreadId: state.mainThreadId,
          newThreadId: state.newThreadId,
          threadIds: state.threadIds,
        };
      },
      reloadSelectedMessageIfIdle(messageId) {
        if (runtime.thread.getState().isRunning) return false;
        runtime.thread.getMessageById(messageId).reload();
        return true;
      },
      sendComposer(threadId) {
        runtime.threads.getById(threadId).composer.send();
      },
      sessionIdentity: {},
      setComposerText(threadId, text) {
        runtime.threads.getById(threadId).composer.setText(text);
      },
      switchToThread(threadId) {
        return runtime.threads.switchToThread(threadId);
      },
    };
  }, [runtime]);

  useLayoutEffect(() => {
    onTestController?.(testController);
    return () => onTestController?.(null);
  }, [onTestController, testController]);

  useEffect(() => {
    if (!initialThreadId) return;
    void runtime.threads.switchToThread(initialThreadId).catch((error) => {
      logApiError("Failed to select the initial chat thread", error);
    });
  }, [initialThreadId, runtime]);

  const transitionToDraft = useCallback(
    async (intent: ThreadNavigationIntent): Promise<DraftTransitionOutcome> => {
      let previous;
      try {
        previous = runtime.threads.mainItem.getState();
      } catch {
        try {
          await switchToNewThread();
          previous = runtime.threads.mainItem.getState();
        } catch (switchError) {
          logApiError("Failed to select a new chat draft", switchError);
          return "failed";
        }
      }
      const previousOwnership =
        threadOwnerships.get(previous.id) ??
        (previous.remoteId
          ? ownershipForCanonical(canonicalThreadId(previous.remoteId))
          : null);
      const previousThreadState = runtime.thread.getState();
      const canRescopeSingleton =
        previous.status === "new" &&
        previousOwnership?.lifecycle.state !== "initializing" &&
        previousThreadState.messages.length === 0 &&
        !previousThreadState.isRunning;

      try {
        await switchToNewThread();
      } catch (error) {
        logApiError("Failed to select a new chat draft", error);
        return "failed";
      }

      if (!sameNavigationIntent(navigationIntentRef.current, intent)) {
        const currentScope = scopeRef.current;
        if (currentScope.threadId) {
          try {
            await runtime.threads.switchToThread(currentScope.threadId);
          } catch (error) {
            logApiError("Failed to restore the current chat thread", error);
          }
        }
        return "superseded";
      }

      const selected = runtime.threads.mainItem.getState();
      if (selected.id === previous.id && !canRescopeSingleton) {
        logApiError(
          "Failed to select a new chat draft",
          new Error("The chat runtime did not select a new draft."),
        );
        return "failed";
      }
      claimOwnership(
        selected.id,
        { apiUrl: intent.apiUrl, projectId: intent.projectId },
        selected.remoteId ? canonicalThreadId(selected.remoteId) : null,
      );
      return "ready";
    },
    [
      claimOwnership,
      ownershipForCanonical,
      runtime,
      scopeRef,
      switchToNewThread,
      threadOwnerships,
    ],
  );

  const startNewDraft = useCallback(async () => {
    const scope = scopeRef.current;
    const intent = {
      apiUrl: scope.apiUrl,
      generation: navigationIntentRef.current.generation + 1,
      projectId: scope.projectId,
      threadId: null,
    } satisfies ThreadNavigationIntent;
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
        ? ownershipForCanonical(canonicalThreadId(selected.remoteId))
        : null);
    if (!ownership) {
      claimOwnership(
        selected.id,
        target,
        selected.remoteId ? canonicalThreadId(selected.remoteId) : null,
      );
      return;
    }
    if (sameOwner(ownership, target) && ownership.lifecycle.state !== "ready") {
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
    canonicalThreadId: CanonicalThreadId,
  ) => ThreadOwnership | null,
  threadOwnerships: Map<string, ThreadOwnership>,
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
      (remoteCanonicalId ? ownershipForCanonical(remoteCanonicalId) : null)
    );
  }, [
    localThreadId,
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
    staleTime: 0,
  });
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
    (threadId: CanonicalThreadId) => {
      const owner = ownershipForCanonical(threadId);
      const targetApiUrl = owner?.apiUrl ?? ownedApiUrl;
      const targetProjectId = owner?.projectId ?? ownedProjectId;
      void queryClient.invalidateQueries({
        queryKey: queryKeys.threadMessages(targetApiUrl, threadId),
        exact: true,
      });
      void queryClient.invalidateQueries({
        queryKey: queryKeys.documentChatAnchorsRoot(targetApiUrl),
      });
      if (targetProjectId) {
        void queryClient.invalidateQueries({
          queryKey: queryKeys.projectThreadsRoot(targetApiUrl, targetProjectId),
        });
      }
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
      return prepareMathReaderStreamRequest({
        action: buildMathReaderStreamAction({
          fallbackSettings: settingsRef.current,
          messages: options.messages,
          requestMetadata: options.requestMetadata,
          trigger: options.trigger,
        }),
        apiUrl: scope.apiUrl,
        canonicalThreadId: scope.threadId,
      });
    },
    onSubmissionStarted(scope) {
      consumePendingCreatedThreadNavigation(localThreadId, scope.threadId);
    },
    settleCanonicalHistory,
  });

  const runtime = useChatRuntime<PdfChatMessage>({
    transport: resumableSession.transport,
    generateId: uuidv4,
    toCreateMessage: createPdfChatMessage,
    onFinish: resumableSession.handleSettlement,
  });
  const hydratedAtRef = useRef(0);
  const initialHydrationImportedRef = useRef(false);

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
  return {
    id: uuidv4(),
    role: message.role,
    parts: message.content
      .filter((part) => part.type === "text")
      .map((part) => ({ type: "text" as const, text: part.text })),
    metadata: {
      ...(context?.selections.length ? { selections: context.selections } : {}),
      ...(message.sourceId ? { edit_target_message_id: message.sourceId } : {}),
    },
  } as unknown as CreateUIMessage<UI_MESSAGE>;
}

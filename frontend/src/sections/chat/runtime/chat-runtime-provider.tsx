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
  AssistantChatTransport,
  RESUMABLE_STREAM_ID_HEADER,
  useChatRuntime,
} from "@assistant-ui/react-ai-sdk";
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
import { toast } from "sonner";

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
import {
  canonicalThreadId,
  type CanonicalThreadId,
} from "@/lib/chat/canonical-thread-id";
import { logApiError } from "@/lib/frontend-logger";
import { queryKeys } from "@/lib/query-keys";
import type { ThreadWorkspacePayload } from "@/lib/workspace/thread-state";
import { useWorkspaceCaptureRef } from "@/sections/chat/run/chat-surface-context";
import { useAgentSettingsSnapshot } from "@/sections/chat/run/agent-settings";
import { useWorkspaceNavigation } from "@/sections/workspace/workspace-navigation";
import { useWorkspaceScope } from "@/sections/workspace/workspace-scope";
import {
  buildMathReaderStreamAction,
  canonicalMessageRepository,
  mathReaderRunContext,
  prepareMathReaderStreamRequest,
  sanitizeChatTransportResponse,
  type AgentSettingsInput,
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
import {
  createCanonicalHydrationBarrier,
  createThreadResumableStorage,
  isTerminalUiMessageStreamEvent,
  type ResumableChatScope,
} from "./resumable-chat";

export type { MathReaderRunContext } from "./stream-request";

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
  prepareRun: (
    localThreadId: string,
    remoteThreadId: string | undefined,
    title: string,
  ) => boolean;
  startNewDraft: () => Promise<DraftTransitionOutcome>;
  stopRun: (localThreadId: string) => Promise<ChatStopOutcome>;
  workspaceStateForThread: (
    localThreadId: string,
  ) => ThreadWorkspacePayload | null;
}>;

export type DraftTransitionOutcome = "ready" | "superseded" | "failed";
export type ChatStopOutcome = "stopped" | "unconfirmed";

type RegisterStopHandler = (
  localThreadId: string,
  handler: () => Promise<ChatStopOutcome>,
) => () => void;

class ResumableScopeController {
  #scope: ResumableChatScope | null = null;

  assign(scope: ResumableChatScope | null): void {
    this.#scope = scope;
  }

  resolve(): ResumableChatScope | null {
    return this.#scope;
  }
}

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

export function ChatRuntimeProvider({ children }: { children: ReactNode }) {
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
    ) => {
      const scope = scopeRef.current;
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
    [claimOwnership, ownershipForCanonical, scopeRef, threadOwnerships],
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
  const workspaceStateForThread = useCallback(
    (localThreadId: string) => {
      const ownership = threadOwnerships.get(localThreadId);
      return ownership?.lifecycle.state === "ready"
        ? ownership.lifecycle.workspaceState
        : null;
    },
    [threadOwnerships],
  );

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
          await runtime.threads.switchToNewThread();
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
        await runtime.threads.switchToNewThread();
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
      value={{ prepareRun, startNewDraft, stopRun, workspaceStateForThread }}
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
  const [resumableScopeController] = useState(
    () => new ResumableScopeController(),
  );
  useLayoutEffect(() => {
    resumableScopeController.assign(resumableScope);
  }, [resumableScope, resumableScopeController]);
  const [resumableStorage] = useState(() =>
    createThreadResumableStorage(() => resumableScopeController.resolve()),
  );
  useLayoutEffect(() => {
    resumableStorage.armRefreshRecovery();
  }, [resumableStorage]);
  const [hydrationBarrier] = useState(createCanonicalHydrationBarrier);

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

  const transport = useMemo(
    () =>
      new AssistantChatTransport<PdfChatMessage>({
        async fetch(input, init) {
          const method =
            init?.method ?? (input instanceof Request ? input.method : "GET");
          const isResume = method.toUpperCase() === "GET";
          if (isResume) {
            const scope = resumableScopeController.resolve();
            const hydration = await hydrationBarrier.wait();
            if (!scope || hydration === "failed") {
              resumableStorage.clear();
              if (scope) settleCanonicalHistory(scope.threadId);
              toast.error("Unable to resume the assistant response.", {
                description: "Canonical chat history could not be loaded.",
              });
              throw new Error(
                "Unable to resume the assistant response because chat history could not be loaded.",
              );
            }
            try {
              const response = await globalThis.fetch(input, init);
              if (response.status === 204) {
                resumableStorage.clear();
                settleCanonicalHistory(scope.threadId);
                // Chromium can expose a non-null empty body for an HTTP 204.
                // AssistantChatTransport pipes every non-null body into a new
                // Response, which is invalid for a null-body status.
                return new Response(null, {
                  headers: response.headers,
                  status: response.status,
                  statusText: response.statusText,
                });
              }
              if (!response.ok) {
                resumableStorage.clear();
                settleCanonicalHistory(scope.threadId);
                const sanitized = await sanitizeChatTransportResponse(response);
                toast.error("Unable to resume the assistant response.", {
                  description: await sanitized.clone().text(),
                });
                return sanitized;
              }
              return response;
            } catch (error) {
              resumableStorage.clear();
              settleCanonicalHistory(scope.threadId);
              logApiError("Failed to resume chat response", error);
              toast.error("Unable to resume the assistant response.", {
                description: "Canonical chat history was refreshed.",
              });
              throw new Error(
                "Unable to resume the assistant response. Canonical chat history was refreshed.",
              );
            }
          }

          const request = globalThis.fetch(input, init);
          consumePendingCreatedThreadNavigation(
            localThreadId,
            resolveCanonicalThreadId(),
          );
          try {
            const response = await sanitizeChatTransportResponse(await request);
            const streamId = response.headers.get(RESUMABLE_STREAM_ID_HEADER);
            if (streamId) resumableStorage.setStreamId(streamId);
            else resumableStorage.settleStreamIdCapture();
            return response;
          } catch (error) {
            resumableStorage.settleStreamIdCapture();
            throw error;
          }
        },
        prepareSendMessagesRequest(options) {
          const canonicalId = resolveCanonicalThreadId();
          const owner = readOwnership();
          const transportApiUrl = owner?.apiUrl ?? ownedApiUrl;
          resumableScopeController.assign({
            apiUrl: transportApiUrl,
            threadId: canonicalId,
          });
          resumableStorage.beginStreamIdCapture();
          return prepareMathReaderStreamRequest({
            action: buildMathReaderStreamAction({
              fallbackSettings: settingsRef.current,
              messages: options.messages,
              requestMetadata: options.requestMetadata,
              trigger: options.trigger,
            }),
            apiUrl: transportApiUrl,
            canonicalThreadId: canonicalId,
          });
        },
        resumable: {
          isFinishEvent: isTerminalUiMessageStreamEvent,
          resumeApi(streamId) {
            const scope = resumableScopeController.resolve();
            if (!scope) {
              throw new Error(
                "Canonical chat thread is unavailable for resume.",
              );
            }
            return `${scope.apiUrl}/api/v1/chat/threads/${scope.threadId}/streams/${encodeURIComponent(streamId)}`;
          },
          storage: resumableStorage,
        },
      }),
    [
      consumePendingCreatedThreadNavigation,
      hydrationBarrier,
      localThreadId,
      ownedApiUrl,
      readOwnership,
      resolveCanonicalThreadId,
      resumableScopeController,
      resumableStorage,
      settleCanonicalHistory,
      settingsRef,
    ],
  );

  const handleSettlement = useCallback(() => {
    let canonicalId: CanonicalThreadId;
    try {
      canonicalId = resolveCanonicalThreadId();
    } catch {
      return;
    }
    settleCanonicalHistory(canonicalId);
  }, [resolveCanonicalThreadId, settleCanonicalHistory]);

  const runtime = useChatRuntime<PdfChatMessage>({
    transport,
    generateId: uuidv4,
    toCreateMessage: createPdfChatMessage,
    onError: handleSettlement,
    onFinish: handleSettlement,
    onResumeError(error) {
      resumableStorage.clear();
      handleSettlement();
      logApiError("Failed to resume chat response", error);
      toast.error("Unable to resume the assistant response.", {
        description: "Canonical chat history was refreshed.",
      });
    },
  });
  const hydratedAtRef = useRef(0);
  const initialHydrationImportedRef = useRef(false);

  const stopActiveRun = useCallback(async (): Promise<ChatStopOutcome> => {
    const scope = resumableScopeController.resolve();
    let outcome: ChatStopOutcome = "unconfirmed";
    if (scope) {
      const timeoutController = new AbortController();
      const timeout = window.setTimeout(
        () => timeoutController.abort(),
        10_000,
      );
      try {
        const streamId = await resumableStorage.waitForActiveStreamId(
          timeoutController.signal,
        );
        if (streamId && !timeoutController.signal.aborted) {
          const response = await globalThis.fetch(
            `${scope.apiUrl}/api/v1/chat/threads/${scope.threadId}/streams/${encodeURIComponent(streamId)}`,
            { method: "DELETE", signal: timeoutController.signal },
          );
          if (response.ok) {
            outcome = "stopped";
          } else {
            const sanitized = await sanitizeChatTransportResponse(response);
            logApiError(
              "Failed to stop chat response",
              new Error(await sanitized.text()),
            );
          }
        }
      } catch (error) {
        logApiError("Failed to stop chat response", error);
      } finally {
        window.clearTimeout(timeout);
      }
    }

    try {
      runtime.thread.cancelRun();
    } finally {
      resumableStorage.clear();
      if (scope) settleCanonicalHistory(scope.threadId);
    }
    return outcome;
  }, [
    resumableScopeController,
    resumableStorage,
    runtime,
    settleCanonicalHistory,
  ]);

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
      () => {
        try {
          runtime.thread.cancelRun();
        } finally {
          resumableStorage.clear();
        }
      },
    );
  }, [
    ownedApiUrl,
    ownedProjectId,
    remoteCanonicalId,
    resumableStorage,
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
          resumableStorage.hasRefreshRecoveryCandidate()))
    ) {
      hydratedAtRef.current = messagesQuery.dataUpdatedAt;
      runtime.thread.importExternalState(
        canonicalMessageRepository(messagesQuery.data),
      );
      initialHydrationImportedRef.current = true;
      hydrationBarrier.release("ready");
      return;
    }
    if (messagesQuery.isError && !messagesQuery.data) {
      hydrationBarrier.release("failed");
    }
  }, [
    hydrationBarrier,
    isRunning,
    messagesQuery.data,
    messagesQuery.dataUpdatedAt,
    messagesQuery.isError,
    remoteCanonicalId,
    resumableStorage,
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

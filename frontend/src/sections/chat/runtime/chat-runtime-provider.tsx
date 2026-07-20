"use client";

/* eslint-disable react-refresh/only-export-components -- runtime context and hooks are one feature boundary. */

import {
  AssistantRuntimeProvider,
  type AppendMessage,
  type RemoteThreadListAdapter,
  useAuiState,
  useRemoteThreadListRuntime,
} from "@assistant-ui/react";
import {
  AssistantChatTransport,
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
import type { AgentSettingsInput } from "@/lib/chat/scope";
import type { PdfChatMessage } from "@/lib/chat/types";
import { logApiError } from "@/lib/frontend-logger";
import { queryKeys } from "@/lib/query-keys";
import { useWorkspaceCaptureRef } from "@/sections/chat/run/chat-surface-context";
import { useChatRunContext } from "@/sections/chat/run/chat-run-context";
import { useWorkspaceNavigation } from "@/sections/workspace/workspace-navigation";
import { useWorkspaceScope } from "@/sections/workspace/workspace-scope";
import {
  canonicalMessageRepository,
  prepareMathReaderStreamRequest,
  sanitizeChatTransportResponse,
  type MathReaderRunContext,
} from "./stream-request";
import {
  SessionChatRuntimeDestructiveActionsProvider,
  SessionChatRuntimeRegistry,
} from "./session-chat-runtime";

export type { MathReaderRunContext } from "./stream-request";

type PendingInitialization = Readonly<{
  apiUrl: string;
  candidateRemoteId: string;
  context: MathReaderRunContext;
  projectId: string;
  routeOrigin: ThreadRouteOrigin;
  title: string;
}>;

type ThreadRouteOwner = Readonly<{
  apiUrl: string;
  projectId: string;
}>;

type ThreadRouteOrigin = ThreadRouteOwner &
  Readonly<{
    generation: number;
    localThreadId: string;
    visibleThreadId: string | null;
  }>;

type ThreadNavigationIntent = Readonly<{
  apiUrl: string;
  generation: number;
  projectId: string;
  threadId: string | null;
}>;

type PendingThreadNavigation = ThreadRouteOwner &
  Readonly<{
    threadId: string;
  }>;

type ChatRuntimeContextValue = Readonly<{
  prepareRun: (
    localThreadId: string,
    remoteThreadId: string | undefined,
    title: string,
    context: MathReaderRunContext,
  ) => void;
}>;

const ChatRuntimeContext = createContext<ChatRuntimeContextValue | null>(null);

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
  const { settingsPayload } = useChatRunContext();
  const scopeRef = useLatestRef({ apiUrl, projectId, threadId });
  const navigationIntentRef = useRef<ThreadNavigationIntent>({
    apiUrl,
    generation: 0,
    projectId,
    threadId,
  });
  const pendingInitializationsRef = useRef(
    new Map<string, PendingInitialization>(),
  );
  const preparedRunContextsRef = useRef(
    new Map<string, MathReaderRunContext>(),
  );
  const [initializedThreadIds] = useState(() => new Map<string, string>());
  const threadRouteOwnersRef = useRef(new Map<string, ThreadRouteOwner>());
  const pendingCreatedThreadOriginsRef = useRef(
    new Map<string, ThreadRouteOrigin>(),
  );
  const pendingThreadNavigationRef = useRef<PendingThreadNavigation | null>(
    null,
  );
  const [sessionRuntimeRegistry] = useState(
    () => new SessionChatRuntimeRegistry(),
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
      context: MathReaderRunContext,
    ) => {
      preparedRunContextsRef.current.set(localThreadId, context);
      if (remoteThreadId && !remoteThreadId.startsWith("__LOCALID_")) {
        preparedRunContextsRef.current.set(remoteThreadId, context);
      }
      if (remoteThreadId && !remoteThreadId.startsWith("__LOCALID_")) {
        pendingInitializationsRef.current.delete(localThreadId);
        return;
      }
      const scope = scopeRef.current;
      const navigationIntent = navigationIntentRef.current;
      const pending = pendingInitializationsRef.current.get(localThreadId);
      pendingInitializationsRef.current.set(localThreadId, {
        apiUrl: scope.apiUrl,
        candidateRemoteId: pending?.candidateRemoteId ?? uuidv4(),
        context,
        projectId: scope.projectId,
        routeOrigin:
          pending?.routeOrigin ??
          ({
            apiUrl: navigationIntent.apiUrl,
            generation: navigationIntent.generation,
            localThreadId,
            projectId: navigationIntent.projectId,
            visibleThreadId: navigationIntent.threadId,
          } satisfies ThreadRouteOrigin),
        title,
      });
    },
    [scopeRef],
  );
  const consumePreparedRunContext = useCallback(
    (localThreadId: string, remoteThreadId: string | undefined) => {
      const context =
        preparedRunContextsRef.current.get(localThreadId) ??
        (remoteThreadId
          ? preparedRunContextsRef.current.get(remoteThreadId)
          : null) ??
        null;
      preparedRunContextsRef.current.delete(localThreadId);
      if (remoteThreadId) {
        preparedRunContextsRef.current.delete(remoteThreadId);
      }
      return context;
    },
    [],
  );

  const navigateToOwnedThread = useCallback(
    (owner: ThreadRouteOwner, nextThreadId: string) => {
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
    (nextThreadId: string | undefined) => {
      if (!nextThreadId) return;
      const origin = pendingCreatedThreadOriginsRef.current.get(nextThreadId);
      if (!origin) return;
      pendingCreatedThreadOriginsRef.current.delete(nextThreadId);
      const current = navigationIntentRef.current;
      if (
        current.apiUrl !== origin.apiUrl ||
        current.projectId !== origin.projectId ||
        current.threadId !== origin.visibleThreadId ||
        current.generation !== origin.generation
      ) {
        return;
      }
      navigateToOwnedThread(origin, nextThreadId);
    },
    [navigateToOwnedThread],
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
          threadRouteOwnersRef.current.set(thread.id, {
            apiUrl: scope.apiUrl,
            projectId: thread.project_id,
          });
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
        initializedThreadIds.delete(localThreadId);
        const scope = scopeRef.current;
        const prepared = pendingInitializationsRef.current.get(localThreadId);
        const projectId = prepared?.projectId ?? scope.projectId;
        if (!projectId) {
          throw new Error("Select a project before starting a chat.");
        }
        const capturedWorkspace = captureWorkspaceRef.current?.();
        const workspaceState =
          prepared?.context.workspaceState ?? capturedWorkspace?.payload;
        if (!workspaceState) {
          throw new Error("The reader workspace is not ready for chat.");
        }
        const pending =
          prepared ??
          ({
            apiUrl: scope.apiUrl,
            candidateRemoteId: uuidv4(),
            context: {
              selections: [],
              settings: settingsPayload,
              workspaceState,
            },
            projectId,
            routeOrigin: {
              apiUrl: navigationIntentRef.current.apiUrl,
              generation: navigationIntentRef.current.generation,
              localThreadId,
              projectId: navigationIntentRef.current.projectId,
              visibleThreadId: navigationIntentRef.current.threadId,
            },
            title: "New chat",
          } satisfies PendingInitialization);
        const owner = {
          apiUrl: pending.apiUrl,
          projectId: pending.projectId,
        } satisfies ThreadRouteOwner;
        pendingInitializationsRef.current.set(localThreadId, pending);
        const thread = await ensureProjectChatThreadForApi(
          pending.apiUrl,
          pending.projectId,
          pending.candidateRemoteId,
          {
            title: pending.title,
            workspaceState,
          },
        );
        initializedThreadIds.set(localThreadId, thread.id);
        threadRouteOwnersRef.current.set(thread.id, owner);
        pendingCreatedThreadOriginsRef.current.set(
          thread.id,
          pending.routeOrigin,
        );
        if (pendingInitializationsRef.current.get(localThreadId) === pending) {
          pendingInitializationsRef.current.delete(localThreadId);
        }
        return { remoteId: thread.id, externalId: undefined };
      },
      async fetch(remoteId) {
        const scope = scopeRef.current;
        const thread = await getChatThreadForApi(scope.apiUrl, remoteId);
        threadRouteOwnersRef.current.set(thread.id, {
          apiUrl: scope.apiUrl,
          projectId: thread.project_id,
        });
        return {
          status: "regular",
          remoteId: thread.id,
          title: thread.title,
          lastMessageAt: new Date(thread.updated_at),
          custom: { projectId: thread.project_id },
        };
      },
      async rename(remoteId, title) {
        const scope = scopeRef.current;
        await updateChatThreadTitleForApi(scope.apiUrl, remoteId, title);
      },
      async delete(remoteId) {
        const scope = scopeRef.current;
        if (!scope.projectId) return;
        await deleteProjectChatThreadForApi(
          scope.apiUrl,
          scope.projectId,
          remoteId,
        );
        threadRouteOwnersRef.current.delete(remoteId);
        pendingCreatedThreadOriginsRef.current.delete(remoteId);
        for (const [localThreadId, canonicalThreadId] of initializedThreadIds) {
          if (canonicalThreadId === remoteId) {
            initializedThreadIds.delete(localThreadId);
          }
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
      captureWorkspaceRef,
      initializedThreadIds,
      queryClient,
      scopeRef,
      settingsPayload,
    ],
  );

  const runtime = useRemoteThreadListRuntime({
    adapter,
    threadId: threadId ?? undefined,
    onThreadIdChange: (nextThreadId) => {
      const scope = scopeRef.current;
      if (!nextThreadId || nextThreadId === scope.threadId) return;
      if (pendingCreatedThreadOriginsRef.current.has(nextThreadId)) return;
      const owner = threadRouteOwnersRef.current.get(nextThreadId);
      if (!owner) return;
      navigateToOwnedThread(owner, nextThreadId);
    },
    runtimeHook: function MathReaderThreadRuntime() {
      return useMathReaderThreadRuntime(
        apiUrl,
        projectId,
        settingsPayload,
        sessionRuntimeRegistry,
        consumePendingCreatedThreadNavigation,
        consumePreparedRunContext,
        initializedThreadIds,
        threadRouteOwnersRef.current,
      );
    },
  });
  const [initialThreadId] = useState(threadId);

  useEffect(() => {
    if (!initialThreadId) return;
    void runtime.threads.switchToThread(initialThreadId).catch((error) => {
      logApiError("Failed to select the initial chat thread", error);
    });
  }, [initialThreadId, runtime]);

  return (
    <ChatRuntimeContext.Provider value={{ prepareRun }}>
      <SessionChatRuntimeDestructiveActionsProvider
        actions={sessionRuntimeRegistry}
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
  settings: AgentSettingsInput,
  sessionRuntimeRegistry: SessionChatRuntimeRegistry,
  consumePendingCreatedThreadNavigation: (
    remoteThreadId: string | undefined,
  ) => void,
  consumePreparedRunContext: (
    localThreadId: string,
    remoteThreadId: string | undefined,
  ) => MathReaderRunContext | null,
  initializedThreadIds: Map<string, string>,
  threadRouteOwners: Map<string, ThreadRouteOwner>,
) {
  const queryClient = useQueryClient();
  const localThreadId = useAuiState((state) => state.threadListItem.id);
  const remoteId = useAuiState((state) => state.threadListItem.remoteId);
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
  const canonicalThreadId =
    remoteId && !remoteId.startsWith("__LOCALID_")
      ? remoteId
      : initializedThreadIds.get(localThreadId);
  const canonicalOwner = canonicalThreadId
    ? threadRouteOwners.get(canonicalThreadId)
    : undefined;
  const ownedApiUrl = canonicalOwner?.apiUrl ?? initialApiUrl;
  const ownedProjectId =
    canonicalOwner?.projectId ?? metadataProjectId ?? initialProjectId;
  const messagesQuery = useThreadMessages(ownedApiUrl, remoteId ?? "", {
    enabled: Boolean(remoteId),
    staleTime: 0,
  });

  const resolveCanonicalThreadId = useCallback(() => {
    const threadId =
      remoteId && !remoteId.startsWith("__LOCALID_")
        ? remoteId
        : initializedThreadIds.get(localThreadId);
    if (!threadId || threadId.startsWith("__LOCALID_")) {
      throw new Error("Chat thread initialization did not settle.");
    }
    return threadId;
  }, [initializedThreadIds, localThreadId, remoteId]);

  const releaseInitializedThreadId = useCallback(() => {
    initializedThreadIds.delete(localThreadId);
  }, [initializedThreadIds, localThreadId]);

  const settleCanonicalHistory = useCallback(
    (threadId: string) => {
      const owner = threadRouteOwners.get(threadId);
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
    [ownedApiUrl, ownedProjectId, queryClient, threadRouteOwners],
  );

  const transport = useMemo(
    () =>
      new AssistantChatTransport<PdfChatMessage>({
        async fetch(input, init) {
          const request = globalThis.fetch(input, init);
          consumePendingCreatedThreadNavigation(resolveCanonicalThreadId());
          return sanitizeChatTransportResponse(await request);
        },
        prepareSendMessagesRequest(options) {
          const canonicalThreadId = resolveCanonicalThreadId();
          const preparedRunContext = consumePreparedRunContext(
            localThreadId,
            remoteId,
          );
          return prepareMathReaderStreamRequest({
            apiUrl: ownedApiUrl,
            canonicalThreadId,
            trigger: options.trigger,
            messageId: options.messageId,
            messages: options.messages,
            runContext:
              mathReaderRunContext(options.requestMetadata) ??
              preparedRunContext,
            fallbackSettings: settings,
          });
        },
      }),
    [
      consumePendingCreatedThreadNavigation,
      consumePreparedRunContext,
      localThreadId,
      ownedApiUrl,
      remoteId,
      resolveCanonicalThreadId,
      settings,
    ],
  );

  const handleError = useCallback(() => {
    let canonicalThreadId: string;
    try {
      canonicalThreadId = resolveCanonicalThreadId();
    } catch {
      releaseInitializedThreadId();
      return;
    }
    try {
      settleCanonicalHistory(canonicalThreadId);
    } finally {
      releaseInitializedThreadId();
    }
  }, [
    releaseInitializedThreadId,
    resolveCanonicalThreadId,
    settleCanonicalHistory,
  ]);

  const handleFinish = useCallback(() => {
    let canonicalThreadId: string;
    try {
      canonicalThreadId = resolveCanonicalThreadId();
    } catch {
      releaseInitializedThreadId();
      return;
    }
    try {
      settleCanonicalHistory(canonicalThreadId);
    } finally {
      releaseInitializedThreadId();
    }
  }, [
    releaseInitializedThreadId,
    resolveCanonicalThreadId,
    settleCanonicalHistory,
  ]);

  const runtime = useChatRuntime<PdfChatMessage>({
    transport,
    generateId: uuidv4,
    toCreateMessage: createPdfChatMessage,
    onError: handleError,
    onFinish: handleFinish,
  });
  const hydratedAtRef = useRef(0);

  useEffect(() => {
    if (!remoteId || !ownedProjectId) return;
    return sessionRuntimeRegistry.register(
      {
        apiUrl: ownedApiUrl,
        projectId: ownedProjectId,
        threadId: remoteId,
      },
      runtime.thread,
    );
  }, [ownedApiUrl, ownedProjectId, remoteId, runtime, sessionRuntimeRegistry]);

  useEffect(() => {
    if (
      !messagesQuery.data ||
      !messagesQuery.dataUpdatedAt ||
      messagesQuery.dataUpdatedAt === hydratedAtRef.current ||
      isRunning
    ) {
      return;
    }
    hydratedAtRef.current = messagesQuery.dataUpdatedAt;
    runtime.thread.importExternalState(
      canonicalMessageRepository(messagesQuery.data),
    );
  }, [isRunning, messagesQuery.data, messagesQuery.dataUpdatedAt, runtime]);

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

function mathReaderRunContext(metadata: unknown): MathReaderRunContext | null {
  if (!metadata || typeof metadata !== "object") return null;
  const custom = (metadata as { custom?: unknown }).custom;
  if (!custom || typeof custom !== "object") return null;
  return (custom as { mathReader?: MathReaderRunContext }).mathReader ?? null;
}

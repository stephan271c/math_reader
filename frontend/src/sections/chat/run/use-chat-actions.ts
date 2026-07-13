"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { useQueryClient } from "@tanstack/react-query";

import { useLatestRef } from "@/hooks/use-latest-ref";
import { useThreadMessages } from "@/hooks/use-server-state";
import {
  createProjectChatThreadForApi,
  editChatMessageForApi,
  forkChatThreadAtMessageForApi,
  listChatThreadMessagesForApi,
  regenerateChatResponseForApi,
  startChatRunForApi,
  stopCurrentChatRunForApi,
  type ChatEditSelectionMutation,
} from "@/lib/chat-api";
import type { AgentSettingsInput, ChatRunContext } from "@/lib/chat-scope";
import type { ChatThread, Message } from "@/lib/chat-types";
import { logApiError } from "@/lib/frontend-logger";
import { queryKeys } from "@/lib/query-keys";
import {
  invalidateProjectThreads,
  upsertProjectThread,
} from "@/lib/thread-list-cache";
import type {
  NewThreadWorkspaceHandoff,
  ThreadWorkspacePayload,
} from "@/lib/thread-workspace-state";
import {
  chatMessageTail,
  contentToString,
} from "@/sections/chat/messages/chat-message-transforms";
import { useWorkspaceHandoffCaptureRef } from "@/sections/chat/run/chat-surface-context";
import {
  useThreadLiveState,
  type RegenerateResponseTarget,
  type ThreadRegenerationState,
} from "@/sections/chat/run/use-thread-live-state";
import { useWorkspaceNavigation } from "@/sections/workspace/workspace-navigation";

const EMPTY_MESSAGES: Message[] = [];
const UNAVAILABLE_REGENERATION = Object.freeze({
  availability: "unavailable",
} as const);

type ChatRouteScope = Readonly<{
  apiUrl: string;
  projectId: string;
  threadId: string | null;
}>;

export type SubmitSettlement = Readonly<{
  createdThreadId: string | null;
  error: Error | null;
  kind: "admitted" | "ambiguous" | "definitive-rejection";
  sourceScope: ChatRouteScope;
}>;

export type ChatActions = Readonly<{
  canStop: boolean;
  canonicalMessages: Message[];
  commandError: Error | null;
  connectionError: Error | null;
  edit: (
    humanMessageId: string,
    message: string,
    context: ChatRunContext,
    options?: { selectionMutation?: ChatEditSelectionMutation },
  ) => Promise<boolean>;
  fork: (assistantMessageId: string) => Promise<boolean>;
  generationError: string | null;
  hasLiveSnapshot: boolean;
  isBusy: boolean;
  isRunning: boolean;
  isStopping: boolean;
  liveAssistant: Message | null;
  regenerate: (
    target: RegenerateResponseTarget,
    settings: AgentSettingsInput,
  ) => Promise<boolean>;
  regeneration: ThreadRegenerationState;
  stop: () => Promise<boolean>;
  submit: (
    humanMessage: Message,
    context: ChatRunContext,
  ) => Promise<SubmitSettlement>;
}>;

export type UseChatActionsOptions = {
  apiUrl: string;
  projectId: string;
  threadId: string | null;
};

type ScopedCommandError = Readonly<{
  error: Error;
  scope: ChatRouteScope;
}>;

type StopRequest = Readonly<{
  apiUrl: string;
  threadId: string;
}>;

function sameScope(left: ChatRouteScope, right: ChatRouteScope): boolean {
  return (
    left.apiUrl === right.apiUrl &&
    left.projectId === right.projectId &&
    left.threadId === right.threadId
  );
}

function scopeOwnsSettlement(
  current: ChatRouteScope,
  source: ChatRouteScope,
  createdThreadId: string | null,
): boolean {
  return (
    current.apiUrl === source.apiUrl &&
    current.projectId === source.projectId &&
    (current.threadId === source.threadId ||
      (createdThreadId !== null && current.threadId === createdThreadId))
  );
}

function isDefinitivePreAdmissionRejection(error: unknown): boolean {
  return (
    error instanceof Error &&
    "status" in error &&
    typeof error.status === "number" &&
    error.status >= 400 &&
    error.status < 500
  );
}

function requireSubmittedHuman(message: Message): string {
  if (message.role !== "user") {
    throw new Error("Cannot submit chat run: user message is required.");
  }
  const text = contentToString(message).trim();
  if (!text || !message.id) {
    throw new Error("Cannot submit an empty chat message.");
  }
  return text;
}

function workspaceStateForScope(
  scope: ChatRouteScope & { threadId: null },
  handoff: NewThreadWorkspaceHandoff | null,
): ThreadWorkspacePayload | undefined {
  return handoff &&
    handoff.scope.apiUrl === scope.apiUrl &&
    handoff.scope.projectId === scope.projectId &&
    handoff.scope.threadId === null &&
    handoff.payload
    ? handoff.payload
    : undefined;
}

export function useChatActions({
  apiUrl,
  projectId,
  threadId,
}: UseChatActionsOptions): ChatActions {
  const queryClient = useQueryClient();
  const navigation = useWorkspaceNavigation();
  const captureWorkspaceHandoffRef = useWorkspaceHandoffCaptureRef();
  const routeScope: ChatRouteScope = { apiUrl, projectId, threadId };
  const routeScopeRef = useLatestRef(routeScope);
  const pendingCommandRef = useRef(false);
  const [pendingCommand, setPendingCommand] = useState(false);
  const [scopedCommandError, setScopedCommandError] =
    useState<ScopedCommandError | null>(null);
  const [stopRequest, setStopRequest] = useState<StopRequest | null>(null);
  const messagesQuery = useThreadMessages(apiUrl, threadId ?? "", {
    enabled: Boolean(threadId),
  });
  const canonicalMessages = messagesQuery.data ?? EMPTY_MESSAGES;
  const liveProjection = useThreadLiveState({ apiUrl, projectId, threadId });
  const live = liveProjection.live;
  const stopRequestIsCurrent = Boolean(
    stopRequest &&
    stopRequest.apiUrl === apiUrl &&
    stopRequest.threadId === threadId,
  );
  const isRunning = live?.activity === "running";
  const isStopping = stopRequestIsCurrent && isRunning;
  const existingThreadUnavailable = Boolean(
    threadId && (!liveProjection.hasSnapshot || liveProjection.connectionError),
  );
  const isBusy = Boolean(
    pendingCommand || existingThreadUnavailable || isRunning || isStopping,
  );
  const regeneration = live?.regeneration ?? UNAVAILABLE_REGENERATION;
  const visibleCommandError =
    scopedCommandError && sameScope(scopedCommandError.scope, routeScope)
      ? scopedCommandError.error
      : null;

  useEffect(() => {
    if (
      stopRequest &&
      (stopRequest.apiUrl !== apiUrl ||
        stopRequest.threadId !== threadId ||
        live?.activity === "quiescent")
    ) {
      // Backend quiescence or route replacement retires the local Stop acknowledgement guard.
      // eslint-disable-next-line react-hooks/set-state-in-effect
      setStopRequest(null);
    }
  }, [apiUrl, live?.activity, stopRequest, threadId]);

  const beginCommand = useCallback((): boolean => {
    if (pendingCommandRef.current) return false;
    pendingCommandRef.current = true;
    setPendingCommand(true);
    setScopedCommandError(null);
    return true;
  }, [setPendingCommand, setScopedCommandError]);

  const finishCommand = useCallback(() => {
    pendingCommandRef.current = false;
    setPendingCommand(false);
  }, [setPendingCommand]);

  const publishCommandError = useCallback(
    (
      error: Error,
      sourceScope: ChatRouteScope,
      createdThreadId: string | null = null,
    ) => {
      logApiError("Chat command failed", error);
      if (
        scopeOwnsSettlement(routeScopeRef.current, sourceScope, createdThreadId)
      ) {
        setScopedCommandError({
          error,
          scope: { ...routeScopeRef.current },
        });
      }
    },
    [routeScopeRef],
  );

  const refreshProjectThreads = useCallback(
    (scope: Pick<ChatRouteScope, "apiUrl" | "projectId">) => {
      void invalidateProjectThreads(queryClient, scope).catch((error) => {
        logApiError("Failed to refresh chat threads", error);
      });
    },
    [queryClient],
  );

  const reconcileAmbiguousSubmit = useCallback(
    async (
      scope: ChatRouteScope & { threadId: string },
      humanMessageId: string,
    ): Promise<boolean> => {
      try {
        const canonical = await listChatThreadMessagesForApi(
          scope.apiUrl,
          scope.threadId,
          { cache: "no-store" },
        );
        queryClient.setQueryData(
          queryKeys.threadMessages(scope.apiUrl, scope.threadId),
          canonical,
        );
        const admitted = canonical.some(
          (message) => message.role === "user" && message.id === humanMessageId,
        );
        if (admitted) {
          void queryClient.invalidateQueries({
            queryKey: queryKeys.documentChatAnchorsRoot(scope.apiUrl),
          });
        }
        return admitted;
      } catch (error) {
        logApiError("Failed to reconcile chat admission", error);
        return false;
      }
    },
    [queryClient],
  );

  const submit = useCallback<ChatActions["submit"]>(
    async (humanMessage, context) => {
      const sourceScope = { ...routeScopeRef.current };
      let createdThreadId: string | null = null;
      let text: string;
      try {
        text = requireSubmittedHuman(humanMessage);
      } catch (error) {
        return {
          createdThreadId,
          error: error instanceof Error ? error : new Error(String(error)),
          kind: "definitive-rejection",
          sourceScope,
        };
      }
      if (!sourceScope.projectId || !beginCommand()) {
        return {
          createdThreadId,
          error: new Error("Another chat command is already pending."),
          kind: "definitive-rejection",
          sourceScope,
        };
      }

      try {
        let commandScope: ChatRouteScope & { threadId: string };
        if (sourceScope.threadId) {
          commandScope = {
            ...sourceScope,
            threadId: sourceScope.threadId,
          };
        } else {
          const noThreadScope = { ...sourceScope, threadId: null } as const;
          let createdThread: ChatThread;
          try {
            const workspaceState = workspaceStateForScope(
              noThreadScope,
              captureWorkspaceHandoffRef.current?.() ?? null,
            );
            createdThread = await createProjectChatThreadForApi(
              sourceScope.apiUrl,
              sourceScope.projectId,
              {
                title: text,
                ...(workspaceState ? { workspaceState } : {}),
              },
            );
          } catch (error) {
            const rejection =
              error instanceof Error ? error : new Error(String(error));
            publishCommandError(rejection, sourceScope);
            return {
              createdThreadId,
              error: rejection,
              kind: "definitive-rejection",
              sourceScope,
            };
          }
          createdThreadId = createdThread.id;
          queryClient.setQueryData(
            queryKeys.chatThread(sourceScope.apiUrl, createdThread.id),
            createdThread,
          );
          upsertProjectThread(queryClient, sourceScope, createdThread);
          queryClient.setQueryData(
            queryKeys.threadMessages(sourceScope.apiUrl, createdThread.id),
            [],
          );
          refreshProjectThreads(sourceScope);
          if (sameScope(routeScopeRef.current, sourceScope)) {
            void navigation.selectCreatedChatThread(
              sourceScope.projectId,
              createdThread.id,
            );
          }
          commandScope = {
            ...sourceScope,
            threadId: createdThread.id,
          };
        }

        try {
          await startChatRunForApi(
            commandScope.apiUrl,
            commandScope.threadId,
            text,
            context,
            humanMessage.id,
          );
          void queryClient.invalidateQueries({
            exact: true,
            queryKey: queryKeys.threadMessages(
              commandScope.apiUrl,
              commandScope.threadId,
            ),
          });
          refreshProjectThreads(commandScope);
          return {
            createdThreadId,
            error: null,
            kind: "admitted",
            sourceScope,
          };
        } catch (error) {
          const commandError =
            error instanceof Error ? error : new Error(String(error));
          if (isDefinitivePreAdmissionRejection(commandError)) {
            publishCommandError(commandError, sourceScope, createdThreadId);
            return {
              createdThreadId,
              error: commandError,
              kind: "definitive-rejection",
              sourceScope,
            };
          }
          const admitted = await reconcileAmbiguousSubmit(
            commandScope,
            humanMessage.id,
          );
          if (admitted) {
            refreshProjectThreads(commandScope);
            return {
              createdThreadId,
              error: null,
              kind: "admitted",
              sourceScope,
            };
          }
          publishCommandError(commandError, sourceScope, createdThreadId);
          return {
            createdThreadId,
            error: commandError,
            kind: "ambiguous",
            sourceScope,
          };
        }
      } finally {
        finishCommand();
      }
    },
    [
      beginCommand,
      captureWorkspaceHandoffRef,
      finishCommand,
      navigation,
      publishCommandError,
      queryClient,
      reconcileAmbiguousSubmit,
      refreshProjectThreads,
      routeScopeRef,
    ],
  );

  const edit = useCallback<ChatActions["edit"]>(
    async (humanMessageId, message, context, options = {}) => {
      const scope = { ...routeScopeRef.current };
      if (!scope.threadId || isBusy || !beginCommand()) return false;
      const selectionMutation = options.selectionMutation ?? {
        kind: "preserve",
      };
      try {
        await editChatMessageForApi(
          scope.apiUrl,
          scope.threadId,
          humanMessageId,
          message.trim(),
          context,
          undefined,
          selectionMutation,
        );
        return true;
      } catch (error) {
        const commandError =
          error instanceof Error ? error : new Error(String(error));
        publishCommandError(commandError, scope);
        return false;
      } finally {
        finishCommand();
      }
    },
    [beginCommand, finishCommand, isBusy, publishCommandError, routeScopeRef],
  );

  const regenerate = useCallback<ChatActions["regenerate"]>(
    async (target, settings) => {
      const scope = { ...routeScopeRef.current };
      const tail = chatMessageTail(canonicalMessages);
      const targetMatchesCanonical =
        tail.human?.id === target.humanMessageId &&
        (target.expectedAssistantMessageId === null
          ? !tail.assistant
          : tail.assistant?.id === target.expectedAssistantMessageId);
      if (
        !scope.threadId ||
        isBusy ||
        regeneration.availability !== "eligible" ||
        regeneration.target.humanMessageId !== target.humanMessageId ||
        regeneration.target.expectedAssistantMessageId !==
          target.expectedAssistantMessageId ||
        !targetMatchesCanonical ||
        !beginCommand()
      ) {
        return false;
      }
      try {
        await regenerateChatResponseForApi(
          scope.apiUrl,
          scope.threadId,
          target.humanMessageId,
          target.expectedAssistantMessageId,
          settings,
        );
        return true;
      } catch (error) {
        const commandError =
          error instanceof Error ? error : new Error(String(error));
        publishCommandError(commandError, scope);
        return false;
      } finally {
        finishCommand();
      }
    },
    [
      beginCommand,
      canonicalMessages,
      finishCommand,
      isBusy,
      publishCommandError,
      regeneration,
      routeScopeRef,
    ],
  );

  const fork = useCallback<ChatActions["fork"]>(
    async (assistantMessageId) => {
      const scope = { ...routeScopeRef.current };
      const canonicalAssistant = canonicalMessages.some(
        (message) =>
          message.role === "assistant" && message.id === assistantMessageId,
      );
      if (!scope.threadId || isBusy || !canonicalAssistant || !beginCommand()) {
        return false;
      }
      try {
        const forkedThread = await forkChatThreadAtMessageForApi(
          scope.apiUrl,
          scope.threadId,
          assistantMessageId,
        );
        queryClient.setQueryData(
          queryKeys.chatThread(scope.apiUrl, forkedThread.id),
          forkedThread,
        );
        upsertProjectThread(queryClient, scope, forkedThread);
        refreshProjectThreads(scope);
        if (sameScope(routeScopeRef.current, scope)) {
          await navigation.selectCreatedChatThread(
            scope.projectId,
            forkedThread.id,
          );
        }
        return true;
      } catch (error) {
        const commandError =
          error instanceof Error ? error : new Error(String(error));
        publishCommandError(commandError, scope);
        return false;
      } finally {
        finishCommand();
      }
    },
    [
      beginCommand,
      canonicalMessages,
      finishCommand,
      isBusy,
      navigation,
      publishCommandError,
      queryClient,
      refreshProjectThreads,
      routeScopeRef,
    ],
  );

  const stop = useCallback<ChatActions["stop"]>(async () => {
    const scope = { ...routeScopeRef.current };
    if (!scope.threadId || !isRunning || stopRequestIsCurrent) return false;
    const request = { apiUrl: scope.apiUrl, threadId: scope.threadId };
    setStopRequest(request);
    setScopedCommandError(null);
    try {
      await stopCurrentChatRunForApi(scope.apiUrl, scope.threadId);
      return true;
    } catch (error) {
      const commandError =
        error instanceof Error ? error : new Error(String(error));
      publishCommandError(commandError, scope);
      if (isDefinitivePreAdmissionRejection(commandError)) {
        setStopRequest((current) => (current === request ? null : current));
      }
      return false;
    }
  }, [isRunning, publishCommandError, routeScopeRef, stopRequestIsCurrent]);

  return {
    canStop: isRunning && !stopRequestIsCurrent,
    canonicalMessages,
    commandError:
      visibleCommandError ?? (threadId ? (messagesQuery.error ?? null) : null),
    connectionError: liveProjection.connectionError,
    edit,
    fork,
    generationError: live?.error ?? null,
    hasLiveSnapshot: liveProjection.hasSnapshot,
    isBusy,
    isRunning,
    isStopping,
    liveAssistant: live?.assistant ?? null,
    regenerate,
    regeneration,
    stop,
    submit,
  };
}

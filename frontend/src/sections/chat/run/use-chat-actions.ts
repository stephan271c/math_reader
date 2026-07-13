"use client";

import { useCallback, useRef, useState } from "react";
import { useQueryClient } from "@tanstack/react-query";

import { useLatestRef } from "@/hooks/use-latest-ref";
import { useThreadMessages } from "@/hooks/use-server-state";
import {
  editChatMessageForApi,
  ensureProjectChatThreadForApi,
  forkChatThreadAtMessageForApi,
  listChatThreadMessagesForApi,
  regenerateChatResponseForApi,
  startChatRunForApi,
  stopCurrentChatRunForApi,
  type ChatEditSelectionMutation,
} from "@/lib/chat-api";
import { toDestructiveChatCommandError } from "@/lib/chat-command-errors";
import type { AgentSettingsInput, ChatRunContext } from "@/lib/chat-scope";
import type { Message } from "@/lib/chat-types";
import { logApiError } from "@/lib/frontend-logger";
import { queryKeys } from "@/lib/query-keys";
import {
  invalidateProjectThreads,
  upsertProjectThread,
} from "@/lib/thread-list-cache";
import type { ThreadWorkspacePayload } from "@/lib/thread-workspace-state";
import { chatMessageTail } from "@/sections/chat/messages/chat-message-transforms";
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

export type SubmitOutcome = Readonly<{
  createdThreadId: string | null;
  error: Error | null;
  kind: "admitted" | "ambiguous" | "definitive-rejection";
  sourceScope: ChatRouteScope;
}>;

export type ChatSubmissionIntent = Readonly<{
  context: ChatRunContext;
  humanMessageId: string;
  initialWorkspaceState?: ThreadWorkspacePayload;
  text: string;
  threadId: string;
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
  isBackgroundGeneration: boolean;
  isBusy: boolean;
  isRunning: boolean;
  isStopPending: boolean;
  liveAssistant: Message | null;
  regenerate: (
    target: RegenerateResponseTarget,
    settings: AgentSettingsInput,
  ) => Promise<boolean>;
  regeneration: ThreadRegenerationState;
  stop: () => Promise<boolean>;
  submit: (intent: ChatSubmissionIntent) => Promise<SubmitOutcome>;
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

type PendingCommand = Readonly<{
  createdThreadId: string | null;
  requestId: symbol;
  sourceScope: ChatRouteScope;
}>;

function sameScope(left: ChatRouteScope, right: ChatRouteScope): boolean {
  return (
    left.apiUrl === right.apiUrl &&
    left.projectId === right.projectId &&
    left.threadId === right.threadId
  );
}

function scopeOwnsOutcome(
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

function requireSubmissionIntent(intent: ChatSubmissionIntent): string {
  const text = intent.text.trim();
  if (!text || !intent.humanMessageId || !intent.threadId) {
    throw new Error("Cannot submit an empty chat message.");
  }
  return text;
}

export function useChatActions({
  apiUrl,
  projectId,
  threadId,
}: UseChatActionsOptions): ChatActions {
  const queryClient = useQueryClient();
  const navigation = useWorkspaceNavigation();
  const routeScope: ChatRouteScope = { apiUrl, projectId, threadId };
  const routeScopeRef = useLatestRef(routeScope);
  const pendingCommandRef = useRef<PendingCommand | null>(null);
  const [pendingCommand, setPendingCommand] = useState<PendingCommand | null>(
    null,
  );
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
  const pendingCommandIsCurrent = Boolean(
    pendingCommand &&
    scopeOwnsOutcome(
      routeScope,
      pendingCommand.sourceScope,
      pendingCommand.createdThreadId,
    ),
  );
  const isBusy = Boolean(
    pendingCommandIsCurrent || stopRequestIsCurrent || isRunning,
  );
  const regeneration = live?.regeneration ?? UNAVAILABLE_REGENERATION;
  const visibleCommandError =
    scopedCommandError && sameScope(scopedCommandError.scope, routeScope)
      ? scopedCommandError.error
      : null;

  const beginCommand = useCallback(
    (sourceScope: ChatRouteScope): PendingCommand | null => {
      const current = pendingCommandRef.current;
      if (
        current &&
        scopeOwnsOutcome(
          sourceScope,
          current.sourceScope,
          current.createdThreadId,
        )
      ) {
        return null;
      }
      const request: PendingCommand = {
        createdThreadId: null,
        requestId: Symbol("chat-command"),
        sourceScope,
      };
      pendingCommandRef.current = request;
      setPendingCommand(request);
      setScopedCommandError(null);
      return request;
    },
    [],
  );

  const markCommandThreadCreated = useCallback(
    (request: PendingCommand, createdThreadId: string) => {
      if (pendingCommandRef.current?.requestId !== request.requestId) return;
      const updated = { ...request, createdThreadId };
      pendingCommandRef.current = updated;
      setPendingCommand(updated);
    },
    [],
  );

  const finishCommand = useCallback((request: PendingCommand) => {
    if (pendingCommandRef.current?.requestId !== request.requestId) return;
    pendingCommandRef.current = null;
    setPendingCommand((current) =>
      current?.requestId === request.requestId ? null : current,
    );
  }, []);

  const publishCommandError = useCallback(
    (
      error: Error,
      sourceScope: ChatRouteScope,
      createdThreadId: string | null = null,
    ) => {
      logApiError("Chat command failed", error);
      if (
        scopeOwnsOutcome(routeScopeRef.current, sourceScope, createdThreadId)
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
    async (intent) => {
      const sourceScope = { ...routeScopeRef.current };
      let createdThreadId: string | null = null;
      let text: string;
      try {
        text = requireSubmissionIntent(intent);
        if (
          sourceScope.threadId !== null &&
          sourceScope.threadId !== intent.threadId
        ) {
          throw new Error("Chat submission intent does not match its route.");
        }
      } catch (error) {
        return {
          createdThreadId,
          error: error instanceof Error ? error : new Error(String(error)),
          kind: "definitive-rejection",
          sourceScope,
        };
      }
      const command = sourceScope.projectId ? beginCommand(sourceScope) : null;
      if (!command) {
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
          try {
            const createdThread = await ensureProjectChatThreadForApi(
              sourceScope.apiUrl,
              sourceScope.projectId,
              intent.threadId,
              {
                title: text,
                ...(intent.initialWorkspaceState
                  ? { workspaceState: intent.initialWorkspaceState }
                  : {}),
              },
            );
            createdThreadId = createdThread.id;
            markCommandThreadCreated(command, createdThreadId);
            queryClient.setQueryData(
              queryKeys.chatThread(sourceScope.apiUrl, createdThread.id),
              createdThread,
            );
            upsertProjectThread(queryClient, sourceScope, createdThread);
            void queryClient.invalidateQueries({
              exact: true,
              queryKey: queryKeys.threadMessages(
                sourceScope.apiUrl,
                createdThread.id,
              ),
              refetchType: "all",
            });
            refreshProjectThreads(sourceScope);
            if (sameScope(routeScopeRef.current, sourceScope)) {
              void navigation.selectCreatedChatThread(
                sourceScope.projectId,
                createdThread.id,
              );
            }
          } catch (error) {
            const rejection =
              error instanceof Error ? error : new Error(String(error));
            publishCommandError(rejection, sourceScope);
            return {
              createdThreadId,
              error: rejection,
              kind: isDefinitivePreAdmissionRejection(rejection)
                ? "definitive-rejection"
                : "ambiguous",
              sourceScope,
            };
          }
          commandScope = {
            ...sourceScope,
            threadId: intent.threadId,
          };
        }

        try {
          await startChatRunForApi(
            commandScope.apiUrl,
            commandScope.threadId,
            text,
            intent.context,
            intent.humanMessageId,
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
            intent.humanMessageId,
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
        finishCommand(command);
      }
    },
    [
      beginCommand,
      finishCommand,
      markCommandThreadCreated,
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
      if (!scope.threadId || isBusy) return false;
      const command = beginCommand(scope);
      if (!command) return false;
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
        finishCommand(command);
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
        !targetMatchesCanonical
      ) {
        return false;
      }
      const command = beginCommand(scope);
      if (!command) return false;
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
        finishCommand(command);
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
      if (!scope.threadId || isBusy || !canonicalAssistant) {
        return false;
      }
      const command = beginCommand(scope);
      if (!command) return false;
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
        const commandError = toDestructiveChatCommandError(
          error,
          "forking this conversation",
        );
        publishCommandError(commandError, scope);
        return false;
      } finally {
        finishCommand(command);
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
      return false;
    } finally {
      setStopRequest((current) => (current === request ? null : current));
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
    isBusy,
    isBackgroundGeneration: live?.backgroundGeneration ?? false,
    isRunning,
    isStopPending: stopRequestIsCurrent,
    liveAssistant: live?.assistant ?? null,
    regenerate,
    regeneration,
    stop,
    submit,
  };
}

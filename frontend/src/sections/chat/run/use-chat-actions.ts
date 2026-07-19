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
  type ChatEditSelectionsMutation,
} from "@/lib/api/chat";
import { toDestructiveChatCommandError } from "@/lib/chat/command-errors";
import type { AgentSettingsInput, ChatRunContext } from "@/lib/chat/scope";
import type { ChatThread, Message } from "@/lib/chat/types";
import { logApiError } from "@/lib/frontend-logger";
import { queryKeys } from "@/lib/query-keys";
import {
  chatSubmissionCommandScope,
  chatSubmissionSourceScope,
  sameVisibleWorkspaceScope,
  visibleWorkspaceScopeBelongsToCommand,
  type ChatSubmissionTarget,
  type VisibleWorkspaceScope,
} from "@/lib/workspace/visible-scope";
import {
  invalidateProjectThreads,
  upsertProjectThread,
} from "@/lib/chat/threads/list-cache";
import {
  type ThreadWorkspaceCapture,
  type ThreadWorkspacePayload,
} from "@/lib/workspace/thread-state";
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

export type SubmitOutcome = Readonly<{
  createdThreadId: string | null;
  error: Error | null;
  kind: "admitted" | "ambiguous" | "definitive-rejection";
  sourceScope: VisibleWorkspaceScope;
}>;

export type ChatSubmissionIntent = Readonly<{
  context: ChatRunContext;
  humanMessageId: string;
  target: ChatSubmissionTarget;
  text: string;
  workspaceCapture: ThreadWorkspaceCapture | null;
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
    workspaceCapture: ThreadWorkspaceCapture | null,
    options?: { selectionsMutation?: ChatEditSelectionsMutation },
  ) => Promise<boolean>;
  fork: (
    assistantMessageId: string,
    workspaceCapture: ThreadWorkspaceCapture | null,
  ) => Promise<boolean>;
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
  scope: VisibleWorkspaceScope;
}>;

type StopRequest = Readonly<{
  apiUrl: string;
  threadId: string;
}>;

type PendingCommand = Readonly<{
  createdThreadId: string | null;
  requestId: symbol;
  sourceScope: VisibleWorkspaceScope;
}>;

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
  const sourceScope = chatSubmissionSourceScope(intent.target);
  const commandScope = chatSubmissionCommandScope(intent.target);
  if (!text) {
    throw new Error("Cannot submit an empty chat message.");
  }
  if (!sourceScope.projectId.trim()) {
    throw new Error("Cannot submit a chat message without a project.");
  }
  if (!intent.humanMessageId.trim() || !commandScope.threadId.trim()) {
    throw new Error("Cannot submit a chat message with a blank identity.");
  }
  return text;
}

function requireWorkspaceCapture(
  capture: ThreadWorkspaceCapture | null,
  scope: VisibleWorkspaceScope,
): ThreadWorkspacePayload {
  if (!capture) {
    throw new Error(
      "The current PDF workspace is not ready. Your chat command was not sent.",
    );
  }
  if (!sameVisibleWorkspaceScope(capture.scope, scope)) {
    throw new Error(
      "The visible PDF workspace changed before the chat command could be sent.",
    );
  }
  return capture.payload;
}

export function useChatActions({
  apiUrl,
  projectId,
  threadId,
}: UseChatActionsOptions): ChatActions {
  const queryClient = useQueryClient();
  const navigation = useWorkspaceNavigation();
  const routeScope: VisibleWorkspaceScope = { apiUrl, projectId, threadId };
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
    visibleWorkspaceScopeBelongsToCommand(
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
    scopedCommandError &&
    sameVisibleWorkspaceScope(scopedCommandError.scope, routeScope)
      ? scopedCommandError.error
      : null;

  const beginCommand = useCallback(
    (sourceScope: VisibleWorkspaceScope): PendingCommand | null => {
      const current = pendingCommandRef.current;
      if (
        current &&
        visibleWorkspaceScopeBelongsToCommand(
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
      sourceScope: VisibleWorkspaceScope,
      createdThreadId: string | null = null,
    ) => {
      logApiError("Chat command failed", error);
      if (
        visibleWorkspaceScopeBelongsToCommand(
          routeScopeRef.current,
          sourceScope,
          createdThreadId,
        )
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
    (scope: Pick<VisibleWorkspaceScope, "apiUrl" | "projectId">) => {
      try {
        void invalidateProjectThreads(queryClient, scope).catch((error) => {
          logApiError("Failed to refresh chat threads", error);
        });
      } catch (error) {
        logApiError("Failed to refresh chat threads", error);
      }
    },
    [queryClient],
  );

  const refreshAcceptedThreadWorkspaceQueries = useCallback(
    (scope: VisibleWorkspaceScope & { threadId: string }) => {
      try {
        void queryClient
          .invalidateQueries({
            exact: true,
            queryKey: queryKeys.chatThread(scope.apiUrl, scope.threadId),
          })
          .catch((error) => {
            logApiError("Failed to refresh accepted chat workspace", error);
          });
      } catch (error) {
        logApiError("Failed to refresh accepted chat workspace", error);
      }
      refreshProjectThreads(scope);
    },
    [queryClient, refreshProjectThreads],
  );

  const publishCreatedThread = useCallback(
    (scope: VisibleWorkspaceScope, thread: ChatThread) => {
      try {
        queryClient.setQueryData(
          queryKeys.chatThread(scope.apiUrl, thread.id),
          thread,
        );
        upsertProjectThread(queryClient, scope, thread);
      } catch (error) {
        logApiError("Failed to publish created chat thread", error);
      }
    },
    [queryClient],
  );

  const invalidateThreadMessages = useCallback(
    (scope: VisibleWorkspaceScope & { threadId: string }) => {
      try {
        void queryClient
          .invalidateQueries({
            exact: true,
            queryKey: queryKeys.threadMessages(scope.apiUrl, scope.threadId),
          })
          .catch((error) => {
            logApiError("Failed to refresh chat messages", error);
          });
      } catch (error) {
        logApiError("Failed to refresh chat messages", error);
      }
    },
    [queryClient],
  );

  const reconcileAmbiguousSubmit = useCallback(
    async (
      scope: VisibleWorkspaceScope & { threadId: string },
      humanMessageId: string,
    ): Promise<boolean> => {
      try {
        const canonical = await listChatThreadMessagesForApi(
          scope.apiUrl,
          scope.threadId,
          { cache: "no-store" },
        );
        const admitted = canonical.some(
          (message) => message.role === "user" && message.id === humanMessageId,
        );
        try {
          queryClient.setQueryData(
            queryKeys.threadMessages(scope.apiUrl, scope.threadId),
            canonical,
          );
          if (admitted) {
            void queryClient
              .invalidateQueries({
                queryKey: queryKeys.documentChatAnchorsRoot(scope.apiUrl),
              })
              .catch((error) => {
                logApiError("Failed to refresh chat selection anchors", error);
              });
          }
        } catch (error) {
          logApiError("Failed to publish reconciled chat admission", error);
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
      const target = intent.target;
      const sourceScope = chatSubmissionSourceScope(target);
      const commandScope = chatSubmissionCommandScope(target);
      let createdThreadId: string | null = null;
      let text: string;
      let workspaceState: ThreadWorkspacePayload;
      try {
        text = requireSubmissionIntent(intent);
        if (!sameVisibleWorkspaceScope(routeScopeRef.current, sourceScope)) {
          throw new Error(
            "The visible chat route changed before the command could be sent.",
          );
        }
        workspaceState = requireWorkspaceCapture(
          intent.workspaceCapture,
          sourceScope,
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
      const command = beginCommand(sourceScope);
      if (!command) {
        return {
          createdThreadId,
          error: new Error("Another chat command is already pending."),
          kind: "definitive-rejection",
          sourceScope,
        };
      }

      try {
        switch (target.kind) {
          case "existing-thread":
            break;
          case "new-thread": {
            let createdThread: ChatThread;
            try {
              createdThread = await ensureProjectChatThreadForApi(
                target.sourceScope.apiUrl,
                target.sourceScope.projectId,
                target.newThreadId,
                {
                  title: text,
                  workspaceState,
                },
              );
              createdThreadId = createdThread.id;
              markCommandThreadCreated(command, createdThreadId);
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
            publishCreatedThread(sourceScope, createdThread);
            invalidateThreadMessages({
              ...sourceScope,
              threadId: createdThread.id,
            });
            refreshProjectThreads(sourceScope);
            if (sameVisibleWorkspaceScope(routeScopeRef.current, sourceScope)) {
              void navigation
                .selectCreatedChatThread(
                  sourceScope.projectId,
                  createdThread.id,
                )
                .catch((error) => {
                  logApiError("Failed to select created chat thread", error);
                });
            }
            break;
          }
          default: {
            const unhandledTarget: never = target;
            throw new Error(
              `Unexpected chat submission target: ${String(unhandledTarget)}`,
            );
          }
        }

        try {
          await startChatRunForApi({
            apiUrl: commandScope.apiUrl,
            context: intent.context,
            humanMessageId: intent.humanMessageId,
            message: text,
            threadId: commandScope.threadId,
            workspaceState,
          });
          invalidateThreadMessages(commandScope);
          refreshAcceptedThreadWorkspaceQueries(commandScope);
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
            refreshAcceptedThreadWorkspaceQueries(commandScope);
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
      invalidateThreadMessages,
      publishCommandError,
      publishCreatedThread,
      reconcileAmbiguousSubmit,
      refreshAcceptedThreadWorkspaceQueries,
      refreshProjectThreads,
      routeScopeRef,
    ],
  );

  const edit = useCallback<ChatActions["edit"]>(
    async (
      humanMessageId,
      message,
      context,
      workspaceCapture,
      options = {},
    ) => {
      const scope = { ...routeScopeRef.current };
      if (!scope.threadId || isBusy) return false;
      let workspaceState: ThreadWorkspacePayload;
      try {
        workspaceState = requireWorkspaceCapture(workspaceCapture, scope);
      } catch (error) {
        publishCommandError(
          error instanceof Error ? error : new Error(String(error)),
          scope,
        );
        return false;
      }
      const command = beginCommand(scope);
      if (!command) return false;
      const selectionsMutation = options.selectionsMutation ?? {
        kind: "preserve",
      };
      try {
        await editChatMessageForApi({
          apiUrl: scope.apiUrl,
          context,
          humanMessageId,
          message: message.trim(),
          selectionsMutation,
          threadId: scope.threadId,
          workspaceState,
        });
        refreshAcceptedThreadWorkspaceQueries({
          ...scope,
          threadId: scope.threadId,
        });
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
      finishCommand,
      isBusy,
      publishCommandError,
      refreshAcceptedThreadWorkspaceQueries,
      routeScopeRef,
    ],
  );

  const regenerate = useCallback<ChatActions["regenerate"]>(
    async (target, settings) => {
      const scope = { ...routeScopeRef.current };
      if (
        !scope.threadId ||
        isBusy ||
        regeneration.availability !== "eligible" ||
        regeneration.target.humanMessageId !== target.humanMessageId ||
        regeneration.target.expectedAssistantMessageId !==
          target.expectedAssistantMessageId
      ) {
        return false;
      }
      const command = beginCommand(scope);
      if (!command) return false;
      try {
        await regenerateChatResponseForApi({
          apiUrl: scope.apiUrl,
          expectedAssistantMessageId: target.expectedAssistantMessageId,
          humanMessageId: target.humanMessageId,
          settings,
          threadId: scope.threadId,
        });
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
      finishCommand,
      isBusy,
      publishCommandError,
      regeneration,
      routeScopeRef,
    ],
  );

  const fork = useCallback<ChatActions["fork"]>(
    async (assistantMessageId, workspaceCapture) => {
      const scope = { ...routeScopeRef.current };
      const canonicalAssistant = canonicalMessages.some(
        (message) =>
          message.role === "assistant" && message.id === assistantMessageId,
      );
      if (!scope.threadId || isBusy || !canonicalAssistant) {
        return false;
      }
      let workspaceState: ThreadWorkspacePayload;
      try {
        workspaceState = requireWorkspaceCapture(workspaceCapture, scope);
      } catch (error) {
        publishCommandError(
          error instanceof Error ? error : new Error(String(error)),
          scope,
        );
        return false;
      }
      const command = beginCommand(scope);
      if (!command) return false;
      try {
        try {
          const forkedThread = await forkChatThreadAtMessageForApi(
            scope.apiUrl,
            scope.threadId,
            assistantMessageId,
            workspaceState,
          );
          publishCreatedThread(scope, forkedThread);
          refreshProjectThreads(scope);
          if (sameVisibleWorkspaceScope(routeScopeRef.current, scope)) {
            try {
              await navigation.selectCreatedChatThread(
                scope.projectId,
                forkedThread.id,
              );
            } catch (error) {
              logApiError("Failed to select forked chat thread", error);
            }
          }
          return true;
        } catch (error) {
          const commandError = toDestructiveChatCommandError(
            error,
            "forking this conversation",
          );
          publishCommandError(commandError, scope);
          return false;
        }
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
      publishCreatedThread,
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

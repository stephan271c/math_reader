"use client";

/* eslint-disable react-refresh/only-export-components -- this feature module intentionally colocates its provider with its context hooks. */

import {
  createContext,
  createElement,
  use,
  useEffect,
  useMemo,
  useRef,
  useState,
  useSyncExternalStore,
  type ReactNode,
  type RefObject,
} from "react";
import { useQueryClient } from "@tanstack/react-query";

import {
  createProjectChatThreadForApi,
  editChatMessage,
  forkChatThreadAtMessageForApi,
  listChatThreadMessagesForApi,
  rerunChatMessage,
  streamChatRun,
} from "@/lib/chat-api";
import { logApiError } from "@/lib/frontend-logger";
import { queryKeys } from "@/lib/query-keys";
import type { Message } from "@/lib/chat-types";
import {
  invalidateProjectThreads,
  upsertProjectThread,
} from "@/lib/thread-list-cache";
import type { NewThreadWorkspaceHandoff } from "@/lib/thread-workspace-state";
import {
  patchThreadMessages,
  setThreadMessages,
} from "@/sections/chat/messages/chat-message-cache";
import {
  createChatActionController,
  EMPTY_CHAT_ACTION_CONTROLLER_SNAPSHOT,
  type ChatActionController,
  type ChatActionControllerSnapshot,
} from "@/sections/chat/run/chat-action-controller";
import { useChatRunRegistryCommands } from "@/sections/chat/run/active-chat-run";
import type { ChatRunScope } from "@/sections/chat/run/chat-run-transport";

type CaptureWorkspaceHandoff = () => NewThreadWorkspaceHandoff | null;

export type ChatActionControllerContextValue = Readonly<{
  captureWorkspaceHandoffRef: RefObject<CaptureWorkspaceHandoff | null>;
  controller: ChatActionController;
}>;

const ChatActionControllerContext =
  createContext<ChatActionControllerContextValue | null>(null);

function getServerSnapshot(): ChatActionControllerSnapshot {
  return EMPTY_CHAT_ACTION_CONTROLLER_SNAPSHOT;
}

export function useCreateWorkspaceChatActionController({
  initialScope,
  requestThreadNavigation,
}: {
  initialScope: ChatRunScope;
  requestThreadNavigation: (
    sourceScope: ChatRunScope & { threadId: null },
    threadId: string,
  ) => void;
}): ChatActionControllerContextValue {
  const queryClient = useQueryClient();
  const registry = useChatRunRegistryCommands();
  const captureWorkspaceHandoffRef = useRef<CaptureWorkspaceHandoff | null>(
    null,
  );
  const [controller] = useState(() =>
    createChatActionController({
      initialScope,
      ports: {
        api: {
          createThread: (scope, input) =>
            createProjectChatThreadForApi(scope.apiUrl, scope.projectId, input),
          editMessage: (
            scope,
            messageId,
            text,
            context,
            signal,
            selectionMutation,
          ) =>
            editChatMessage(
              scope.apiUrl,
              scope.threadId,
              messageId,
              text,
              context,
              signal,
              selectionMutation,
            ),
          forkThread: (scope, assistantMessageId) =>
            forkChatThreadAtMessageForApi(
              scope.apiUrl,
              scope.threadId,
              assistantMessageId,
            ),
          listMessages: (scope, signal) =>
            listChatThreadMessagesForApi(scope.apiUrl, scope.threadId, {
              cache: "no-store",
              signal,
            }),
          rerunMessage: (scope, messageId, context, signal) =>
            rerunChatMessage(
              scope.apiUrl,
              scope.threadId,
              messageId,
              context,
              signal,
            ),
          submitMessage: (scope, text, context, messageId, signal) =>
            streamChatRun(
              scope.apiUrl,
              scope.threadId,
              text,
              context,
              messageId,
              signal,
            ),
        },
        cache: {
          cacheThread: (scope, thread) => {
            queryClient.setQueryData(
              queryKeys.chatThread(scope.apiUrl, thread.id),
              thread,
            );
            upsertProjectThread(queryClient, scope, thread);
          },
          cancelThreadMessages: (scope) => {
            void queryClient.cancelQueries({
              exact: true,
              queryKey: queryKeys.threadMessages(scope.apiUrl, scope.threadId),
            });
          },
          getThreadMessages: (scope) =>
            queryClient.getQueryData<Message[]>(
              queryKeys.threadMessages(scope.apiUrl, scope.threadId),
            ),
          invalidateAnchors: (apiUrl, documentId) => {
            void queryClient
              .invalidateQueries({
                queryKey: queryKeys.documentChatAnchors(apiUrl, documentId),
              })
              .catch((error) => {
                logApiError("Failed to refresh chat anchors", error);
              });
          },
          invalidateThreadMessages: (scope) => {
            void queryClient
              .invalidateQueries({
                exact: true,
                queryKey: queryKeys.threadMessages(
                  scope.apiUrl,
                  scope.threadId,
                ),
                refetchType: "none",
              })
              .catch((error) => {
                logApiError("Failed to invalidate chat messages", error);
              });
          },
          patchThreadMessages: (scope, update) => {
            patchThreadMessages(
              queryClient,
              scope.apiUrl,
              scope.threadId,
              update,
            );
          },
          refreshProjectThreads: (scope) => {
            void invalidateProjectThreads(queryClient, scope).catch((error) => {
              logApiError("Failed to refresh threads", error);
            });
          },
          seedCreatedThread: (scope, thread) => {
            queryClient.setQueryData(
              queryKeys.chatThread(scope.apiUrl, thread.id),
              thread,
            );
            upsertProjectThread(queryClient, scope, thread);
            setThreadMessages(queryClient, scope.apiUrl, thread.id, []);
          },
        },
        captureWorkspaceHandoff: () =>
          captureWorkspaceHandoffRef.current?.() ?? null,
        logError: logApiError,
        registry,
        requestThreadNavigation,
      },
    }),
  );
  const effectGenerationRef = useRef(0);

  useEffect(() => {
    const effectGeneration = ++effectGenerationRef.current;
    return () => {
      queueMicrotask(() => {
        // The later generation is intentionally read after Strict Mode can rerun the effect.
        // eslint-disable-next-line react-hooks/exhaustive-deps
        if (effectGenerationRef.current === effectGeneration) {
          controller.dispose();
        }
      });
    };
  }, [controller]);

  return useMemo(
    () => ({ captureWorkspaceHandoffRef, controller }),
    [controller],
  );
}

export function ChatActionControllerProvider({
  children,
  value,
}: {
  children?: ReactNode;
  value: ChatActionControllerContextValue;
}) {
  return createElement(
    ChatActionControllerContext.Provider,
    { value },
    children,
  );
}

function useChatActionControllerContext(): ChatActionControllerContextValue {
  const value = use(ChatActionControllerContext);
  if (!value) {
    throw new Error(
      "Chat action controller hooks must be used within a ChatActionControllerProvider",
    );
  }
  return value;
}

export function useChatActionController(): ChatActionController {
  return useChatActionControllerContext().controller;
}

export function useChatActionControllerSnapshot(): ChatActionControllerSnapshot {
  const controller = useChatActionController();
  return useSyncExternalStore(
    controller.subscribe,
    controller.getSnapshot,
    getServerSnapshot,
  );
}

export function useWorkspaceHandoffCaptureRef(): RefObject<CaptureWorkspaceHandoff | null> {
  return useChatActionControllerContext().captureWorkspaceHandoffRef;
}

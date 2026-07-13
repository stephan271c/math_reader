"use client";

import { useEffect, useRef, useState } from "react";
import { useQueryClient } from "@tanstack/react-query";

import {
  connectChatThreadEventsForApi,
  toLiveAssistantMessage,
} from "@/lib/chat-api";
import type { ChatThreadRunSnapshotRead } from "@/lib/api-client/types.gen";
import type { AssistantChatMessage } from "@/lib/chat-types";
import { logApiError } from "@/lib/frontend-logger";
import { queryKeys } from "@/lib/query-keys";
import { invalidateProjectThreads } from "@/lib/thread-list-cache";

const RECONNECT_DELAY_MS = 500;

export type RegenerateResponseTarget = Readonly<{
  humanMessageId: string;
  expectedAssistantMessageId: string | null;
}>;

export type ThreadRegenerationState =
  | Readonly<{
      availability: "eligible";
      target: RegenerateResponseTarget;
    }>
  | Readonly<{ availability: "ineligible" }>
  | Readonly<{ availability: "unavailable" }>;

export type ThreadLiveState = Readonly<{
  activity: "quiescent" | "running";
  assistant: AssistantChatMessage | null;
  error: string | null;
  regeneration: ThreadRegenerationState;
}>;

type ConnectionProjection = Readonly<{
  connectionError: Error | null;
  connectionKey: string;
  hasSnapshot: boolean;
  live: ThreadLiveState | null;
}>;

export type ThreadLiveProjection = Readonly<{
  connectionError: Error | null;
  hasSnapshot: boolean;
  live: ThreadLiveState | null;
}>;

function connectionKey(apiUrl: string, threadId: string): string {
  return `${apiUrl}\u0000${threadId}`;
}

function regenerationState(
  snapshot: ChatThreadRunSnapshotRead,
): ThreadRegenerationState {
  const regeneration = snapshot.regeneration;
  if (regeneration.availability === "eligible") {
    return {
      availability: "eligible",
      target: {
        humanMessageId: regeneration.target.humanMessageId,
        expectedAssistantMessageId:
          regeneration.target.expectedAssistantMessageId ?? null,
      },
    };
  }
  return { availability: regeneration.availability };
}

function projectSnapshot(snapshot: ChatThreadRunSnapshotRead): ThreadLiveState {
  return {
    activity: snapshot.status === "running" ? "running" : "quiescent",
    assistant:
      snapshot.status === "running" && snapshot.assistant
        ? toLiveAssistantMessage(snapshot.assistant)
        : null,
    error: snapshot.error ?? null,
    regeneration: regenerationState(snapshot),
  };
}

function waitForReconnect(signal: AbortSignal): Promise<void> {
  return new Promise((resolve) => {
    if (signal.aborted) {
      resolve();
      return;
    }
    const timeout = window.setTimeout(resolve, RECONNECT_DELAY_MS);
    signal.addEventListener(
      "abort",
      () => {
        window.clearTimeout(timeout);
        resolve();
      },
      { once: true },
    );
  });
}

function isAbortError(error: unknown): boolean {
  return (
    typeof error === "object" &&
    error !== null &&
    "name" in error &&
    error.name === "AbortError"
  );
}

export function useThreadLiveState({
  apiUrl,
  projectId,
  threadId,
}: {
  apiUrl: string;
  projectId: string;
  threadId: string | null;
}): ThreadLiveProjection {
  const queryClient = useQueryClient();
  const generationRef = useRef(0);
  const key = threadId ? connectionKey(apiUrl, threadId) : "";
  const [projection, setProjection] = useState<ConnectionProjection>({
    connectionError: null,
    connectionKey: key,
    hasSnapshot: false,
    live: null,
  });

  useEffect(() => {
    const generation = ++generationRef.current;
    const controller = new AbortController();
    if (!threadId) {
      return () => controller.abort();
    }

    const current = () =>
      generationRef.current === generation && !controller.signal.aborted;
    const publishConnectionError = (error: Error) => {
      if (!current()) return;
      setProjection((state) =>
        state.connectionKey === key
          ? { ...state, connectionError: error }
          : {
              connectionError: error,
              connectionKey: key,
              hasSnapshot: false,
              live: null,
            },
      );
    };

    void (async () => {
      while (current()) {
        let receivedInitialSnapshot = false;
        try {
          const connection = await connectChatThreadEventsForApi(
            apiUrl,
            threadId,
            controller.signal,
            publishConnectionError,
          );
          for await (const event of connection.events) {
            if (!current()) return;
            if (event.snapshot.threadId !== threadId) {
              continue;
            }
            if (
              !receivedInitialSnapshot &&
              event.type !== "thread.run.snapshot"
            ) {
              throw new Error(
                "Chat live updates did not begin with a snapshot.",
              );
            }
            receivedInitialSnapshot = true;
            setProjection({
              connectionError: null,
              connectionKey: key,
              hasSnapshot: true,
              live: projectSnapshot(event.snapshot),
            });
            if (event.type === "thread.messages.changed") {
              void queryClient.invalidateQueries({
                exact: true,
                queryKey: queryKeys.threadMessages(apiUrl, threadId),
              });
              void queryClient.invalidateQueries({
                queryKey: queryKeys.documentChatAnchorsRoot(apiUrl),
              });
              if (projectId) {
                void invalidateProjectThreads(queryClient, {
                  apiUrl,
                  projectId,
                }).catch((error) => {
                  logApiError("Failed to refresh chat threads", error);
                });
              }
            }
          }
          if (current() && !receivedInitialSnapshot) {
            throw new Error(
              "Chat live updates ended before the initial snapshot.",
            );
          }
        } catch (error) {
          if (current() && !isAbortError(error)) {
            const connectionError =
              error instanceof Error
                ? error
                : new Error("Chat live updates disconnected.");
            publishConnectionError(connectionError);
          }
        }
        await waitForReconnect(controller.signal);
      }
    })();

    return () => controller.abort();
  }, [apiUrl, key, projectId, queryClient, threadId]);

  return projection.connectionKey === key
    ? {
        connectionError: projection.connectionError,
        hasSnapshot: projection.hasSnapshot,
        live: projection.live,
      }
    : { connectionError: null, hasSnapshot: false, live: null };
}

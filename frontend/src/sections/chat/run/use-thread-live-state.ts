"use client";

import { useEffect, useState } from "react";
import { useQueryClient } from "@tanstack/react-query";

import { connectChatThreadEventsForApi } from "@/lib/api/chat";
import type {
  ChatThreadRunIdleEventRead,
  ChatThreadRunStatusEventRead,
} from "@/lib/api-client/types.gen";
import type { AssistantChatMessage } from "@/lib/chat/types";
import { logApiError } from "@/lib/frontend-logger";
import { queryKeys } from "@/lib/query-keys";
import { invalidateProjectThreads } from "@/lib/chat/threads/list-cache";
import {
  applyEphemeralChunk,
  createEphemeralAssistant,
} from "./thread-live-assistant";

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
  activity: "idle" | "running";
  assistant: AssistantChatMessage | null;
  backgroundGeneration: boolean;
  error: string | null;
  regeneration: ThreadRegenerationState;
}>;

type ConnectionProjection = Readonly<{
  connectionError: Error | null;
  connectionKey: string;
  live: ThreadLiveState | null;
}>;

export type ThreadLiveProjection = Readonly<{
  connectionError: Error | null;
  live: ThreadLiveState | null;
}>;

function connectionKey(apiUrl: string, threadId: string): string {
  return `${apiUrl}\u0000${threadId}`;
}

function regenerationState(
  regeneration: ChatThreadRunStatusEventRead["regeneration"],
): ThreadRegenerationState {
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

function projectStatus(status: ChatThreadRunStatusEventRead): ThreadLiveState {
  return {
    activity: status.activity,
    assistant: null,
    backgroundGeneration: status.activity === "running",
    error: status.error ?? null,
    regeneration: regenerationState(status.regeneration),
  };
}

function projectIdle(event: ChatThreadRunIdleEventRead): ThreadLiveState {
  return {
    activity: "idle",
    assistant: null,
    backgroundGeneration: false,
    error: event.error ?? null,
    regeneration: regenerationState(event.regeneration),
  };
}

function waitForReconnect(signal: AbortSignal): Promise<void> {
  return new Promise((resolve) => {
    if (signal.aborted) {
      resolve();
      return;
    }

    let completed = false;
    let timeout: number | null = null;
    const complete = () => {
      if (completed) return;
      completed = true;
      if (timeout !== null) {
        window.clearTimeout(timeout);
        timeout = null;
      }
      signal.removeEventListener("abort", complete);
      resolve();
    };

    timeout = window.setTimeout(complete, RECONNECT_DELAY_MS);
    signal.addEventListener("abort", complete, { once: true });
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
  const key = threadId ? connectionKey(apiUrl, threadId) : "";
  const [projection, setProjection] = useState<ConnectionProjection>({
    connectionError: null,
    connectionKey: key,
    live: null,
  });

  useEffect(() => {
    const controller = new AbortController();
    const dispose = () => {
      controller.abort();
      setProjection((state) =>
        state.connectionKey === key
          ? {
              connectionError: null,
              connectionKey: key,
              live: null,
            }
          : state,
      );
    };
    if (!threadId) {
      return dispose;
    }

    const current = () => !controller.signal.aborted;
    const refreshCanonicalMessages = async () => {
      const filters = {
        exact: true,
        queryKey: queryKeys.threadMessages(apiUrl, threadId),
      };
      await queryClient.cancelQueries(filters);
      if (!current()) return;
      void queryClient.invalidateQueries({
        ...filters,
        refetchType: "all",
      });
    };
    const publishConnectionError = (error: Error) => {
      if (!current()) return;
      setProjection((state) =>
        state.connectionKey === key
          ? {
              ...state,
              connectionError: error,
              live:
                state.live?.activity === "running"
                  ? {
                      ...state.live,
                      assistant: null,
                      backgroundGeneration: true,
                    }
                  : state.live,
            }
          : {
              connectionError: error,
              connectionKey: key,
              live: null,
            },
      );
    };

    void (async () => {
      while (current()) {
        // Every connection starts from backend status, not a partial-output
        // replay. If that status is already running, keep only the background
        // indicator and ignore later suffix chunks for the pre-existing run.
        let receivedInitialStatus = false;
        let initialActiveRunId: string | null = null;
        let currentRunId: string | null = null;
        let observedRunId: string | null = null;
        try {
          const connection = await connectChatThreadEventsForApi(
            apiUrl,
            threadId,
            controller.signal,
            publishConnectionError,
          );
          for await (const event of connection.events) {
            if (!current()) return;
            if (event.threadId !== threadId) {
              continue;
            }
            if (!receivedInitialStatus && event.type !== "thread.run.status") {
              throw new Error(
                "Chat live updates did not begin with current run status.",
              );
            }
            if (event.type === "thread.run.status") {
              if (receivedInitialStatus) {
                throw new Error(
                  "Chat live updates repeated initial run status.",
                );
              }
              receivedInitialStatus = true;
              initialActiveRunId = event.activeRunId ?? null;
              currentRunId = initialActiveRunId;
              setProjection({
                connectionError: null,
                connectionKey: key,
                live: projectStatus(event),
              });
              await refreshCanonicalMessages();
              continue;
            }
            if (event.type === "thread.run.started") {
              currentRunId = event.runId;
              if (event.runId === initialActiveRunId) continue;
              observedRunId = event.runId;
              setProjection({
                connectionError: null,
                connectionKey: key,
                live: {
                  activity: "running",
                  assistant: createEphemeralAssistant(event.assistantId),
                  backgroundGeneration: false,
                  error: null,
                  regeneration: { availability: "unavailable" },
                },
              });
              continue;
            }
            if (event.type === "thread.run.chunk") {
              if (event.runId !== observedRunId) continue;
              setProjection((state) => {
                const assistant = state.live?.assistant;
                return !assistant
                  ? state
                  : {
                      ...state,
                      live: {
                        ...state.live,
                        assistant: applyEphemeralChunk(assistant, event.chunk),
                      },
                    };
              });
              continue;
            }
            if (event.type === "thread.messages.changed") {
              if (!event.runId || event.runId === observedRunId) {
                observedRunId = null;
                setProjection((state) =>
                  state.live
                    ? {
                        ...state,
                        live: { ...state.live, assistant: null },
                      }
                    : state,
                );
              }
              await refreshCanonicalMessages();
              try {
                void queryClient
                  .invalidateQueries({
                    queryKey: queryKeys.documentChatAnchorsRoot(apiUrl),
                  })
                  .catch((error) => {
                    logApiError(
                      "Failed to refresh chat selection anchors",
                      error,
                    );
                  });
              } catch (error) {
                logApiError("Failed to refresh chat selection anchors", error);
              }
              if (projectId) {
                void invalidateProjectThreads(queryClient, {
                  apiUrl,
                  projectId,
                }).catch((error) => {
                  logApiError("Failed to refresh chat threads", error);
                });
              }
              continue;
            }
            if (
              event.type === "thread.run.failed" ||
              event.type === "thread.run.cancelled"
            ) {
              if (event.runId !== currentRunId) continue;
              observedRunId = null;
              currentRunId = null;
              setProjection((state) => ({
                ...state,
                connectionError: null,
                live: {
                  activity: "idle",
                  assistant: null,
                  backgroundGeneration: false,
                  error:
                    event.type === "thread.run.failed" ? event.error : null,
                  regeneration: { availability: "unavailable" },
                },
              }));
              continue;
            }
            if (event.type === "thread.run.idle") {
              if (event.runId && currentRunId && event.runId !== currentRunId) {
                continue;
              }
              observedRunId = null;
              currentRunId = null;
              setProjection((state) => ({
                ...state,
                connectionError: null,
                live: projectIdle(event),
              }));
            }
          }
          if (current()) {
            throw new Error(
              receivedInitialStatus
                ? "Chat live updates disconnected."
                : "Chat live updates ended before the initial run status.",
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

    return dispose;
  }, [apiUrl, key, projectId, queryClient, threadId]);

  return projection.connectionKey === key
    ? {
        connectionError: projection.connectionError,
        live: projection.live,
      }
    : { connectionError: null, live: null };
}

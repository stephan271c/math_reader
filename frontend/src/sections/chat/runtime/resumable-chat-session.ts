"use client";

import {
  AssistantChatTransport,
  RESUMABLE_STREAM_ID_HEADER,
} from "@assistant-ui/react-ai-sdk";
import type { ChatOnFinishCallback, PrepareSendMessagesRequest } from "ai";
import { useLayoutEffect, useState } from "react";
import { toast } from "sonner";

import type { CanonicalThreadId } from "@/lib/chat/canonical-thread-id";
import type { ChatAnchorMutationScope } from "@/lib/chat/threads/anchor-cache";
import type { PdfChatMessage } from "@/lib/chat/types";
import { logApiError } from "@/lib/frontend-logger";
import { sanitizeChatTransportResponse } from "./stream-request";
import type { CanonicalHistoryTailCursor } from "./stream-request";
import {
  createCanonicalHydrationBarrier,
  createThreadResumableStorage,
  observeTerminalUiMessageStream,
  type CanonicalHydrationOutcome,
  type ResumableChatScope,
  type ResumableChatStreamIdentity,
} from "./resumable-chat";

type SendRequestOptions = Parameters<
  PrepareSendMessagesRequest<PdfChatMessage>
>[0];
type PreparedSendRequest = ReturnType<
  PrepareSendMessagesRequest<PdfChatMessage>
>;

export type ChatStopOutcome = "stopped" | "unconfirmed";

export type CanonicalHistorySettlement =
  | Readonly<{
      anchorMutationScope: ChatAnchorMutationScope;
      completedAssistantMessageId: string;
      fromMessageId: string;
      kind: "clean";
      requireExistingMessage: boolean;
    }>
  | Readonly<{
      anchorMutationScope: ChatAnchorMutationScope;
      kind: "reconcile";
    }>;

type PreparedChatSubmission = Readonly<{
  anchorMutationScope: ChatAnchorMutationScope;
  request: PreparedSendRequest;
  tailCursor: CanonicalHistoryTailCursor;
}>;

export type ResumableChatSessionPorts = Readonly<{
  onSubmissionStarted: (scope: ResumableChatScope) => void;
  prepareSendMessagesRequest: (
    options: SendRequestOptions,
    scope: ResumableChatScope,
  ) => PreparedChatSubmission;
  resolveSubmissionScope: () => ResumableChatScope;
  settleCanonicalHistory: (
    threadId: CanonicalThreadId,
    settlement: CanonicalHistorySettlement,
  ) => void;
}>;

type ResumableChatSessionOptions = Readonly<{
  fetch?: typeof globalThis.fetch;
  onTerminalObservationEnd?: (identity: ResumableChatStreamIdentity) => void;
  stopScheduler?: ChatStopScheduler;
  stopTimeoutMs?: number;
}>;

export type ChatStopScheduler = Readonly<{
  schedule: (callback: () => void, delayMs: number) => () => void;
}>;

const browserStopScheduler: ChatStopScheduler = {
  schedule(callback, delayMs) {
    const timeout = globalThis.setTimeout(callback, delayMs);
    return () => globalThis.clearTimeout(timeout);
  },
};

type ActiveTerminalObservation = Readonly<{
  controller: AbortController;
  identity: ResumableChatStreamIdentity;
}>;

type SettlementLifecycle =
  | Readonly<{ state: "idle" }>
  | Readonly<{
      anchorMutationScope: ChatAnchorMutationScope;
      requiresCanonicalReload: boolean;
      scope: ResumableChatScope;
      state: "active";
      tailCursor: CanonicalHistoryTailCursor | null;
    }>;

const RESUME_ERROR_TITLE = "Unable to resume the assistant response.";
const UNKNOWN_CHAT_ANCHOR_MUTATION_SCOPE = {
  kind: "unknown",
} as const satisfies ChatAnchorMutationScope;

export class ResumableChatSession {
  readonly transport: AssistantChatTransport<PdfChatMessage>;

  readonly #fetch: typeof globalThis.fetch;
  readonly #hydration = createCanonicalHydrationBarrier();
  readonly #onTerminalObservationEnd:
    ((identity: ResumableChatStreamIdentity) => void) | undefined;
  readonly #stopScheduler: ChatStopScheduler;
  readonly #stopTimeoutMs: number;
  #ports: ResumableChatSessionPorts;
  #scope: ResumableChatScope | null = null;
  #settlement: SettlementLifecycle = { state: "idle" };
  #terminalObservation: ActiveTerminalObservation | null = null;
  // Stream persistence follows the backend's canonical identity. An
  // assistant-ui local draft ID is temporary and must never address storage.
  readonly #storage = createThreadResumableStorage(() => this.#scope);

  constructor(
    ports: ResumableChatSessionPorts,
    options: ResumableChatSessionOptions = {},
  ) {
    this.#ports = ports;
    this.#fetch =
      options.fetch ?? ((input, init) => globalThis.fetch(input, init));
    this.#onTerminalObservationEnd = options.onTerminalObservationEnd;
    this.#stopScheduler = options.stopScheduler ?? browserStopScheduler;
    this.#stopTimeoutMs = options.stopTimeoutMs ?? 10_000;
    this.transport = new AssistantChatTransport<PdfChatMessage>({
      fetch: (input, init) => this.#transportFetch(input, init),
      prepareSendMessagesRequest: async (requestOptions) => {
        const scope = this.#ports.resolveSubmissionScope();
        this.#storage.beginStreamIdCapture(scope);
        try {
          this.assignScope(scope);
          const prepared = this.#ports.prepareSendMessagesRequest(
            requestOptions,
            scope,
          );
          this.#settlement = {
            anchorMutationScope: prepared.anchorMutationScope,
            requiresCanonicalReload: false,
            scope,
            state: "active",
            tailCursor: prepared.tailCursor,
          };
          return prepared.request;
        } catch (error) {
          this.#storage.clear();
          this.#settlement = { state: "idle" };
          throw error;
        }
      },
      resumable: {
        // Natural settlement is owned at the application raw-response
        // boundary, which can keep reading after AI SDK parser cancellation.
        isFinishEvent: () => false,
        resumeApi: (streamId) => {
          const active = this.#storage.getActiveStream();
          if (!active || active.streamId !== streamId) {
            throw new Error(
              "Resumable stream identity is unavailable for resume.",
            );
          }
          this.#settlement = {
            anchorMutationScope:
              this.#settlement.state === "active"
                ? this.#settlement.anchorMutationScope
                : UNKNOWN_CHAT_ANCHOR_MUTATION_SCOPE,
            requiresCanonicalReload: true,
            scope: active.scope,
            state: "active",
            tailCursor:
              this.#settlement.state === "active"
                ? this.#settlement.tailCursor
                : null,
          };
          return this.#streamUrl(active.scope, streamId);
        },
        storage: this.#storage,
      },
    });
  }

  assignScope(scope: ResumableChatScope | null): void {
    this.#scope = scope;
  }

  updatePorts(ports: ResumableChatSessionPorts): void {
    this.#ports = ports;
  }

  armRefreshRecovery(): void {
    // Refresh and reader loss only reconnect a browser reader. They must not
    // send Stop: the backend run remains authoritative and may keep working.
    this.#storage.armRefreshRecovery();
  }

  hasRefreshRecoveryCandidate(): boolean {
    return this.#storage.hasRefreshRecoveryCandidate();
  }

  releaseHydration(outcome: CanonicalHydrationOutcome): void {
    this.#hydration.release(outcome);
  }

  handleSettlement: ChatOnFinishCallback<PdfChatMessage> = (outcome): void => {
    const settlement = this.#settlement;
    const scope = settlement.state === "active" ? settlement.scope : null;
    const tailCursor =
      settlement.state === "active" ? settlement.tailCursor : null;
    const anchorMutationScope =
      settlement.state === "active"
        ? settlement.anchorMutationScope
        : UNKNOWN_CHAT_ANCHOR_MUTATION_SCOPE;
    const completedAssistantMessageId =
      outcome.message.role === "assistant"
        ? outcome.message.metadata?.backend_message_id?.trim()
        : undefined;
    if (
      scope &&
      tailCursor &&
      completedAssistantMessageId &&
      settlement.state === "active" &&
      !settlement.requiresCanonicalReload &&
      !outcome.isAbort &&
      !outcome.isDisconnect &&
      !outcome.isError &&
      outcome.finishReason !== "error"
    ) {
      this.#ports.settleCanonicalHistory(scope.threadId, {
        ...tailCursor,
        anchorMutationScope,
        completedAssistantMessageId,
        kind: "clean",
      });
    } else if (scope) {
      this.#ports.settleCanonicalHistory(scope.threadId, {
        anchorMutationScope,
        kind: "reconcile",
      });
    }
    this.#settlement = { state: "idle" };
  };

  async stop(detachLocalReader: () => void): Promise<ChatStopOutcome> {
    const initialIdentity = this.#storage.getActiveStream();
    const scope =
      this.#storage.getSubmissionScope() ??
      initialIdentity?.scope ??
      (this.#settlement.state === "active" ? this.#settlement.scope : null);
    if (scope && this.#settlement.state === "idle") {
      this.#settlement = {
        anchorMutationScope: UNKNOWN_CHAT_ANCHOR_MUTATION_SCOPE,
        requiresCanonicalReload: true,
        scope,
        state: "active",
        tailCursor: null,
      };
    }
    let outcome: ChatStopOutcome = "unconfirmed";
    if (scope) {
      const timeoutController = new AbortController();
      const cancelTimeout = this.#stopScheduler.schedule(
        () => timeoutController.abort(),
        this.#stopTimeoutMs,
      );
      try {
        const response = await this.#fetch(this.#activeStreamUrl(scope), {
          method: "DELETE",
          signal: timeoutController.signal,
        });
        if (response.ok) {
          outcome = "stopped";
        } else {
          const sanitized = await sanitizeChatTransportResponse(response);
          logApiError(
            "Failed to stop chat response",
            new Error(await sanitized.text()),
          );
        }
      } catch (error) {
        logApiError("Failed to stop chat response", error);
      } finally {
        cancelTimeout();
      }
    }

    try {
      // DELETE is attempted before detaching the local stream reader.
      detachLocalReader();
    } finally {
      // Cancellation and durable completion race, so Stop always reloads the
      // canonical SQL history regardless of which outcome won.
      this.#settleScope(scope);
    }
    return outcome;
  }

  detachAfterDeletion(detachLocalReader: () => void): void {
    try {
      detachLocalReader();
    } finally {
      this.#cancelTerminalObservation();
      this.#storage.getActiveStream();
      this.#storage.clear();
      this.#settlement = { state: "idle" };
    }
  }

  dispose(): void {
    // Session disposal drops only this HTTP reader. The retained producer and
    // captured identity remain available to a refreshed session. Mark the
    // mounted settlement before cancellation turns its pending read into EOF.
    if (this.#terminalObservation && this.#settlement.state === "active") {
      this.#settlement = {
        ...this.#settlement,
        requiresCanonicalReload: true,
      };
    }
    this.#cancelTerminalObservation();
  }

  async #transportFetch(
    input: RequestInfo | URL,
    init?: RequestInit,
  ): Promise<Response> {
    const method =
      init?.method ?? (input instanceof Request ? input.method : "GET");
    if (method.toUpperCase() === "GET") {
      return this.#resume(input, init);
    }

    const scope = this.#requireSubmissionScope();
    const request = this.#fetch(input, init);
    this.#ports.onSubmissionStarted(scope);
    try {
      const response = await sanitizeChatTransportResponse(await request);
      const streamId = response.headers.get(RESUMABLE_STREAM_ID_HEADER);
      if (!streamId) {
        if (response.ok) {
          this.#storage.settleStreamIdCapture();
        } else {
          // Rejected admission has no retained producer to own this capture.
          this.#storage.clear();
        }
      } else {
        return this.#observeNaturalCompletion(response, { scope, streamId });
      }
      return response;
    } catch (error) {
      this.#settleScope(scope);
      throw error;
    }
  }

  async #resume(
    input: RequestInfo | URL,
    init?: RequestInit,
  ): Promise<Response> {
    const scope =
      this.#settlement.state === "active" ? this.#settlement.scope : null;
    const identity = this.#storage.getActiveStream();
    const hydration = await this.#hydration.wait();
    if (!scope || !identity || hydration === "failed") {
      this.#settleScope(scope);
      toast.error(RESUME_ERROR_TITLE, {
        description: "Canonical chat history could not be loaded.",
      });
      throw new Error(
        "Unable to resume the assistant response because chat history could not be loaded.",
      );
    }

    try {
      const response = await this.#fetch(input, init);
      if (response.status === 204) {
        this.#settleScope(scope);
        // The pinned AssistantChatTransport reconstructs any non-null body.
        // Chromium may expose an empty one for 204, whose status forbids it.
        return new Response(null, {
          headers: response.headers,
          status: response.status,
          statusText: response.statusText,
        });
      }
      if (!response.ok) {
        this.#settleScope(scope);
        const sanitized = await sanitizeChatTransportResponse(response);
        toast.error(RESUME_ERROR_TITLE, {
          description: await sanitized.clone().text(),
        });
        return sanitized;
      }
      return this.#observeNaturalCompletion(response, identity);
    } catch (error) {
      this.#settleScope(scope);
      logApiError("Failed to resume chat response", error);
      toast.error(RESUME_ERROR_TITLE, {
        description: "Canonical chat history was refreshed.",
      });
      throw new Error(
        "Unable to resume the assistant response. Canonical chat history was refreshed.",
      );
    }
  }

  #requireSubmissionScope(): ResumableChatScope {
    const scope = this.#storage.getSubmissionScope();
    if (!scope) {
      throw new Error(
        "Canonical submission scope is unavailable for streaming.",
      );
    }
    return scope;
  }

  #observeNaturalCompletion(
    response: Response,
    identity: ResumableChatStreamIdentity,
  ): Response {
    if (!response.body) return response;
    this.#cancelTerminalObservation();
    const observation = {
      controller: new AbortController(),
      identity,
    };
    this.#terminalObservation = observation;
    return new Response(
      observeTerminalUiMessageStream(response.body, {
        onObservationEnd: () => {
          if (this.#terminalObservation === observation) {
            this.#terminalObservation = null;
          }
          this.#onTerminalObservationEnd?.(identity);
        },
        onTerminal: () => this.#storage.settleNaturalCompletion(identity),
        signal: observation.controller.signal,
      }),
      {
        headers: response.headers,
        status: response.status,
        statusText: response.statusText,
      },
    );
  }

  #settleScope(scope: ResumableChatScope | null): void {
    // Stop and reconnect rejection are explicit scoped invalidation boundaries.
    // Reader abort reaches onFinish too, so handleSettlement must not clear the
    // active identity that refresh recovery still needs.
    this.#cancelTerminalObservation();
    this.#storage.clear();
    if (scope && this.#settlement.state === "active") {
      this.#ports.settleCanonicalHistory(scope.threadId, {
        anchorMutationScope: this.#settlement.anchorMutationScope,
        kind: "reconcile",
      });
    }
    this.#settlement = { state: "idle" };
  }

  #cancelTerminalObservation(): void {
    this.#terminalObservation?.controller.abort();
    this.#terminalObservation = null;
  }

  #streamUrl(scope: ResumableChatScope, streamId: string): string {
    return `${scope.apiUrl}/api/v1/chat/threads/${scope.threadId}/streams/${encodeURIComponent(streamId)}`;
  }

  #activeStreamUrl(scope: ResumableChatScope): string {
    return `${scope.apiUrl}/api/v1/chat/threads/${scope.threadId}/active-stream`;
  }
}

export function useResumableChatSession(
  scope: ResumableChatScope | null,
  ports: ResumableChatSessionPorts,
  options: Pick<ResumableChatSessionOptions, "onTerminalObservationEnd"> = {},
): ResumableChatSession {
  const [session] = useState(() => new ResumableChatSession(ports, options));
  useLayoutEffect(() => {
    session.updatePorts(ports);
    session.assignScope(scope);
  }, [ports, scope, session]);
  useLayoutEffect(() => {
    session.armRefreshRecovery();
  }, [session]);
  useLayoutEffect(() => () => session.dispose(), [session]);
  return session;
}

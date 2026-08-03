"use client";

import {
  AssistantChatTransport,
  RESUMABLE_STREAM_ID_HEADER,
} from "@assistant-ui/react-ai-sdk";
import type { PrepareSendMessagesRequest } from "ai";
import { useLayoutEffect, useState } from "react";
import { toast } from "sonner";

import type { CanonicalThreadId } from "@/lib/chat/canonical-thread-id";
import type { PdfChatMessage } from "@/lib/chat/types";
import { logApiError } from "@/lib/frontend-logger";
import { ChatThreadObservationState } from "./chat-thread-observation";
import {
  continueRetainedStream,
  type RetainedStreamConnection,
} from "./retained-stream-continuation";
import { sanitizeChatTransportResponse } from "./stream-request";
import {
  createCanonicalHydrationBarrier,
  createThreadResumableStorage,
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

export type ResumableChatSessionPorts = Readonly<{
  observation: ChatThreadObservationState;
  onSubmissionError: (scope: ResumableChatScope, error: unknown) => void;
  onSubmissionPreparationFailed: (
    scope: ResumableChatScope,
    error: unknown,
  ) => void;
  onSubmissionResponse: (scope: ResumableChatScope, response: Response) => void;
  onSubmissionStarted: (scope: ResumableChatScope) => void;
  prepareSendMessagesRequest: (
    options: SendRequestOptions,
    scope: ResumableChatScope,
  ) => PreparedSendRequest;
  resolveSubmissionScope: () => ResumableChatScope;
}>;

type ResumableChatSessionOptions = Readonly<{
  fetch?: typeof globalThis.fetch;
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

const RESUME_ERROR_TITLE = "Unable to resume the assistant response.";

/**
 * Owns the browser's opaque stream capability and disposable HTTP readers.
 * Parser outcomes never settle chat lifecycle; observation and canonical SQL
 * history perform that handoff in the per-thread runtime.
 */
export class ResumableChatSession {
  readonly transport: AssistantChatTransport<PdfChatMessage>;

  readonly #fetch: typeof globalThis.fetch;
  readonly #hydration = createCanonicalHydrationBarrier();
  readonly #listeners = new Set<() => void>();
  readonly #stopScheduler: ChatStopScheduler;
  readonly #stopTimeoutMs: number;
  #activeScope: ResumableChatScope | null = null;
  #connection: RetainedStreamConnection = "connected";
  #ports: ResumableChatSessionPorts;
  #scope: ResumableChatScope | null = null;
  #streamOwner: AbortController | null = null;
  readonly #storage = createThreadResumableStorage(() => this.#scope);

  constructor(
    ports: ResumableChatSessionPorts,
    options: ResumableChatSessionOptions = {},
  ) {
    this.#ports = ports;
    this.#fetch =
      options.fetch ?? ((input, init) => globalThis.fetch(input, init));
    this.#stopScheduler = options.stopScheduler ?? browserStopScheduler;
    this.#stopTimeoutMs = options.stopTimeoutMs ?? 10_000;
    this.transport = new AssistantChatTransport<PdfChatMessage>({
      fetch: (input, init) => this.#transportFetch(input, init),
      prepareSendMessagesRequest: async (requestOptions) => {
        const scope = this.#ports.resolveSubmissionScope();
        this.#storage.beginStreamIdCapture(scope);
        this.#observation().markSubmissionStarted(scope.threadId);
        try {
          this.assignScope(scope);
          const prepared = this.#ports.prepareSendMessagesRequest(
            requestOptions,
            scope,
          );
          this.#activeScope = scope;
          return prepared;
        } catch (error) {
          this.#storage.clear();
          this.#activeScope = null;
          this.#ports.onSubmissionPreparationFailed(scope, error);
          throw error;
        }
      },
      resumable: {
        // Finish records are parser data, not authority to retire a capability.
        isFinishEvent: () => false,
        resumeApi: (streamId) => {
          const active = this.#storage.getActiveStream();
          if (!active || active.streamId !== streamId) {
            throw new Error(
              "Resumable stream identity is unavailable for resume.",
            );
          }
          this.#activeScope = active.scope;
          return this.#streamUrl(active);
        },
        storage: this.#storage,
      },
    });
  }

  readonly getConnection = (): RetainedStreamConnection => this.#connection;

  readonly subscribeConnection = (listener: () => void): (() => void) => {
    this.#listeners.add(listener);
    return () => this.#listeners.delete(listener);
  };

  assignScope(scope: ResumableChatScope | null): void {
    this.#scope = scope;
  }

  updatePorts(ports: ResumableChatSessionPorts): void {
    this.#ports = ports;
  }

  hasActiveStreamCapability(): boolean {
    return this.#storage.getActiveStream() !== null;
  }

  hasPendingOrActiveStreamCapability(): boolean {
    return this.#storage.getSubmissionScope() !== null;
  }

  armMountResume(): void {
    this.#storage.armMountResume();
  }

  releaseHydration(outcome: CanonicalHydrationOutcome): void {
    this.#hydration.release(outcome);
  }

  acceptIdleObservation(threadId: CanonicalThreadId): void {
    const identity = this.#storage.getActiveStream();
    const scope = identity?.scope ?? this.#activeScope ?? this.#scope;
    if (scope?.threadId !== threadId) return;
    this.#cancelStreamReader();
    this.#storage.clear();
    this.#activeScope = null;
    this.#setConnection("connected");
  }

  async stop(detachLocalReader: () => void): Promise<ChatStopOutcome> {
    const identity = this.#storage.getActiveStream();
    const scope =
      this.#storage.getSubmissionScope() ??
      identity?.scope ??
      this.#activeScope ??
      this.#scope;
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

    // Stop is the only product command that deliberately detaches the local
    // parser. The following idle observation still selects canonical history.
    detachLocalReader();
    return outcome;
  }

  detachAfterDeletion(detachLocalReader: () => void): void {
    try {
      detachLocalReader();
    } finally {
      this.#cancelStreamReader();
      this.#storage.clear();
      this.#activeScope = null;
    }
  }

  dispose(): void {
    // Component cleanup drops only disposable readers. The capability remains
    // in session storage for a refreshed mount and never sends Stop.
    this.#cancelStreamReader();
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
      this.#ports.onSubmissionResponse(scope, response);
      const streamId = response.headers.get(RESUMABLE_STREAM_ID_HEADER);
      if (!streamId) {
        this.#storage.clear();
        return response;
      }
      // Capture at the response boundary before any observation/effect can
      // race with the adapter's outer response wrapper.
      this.#storage.setStreamId(streamId);
      return this.#continueResponse(response, { scope, streamId });
    } catch (error) {
      // The request may have been admitted even when its response headers were
      // lost. Retain the canonical active scope for explicit Stop and
      // observation projection, but do not reserve capture and wedge a later
      // submission. Observation, not this browser exception, selects the
      // outcome.
      this.#storage.clear();
      this.#ports.onSubmissionError(scope, error);
      throw error;
    }
  }

  async #resume(
    input: RequestInfo | URL,
    init?: RequestInit,
  ): Promise<Response> {
    const identity = this.#storage.getActiveStream();
    const hydration = await this.#hydration.wait();
    if (!identity || hydration === "failed") {
      this.#storage.clear();
      toast.error(RESUME_ERROR_TITLE, {
        description: "Canonical chat history could not be loaded.",
      });
      throw new Error(
        "Unable to resume the assistant response because chat history could not be loaded.",
      );
    }
    this.#activeScope = identity.scope;

    try {
      const response = await this.#fetch(input, init);
      if (response.status === 204) {
        this.#storage.clear();
        this.#setConnection("connected");
        return new Response(null, {
          headers: response.headers,
          status: response.status,
          statusText: response.statusText,
        });
      }
      const sanitized = await sanitizeChatTransportResponse(response);
      if (!sanitized.ok) return sanitized;
      return this.#continueResponse(sanitized, identity);
    } catch (error) {
      this.#setConnection("reconnecting");
      logApiError("Failed to resume chat response", error);
      throw error;
    }
  }

  #continueResponse(
    response: Response,
    identity: ResumableChatStreamIdentity,
  ): Response {
    if (!response.body) return response;
    this.#cancelStreamReader();
    const owner = new AbortController();
    this.#streamOwner = owner;
    this.#setConnection("connected");
    const body = continueRetainedStream(response.body, {
      fetch: this.#fetch,
      identity,
      observation: this.#observation(),
      onCapabilityRetired: () => this.#storage.clear(),
      onConnectionChange: (connection) => this.#setConnection(connection),
      ownerSignal: owner.signal,
    });
    return new Response(body, {
      headers: response.headers,
      status: response.status,
      statusText: response.statusText,
    });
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

  #observation(): ChatThreadObservationState {
    return this.#ports.observation;
  }

  #cancelStreamReader(): void {
    const owner = this.#streamOwner;
    this.#streamOwner = null;
    if (!owner) return;
    owner.abort();
  }

  #setConnection(connection: RetainedStreamConnection): void {
    if (this.#connection === connection) return;
    this.#connection = connection;
    for (const listener of this.#listeners) listener();
  }

  #streamUrl(identity: ResumableChatStreamIdentity): string {
    return `${identity.scope.apiUrl}/api/v1/chat/threads/${identity.scope.threadId}/streams/${encodeURIComponent(identity.streamId)}?cursor=0`;
  }

  #activeStreamUrl(scope: ResumableChatScope): string {
    return `${scope.apiUrl}/api/v1/chat/threads/${scope.threadId}/active-stream`;
  }
}

export function useResumableChatSession(
  scope: ResumableChatScope | null,
  ports: ResumableChatSessionPorts,
): ResumableChatSession {
  const [session] = useState(() => new ResumableChatSession(ports));
  useLayoutEffect(() => {
    session.updatePorts(ports);
    session.assignScope(scope);
  }, [ports, scope, session]);
  useLayoutEffect(() => {
    session.armMountResume();
  }, [session]);
  useLayoutEffect(() => () => session.dispose(), [session]);
  return session;
}

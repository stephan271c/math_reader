"use client";

import {
  AssistantChatTransport,
  RESUMABLE_STREAM_ID_HEADER,
} from "@assistant-ui/react-ai-sdk";
import type { ChatTransport, UIMessageChunk } from "ai";
import type { PrepareSendMessagesRequest } from "ai";
import { useLayoutEffect, useState } from "react";
import { toast } from "sonner";

import type { CanonicalThreadId } from "@/lib/chat/canonical-thread-id";
import type { PdfChatMessage } from "@/lib/chat/types";
import { logApiError } from "@/lib/frontend-logger";
import { ChatThreadObservationState } from "./chat-thread-observation";
import {
  attachChatStreamFailure,
  type ChatStreamError,
} from "@/lib/chat/chat-stream-error";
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
  type ResumableChatStreamId,
  parseResumableChatStreamId,
} from "./resumable-chat";

type SendRequestOptions = Parameters<
  PrepareSendMessagesRequest<PdfChatMessage>
>[0];
type PreparedSendRequest = ReturnType<
  PrepareSendMessagesRequest<PdfChatMessage>
>;
type SendMessagesOptions = Parameters<
  ChatTransport<PdfChatMessage>["sendMessages"]
>[0];
type ReconnectToStreamOptions = Parameters<
  ChatTransport<PdfChatMessage>["reconnectToStream"]
>[0];

export type PreDispatchRetirementReason = "stopped" | "timeout";

export type ChatStopOutcome = "stopped" | "unconfirmed";

export type ResumableChatSessionPorts = Readonly<{
  observation: ChatThreadObservationState;
  onSubmissionError: (scope: ResumableChatScope, error: unknown) => void;
  onSubmissionPreparationFailed: (
    scope: ResumableChatScope,
    error: unknown,
  ) => void;
  onSubmissionPreDispatchRetired: (
    scope: ResumableChatScope,
    localSubmissionId: string | undefined,
    reason: PreDispatchRetirementReason,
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
  beforeDispatch?: () => Promise<void>;
  fetch?: typeof globalThis.fetch;
  preDispatchScheduler?: ChatStopScheduler;
  preDispatchTimeoutMs?: number;
  stopScheduler?: ChatStopScheduler;
  stopTimeoutMs?: number;
}>;

export type ResumableChatSessionDependencies = Pick<
  ResumableChatSessionOptions,
  "beforeDispatch" | "preDispatchScheduler"
>;

export type ChatStopScheduler = Readonly<{
  schedule: (callback: () => void, delayMs: number) => () => void;
}>;

const browserStopScheduler: ChatStopScheduler = {
  schedule(callback, delayMs) {
    const timeout = globalThis.setTimeout(callback, delayMs);
    // Background stop scheduling must not keep a finished Node test process
    // alive; unref under Node. Browser timers return a number and are unaffected.
    (timeout as { unref?: () => void } | undefined)?.unref?.();
    return () => globalThis.clearTimeout(timeout);
  },
};

const RESUME_ERROR_TITLE = "Unable to resume the assistant response.";
const PRE_DISPATCH_TIMEOUT_MS = 5_000;

class PreDispatchRetiredError extends Error {
  constructor(reason: PreDispatchRetirementReason) {
    super(
      reason === "timeout"
        ? "The assistant request did not start within five seconds."
        : "The assistant request was stopped before it was sent.",
    );
    this.name = "PreDispatchRetiredError";
  }
}

type PendingPreDispatchAttempt = {
  cancelDeadline: () => void;
  messages: PdfChatMessage[];
  options: SendMessagesOptions;
  reject: (error: PreDispatchRetiredError) => void;
};

class PreDispatchWatchdogTransport extends AssistantChatTransport<PdfChatMessage> {
  readonly #onRetired: (
    options: SendMessagesOptions,
    reason: PreDispatchRetirementReason,
  ) => void;
  readonly #beforeDispatch: () => Promise<void>;
  readonly #retiredMessageBatches = new WeakMap<
    PdfChatMessage[],
    PreDispatchRetirementReason
  >();
  readonly #scheduler: ChatStopScheduler;
  readonly #timeoutMs: number;
  readonly #transformResponseStream: (
    stream: ReadableStream<UIMessageChunk>,
  ) => ReadableStream<UIMessageChunk>;
  #pendingAttempt: PendingPreDispatchAttempt | null = null;

  constructor(
    options: ConstructorParameters<
      typeof AssistantChatTransport<PdfChatMessage>
    >[0],
    watchdog: Readonly<{
      onRetired: (
        options: SendMessagesOptions,
        reason: PreDispatchRetirementReason,
      ) => void;
      scheduler: ChatStopScheduler;
      timeoutMs: number;
      beforeDispatch?: () => Promise<void>;
      transformResponseStream?: (
        stream: ReadableStream<UIMessageChunk>,
      ) => ReadableStream<UIMessageChunk>;
    }>,
  ) {
    super(options);
    this.#beforeDispatch = watchdog.beforeDispatch ?? (() => Promise.resolve());
    this.#onRetired = watchdog.onRetired;
    this.#scheduler = watchdog.scheduler;
    this.#timeoutMs = watchdog.timeoutMs;
    this.#transformResponseStream =
      watchdog.transformResponseStream ?? ((stream) => stream);
  }

  override async sendMessages(
    options: SendMessagesOptions,
  ): ReturnType<ChatTransport<PdfChatMessage>["sendMessages"]> {
    if (this.#pendingAttempt) {
      throw new Error("A chat request is already waiting to be dispatched.");
    }

    let rejectRetirement!: (error: PreDispatchRetiredError) => void;
    const retirement = new Promise<never>((_resolve, reject) => {
      rejectRetirement = reject;
    });
    const attempt: PendingPreDispatchAttempt = {
      cancelDeadline: () => undefined,
      messages: options.messages,
      options,
      reject: rejectRetirement,
    };
    this.#pendingAttempt = attempt;
    attempt.cancelDeadline = this.#scheduler.schedule(
      () => this.#retire(attempt, "timeout"),
      this.#timeoutMs,
    );

    const send = (async () => {
      await this.#beforeDispatch();
      return super.sendMessages(options);
    })();
    try {
      const stream = await Promise.race([send, retirement]);
      return this.#transformResponseStream(stream);
    } finally {
      if (this.#pendingAttempt === attempt) {
        attempt.cancelDeadline();
        this.#pendingAttempt = null;
      }
    }
  }

  override async reconnectToStream(
    options: ReconnectToStreamOptions,
  ): ReturnType<ChatTransport<PdfChatMessage>["reconnectToStream"]> {
    const stream = await super.reconnectToStream(options);
    return stream ? this.#transformResponseStream(stream) : null;
  }

  markDispatched(): void {
    const attempt = this.#pendingAttempt;
    if (!attempt) return;
    attempt.cancelDeadline();
    this.#pendingAttempt = null;
  }

  retirePending(reason: PreDispatchRetirementReason): boolean {
    const attempt = this.#pendingAttempt;
    if (!attempt) return false;
    this.#retire(attempt, reason);
    return true;
  }

  retirementReason(
    messages: PdfChatMessage[],
  ): PreDispatchRetirementReason | undefined {
    return this.#retiredMessageBatches.get(messages);
  }

  #retire(
    attempt: PendingPreDispatchAttempt,
    reason: PreDispatchRetirementReason,
  ): void {
    if (this.#pendingAttempt !== attempt) return;
    attempt.cancelDeadline();
    this.#pendingAttempt = null;
    this.#retiredMessageBatches.set(attempt.messages, reason);
    const error = new PreDispatchRetiredError(reason);
    try {
      this.#onRetired(attempt.options, reason);
    } catch (callbackError) {
      logApiError(
        "Failed to retire a pre-dispatch chat request",
        callbackError,
      );
    }
    attempt.reject(error);
  }
}

function localSubmissionId(options: SendMessagesOptions): string | undefined {
  const value = options.messages.at(-1)?.metadata?.local_submission_id;
  return typeof value === "string" && value.trim() ? value : undefined;
}

/**
 * Owns the browser's opaque stream capability and disposable HTTP readers.
 * Parser outcomes never settle chat lifecycle; observation and canonical SQL
 * history perform that handoff in the per-thread runtime.
 */
export class ResumableChatSession {
  readonly transport: PreDispatchWatchdogTransport;

  readonly #apiUrl: string;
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
  #pendingTransportStreamId: ResumableChatStreamId | null = null;
  readonly #storage = createThreadResumableStorage(() => this.#scope);

  constructor(
    apiUrl: string,
    ports: ResumableChatSessionPorts,
    options: ResumableChatSessionOptions = {},
  ) {
    this.#apiUrl = apiUrl;
    this.#ports = ports;
    this.#fetch =
      options.fetch ?? ((input, init) => globalThis.fetch(input, init));
    this.#stopScheduler = options.stopScheduler ?? browserStopScheduler;
    this.#stopTimeoutMs = options.stopTimeoutMs ?? 10_000;
    const preDispatchScheduler =
      options.preDispatchScheduler ?? browserStopScheduler;
    const prepareSendMessagesRequest = (requestOptions: SendRequestOptions) => {
      const retirementReason = this.transport.retirementReason(
        requestOptions.messages,
      );
      if (retirementReason) {
        throw new PreDispatchRetiredError(retirementReason);
      }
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
    };
    this.transport = new PreDispatchWatchdogTransport(
      {
        fetch: (input, init) => this.#transportFetch(input, init),
        prepareSendMessagesRequest,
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
      },
      {
        onRetired: (sendOptions, reason) => {
          const scope = this.#scope ?? this.#ports.resolveSubmissionScope();
          this.#ports.onSubmissionPreDispatchRetired(
            scope,
            localSubmissionId(sendOptions),
            reason,
          );
        },
        scheduler: preDispatchScheduler,
        timeoutMs: options.preDispatchTimeoutMs ?? PRE_DISPATCH_TIMEOUT_MS,
        beforeDispatch: options.beforeDispatch,
        transformResponseStream: (stream) => {
          const streamId = this.#pendingTransportStreamId;
          this.#pendingTransportStreamId = null;
          return attachChatStreamFailure(stream, streamId, (error) =>
            this.#logChatStreamError(error),
          );
        },
      },
    );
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
    if (this.transport.retirePending("stopped")) {
      detachLocalReader();
      return "stopped";
    }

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
    this.transport.markDispatched();
    const request = this.#fetch(input, init);
    this.#ports.onSubmissionStarted(scope);
    try {
      const response = await sanitizeChatTransportResponse(await request);
      this.#ports.onSubmissionResponse(scope, response);
      const streamId = response.headers.get(RESUMABLE_STREAM_ID_HEADER);
      const validatedStreamId = parseResumableChatStreamId(streamId);
      if (!validatedStreamId) {
        this.#pendingTransportStreamId = null;
        this.#storage.clear();
        return streamId ? this.#withoutStreamIdHeader(response) : response;
      }
      // Capture at the response boundary before any observation/effect can
      // race with the adapter's outer response wrapper.
      this.#storage.setStreamId(validatedStreamId);
      this.#pendingTransportStreamId = validatedStreamId;
      return this.#continueResponse(response, {
        scope,
        streamId: validatedStreamId,
      });
    } catch (error) {
      // The request may have been admitted even when its response headers were
      // lost. Retain the canonical active scope for explicit Stop and
      // observation projection, but do not reserve capture and wedge a later
      // submission. Observation, not this browser exception, selects the
      // outcome.
      this.#pendingTransportStreamId = null;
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
        this.#pendingTransportStreamId = null;
        this.#storage.clear();
        this.#setConnection("connected");
        return new Response(null, {
          headers: response.headers,
          status: response.status,
          statusText: response.statusText,
        });
      }
      const sanitized = await sanitizeChatTransportResponse(response);
      if (!sanitized.ok) {
        this.#pendingTransportStreamId = null;
        return sanitized;
      }
      this.#pendingTransportStreamId = identity.streamId;
      return this.#continueResponse(sanitized, identity);
    } catch (error) {
      this.#pendingTransportStreamId = null;
      this.#setConnection("reconnecting");
      logApiError("Failed to resume chat response", error);
      throw error;
    }
  }

  #continueResponse(
    response: Response,
    identity: ResumableChatStreamIdentity,
  ): Response {
    if (!response.body) {
      this.#pendingTransportStreamId = null;
      return response;
    }
    this.#cancelStreamReader();
    const owner = new AbortController();
    this.#streamOwner = owner;
    this.#setConnection("connected");
    const body = continueRetainedStream(response.body, {
      apiUrl: this.#apiUrl,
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

  #logChatStreamError(error: ChatStreamError): void {
    logApiError("Assistant response failed", error);
  }

  #withoutStreamIdHeader(response: Response): Response {
    const headers = new Headers(response.headers);
    headers.delete(RESUMABLE_STREAM_ID_HEADER);
    return new Response(response.body, {
      headers,
      status: response.status,
      statusText: response.statusText,
    });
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
    return `${this.#apiUrl}/api/v1/chat/threads/${identity.scope.threadId}/streams/${encodeURIComponent(identity.streamId)}?cursor=0`;
  }

  #activeStreamUrl(scope: ResumableChatScope): string {
    return `${this.#apiUrl}/api/v1/chat/threads/${scope.threadId}/active-stream`;
  }
}

export function useResumableChatSession(
  apiUrl: string,
  scope: ResumableChatScope | null,
  ports: ResumableChatSessionPorts,
  dependencies: ResumableChatSessionDependencies = {},
): ResumableChatSession {
  const [session] = useState(
    () => new ResumableChatSession(apiUrl, ports, dependencies),
  );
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

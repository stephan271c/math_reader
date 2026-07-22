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
import { sanitizeChatTransportResponse } from "./stream-request";
import {
  createCanonicalHydrationBarrier,
  createThreadResumableStorage,
  isTerminalUiMessageStreamEvent,
  type CanonicalHydrationOutcome,
  type ResumableChatScope,
} from "./resumable-chat";

type SendRequestOptions = Parameters<
  PrepareSendMessagesRequest<PdfChatMessage>
>[0];
type PreparedSendRequest = ReturnType<
  PrepareSendMessagesRequest<PdfChatMessage>
>;

export type ChatStopOutcome = "stopped" | "unconfirmed";

export type ResumableChatSessionPorts = Readonly<{
  onSubmissionStarted: (scope: ResumableChatScope) => void;
  prepareSendMessagesRequest: (
    options: SendRequestOptions,
    scope: ResumableChatScope,
  ) => PreparedSendRequest;
  resolveSubmissionScope: () => ResumableChatScope;
  settleCanonicalHistory: (threadId: CanonicalThreadId) => void;
}>;

type ResumableChatSessionOptions = Readonly<{
  fetch?: typeof globalThis.fetch;
  stopTimeoutMs?: number;
}>;

const RESUME_ERROR_TITLE = "Unable to resume the assistant response.";

export class ResumableChatSession {
  readonly transport: AssistantChatTransport<PdfChatMessage>;

  readonly #fetch: typeof globalThis.fetch;
  readonly #hydration = createCanonicalHydrationBarrier();
  readonly #stopTimeoutMs: number;
  #ports: ResumableChatSessionPorts;
  #scope: ResumableChatScope | null = null;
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
    this.#stopTimeoutMs = options.stopTimeoutMs ?? 10_000;
    this.transport = new AssistantChatTransport<PdfChatMessage>({
      fetch: (input, init) => this.#transportFetch(input, init),
      prepareSendMessagesRequest: (requestOptions) => {
        const scope = this.#ports.resolveSubmissionScope();
        this.assignScope(scope);
        this.#storage.beginStreamIdCapture();
        return this.#ports.prepareSendMessagesRequest(requestOptions, scope);
      },
      resumable: {
        isFinishEvent: isTerminalUiMessageStreamEvent,
        resumeApi: (streamId) => {
          const scope = this.#scope;
          if (!scope) {
            throw new Error("Canonical chat thread is unavailable for resume.");
          }
          return this.#streamUrl(scope, streamId);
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

  handleSettlement = (): void => {
    const scope = this.#scope;
    if (scope) this.#ports.settleCanonicalHistory(scope.threadId);
  };

  async stop(detachLocalReader: () => void): Promise<ChatStopOutcome> {
    const scope = this.#scope;
    let outcome: ChatStopOutcome = "unconfirmed";
    if (scope) {
      const timeoutController = new AbortController();
      const timeout = globalThis.setTimeout(
        () => timeoutController.abort(),
        this.#stopTimeoutMs,
      );
      try {
        const streamId = await this.#storage.waitForActiveStreamId(
          timeoutController.signal,
        );
        if (streamId && !timeoutController.signal.aborted) {
          const response = await this.#fetch(this.#streamUrl(scope, streamId), {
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
        }
      } catch (error) {
        logApiError("Failed to stop chat response", error);
      } finally {
        globalThis.clearTimeout(timeout);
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
      this.#storage.clear();
    }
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

    const request = this.#fetch(input, init);
    const scope = this.#requireScope();
    this.#ports.onSubmissionStarted(scope);
    try {
      const response = await sanitizeChatTransportResponse(await request);
      const streamId = response.headers.get(RESUMABLE_STREAM_ID_HEADER);
      if (streamId) this.#storage.setStreamId(streamId);
      else this.#storage.settleStreamIdCapture();
      return response;
    } catch (error) {
      this.#storage.settleStreamIdCapture();
      throw error;
    }
  }

  async #resume(
    input: RequestInfo | URL,
    init?: RequestInit,
  ): Promise<Response> {
    const scope = this.#scope;
    const hydration = await this.#hydration.wait();
    if (!scope || hydration === "failed") {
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
      return response;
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

  #requireScope(): ResumableChatScope {
    if (!this.#scope) {
      throw new Error("Canonical chat thread is unavailable for streaming.");
    }
    return this.#scope;
  }

  #settleScope(scope: ResumableChatScope | null): void {
    // In the pinned AI SDK, ordinary active-response failures reach onFinish
    // after the SDK surfaces the error. Reconnect preparation rejection returns
    // before onFinish, so transport settlement is authoritative here. Stop may
    // harmlessly repeat this scoped invalidation; callback-count state is needless.
    this.#storage.clear();
    if (scope) this.#ports.settleCanonicalHistory(scope.threadId);
  }

  #streamUrl(scope: ResumableChatScope, streamId: string): string {
    return `${scope.apiUrl}/api/v1/chat/threads/${scope.threadId}/streams/${encodeURIComponent(streamId)}`;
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
    session.armRefreshRecovery();
  }, [session]);
  return session;
}

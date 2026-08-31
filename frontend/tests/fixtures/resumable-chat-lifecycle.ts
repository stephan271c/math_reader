import { once } from "node:events";
import {
  createServer,
  type IncomingMessage,
  type Server,
  type ServerResponse,
} from "node:http";
import type { AddressInfo } from "node:net";

import type { Page, Response as PlaywrightResponse } from "@playwright/test";

import type {
  ChatAssistantHistoryMessageRead,
  ChatHumanHistoryMessageRead,
  ChatStreamRequest,
} from "../../src/lib/api-client/types.gen";
import type { ChatAnchorOverlayRead } from "../../src/lib/api/backend";
import {
  API_ORIGIN,
  fulfillJson,
  fulfillNoContent,
  installMockApi,
} from "./api-core";
import { apiRoutes, matchApiRoute } from "./api-routes";
import {
  canonicalHistoryFixtureRevision,
  recordCanonicalHistoryFixtureReplacement,
} from "./canonical-chat-history";
import { chatAnchorHandlers } from "./sidebar-workflow/chat-anchors";
import { chatHandlers } from "./sidebar-workflow/chat";
import { documentHandlers } from "./sidebar-workflow/documents";
import { projectHandlers } from "./sidebar-workflow/projects";
import { settingsHandlers } from "./sidebar-workflow/settings";
import { statementHandlers } from "./sidebar-workflow/statements";
import {
  createSidebarWorkflowState,
  DOC_INDEXED_ID,
  findThread,
  type SidebarWorkflowState,
} from "./sidebar-workflow/state";
import { threadHandlers } from "./sidebar-workflow/threads";

const STREAM_ID_HEADER = "x-resumable-stream-id";
const UI_STREAM_HEADER = "x-vercel-ai-ui-message-stream";

type RunState = "active" | "completed" | "lost" | "stopped";

type HistoryMessage =
  ChatHumanHistoryMessageRead | ChatAssistantHistoryMessageRead;

type ControlledRun = {
  answer: string;
  assistantId: string;
  buffer: Buffer[];
  consumers: Set<ServerResponse>;
  humanId: string;
  question: string;
  state: RunState;
  streamId: string;
  threadId: string;
};

type ObservationResponseOwner = Readonly<{
  end: () => Promise<void>;
}>;

export type ResumableChatLifecycleLog = {
  consumerDetached: Array<{ streamId: string; threadId: string }>;
  deleteOrder: string[];
  observationSamples: Array<{
    activity: "idle" | "running";
    threadId: string;
  }>;
  observationResponseHeaders: Array<{ threadId: string }>;
  requestBodies: Array<{ body: ChatStreamRequest; threadId: string }>;
  resumeRequests: Array<{ streamId: string; threadId: string }>;
  staleMessageRequests: Array<{
    before: string | null;
    reason: "canonical-tail" | "cursor-missing" | "thread-missing";
    threadId: string;
  }>;
  startRequests: Array<{ streamId: string; threadId: string }>;
  stopRequests: Array<{ streamId: string; threadId: string }>;
};

export type ResumableChatLifecycleFixture = {
  close: () => Promise<void>;
  complete: (threadId: string) => void;
  completeDuringNextDetach: (threadId: string) => void;
  deleteThread: (threadId: string) => void;
  lose: (threadId: string) => void;
  loseDuringNextDetach: (threadId: string) => void;
  log: ResumableChatLifecycleLog;
  run: (threadId: string) =>
    | Readonly<{
        assistantId: string;
        humanId: string;
        streamId: string;
      }>
    | undefined;
  runState: (threadId: string) => RunState | undefined;
  state: SidebarWorkflowState;
};

function event(payload: unknown): Buffer {
  return Buffer.from(`data: ${JSON.stringify(payload)}\n\n`);
}

function doneEvent(): Buffer {
  return Buffer.from("data: [DONE]\n\n");
}

function append(run: ControlledRun, chunks: Buffer[]): void {
  run.buffer.push(...chunks);
  for (const consumer of run.consumers) {
    if (!consumer.destroyed && !consumer.writableEnded) {
      for (const chunk of chunks) consumer.write(chunk);
    }
  }
}

function endConsumers(run: ControlledRun): void {
  for (const consumer of run.consumers) {
    if (!consumer.destroyed && !consumer.writableEnded) consumer.end();
  }
  run.consumers.clear();
}

function streamHeaders(streamId?: string): Record<string, string> {
  return {
    "access-control-allow-origin": "*",
    "access-control-expose-headers": STREAM_ID_HEADER,
    "cache-control": "no-cache",
    connection: "keep-alive",
    "content-type": "text/event-stream",
    ...(streamId ? { [STREAM_ID_HEADER]: streamId } : {}),
    [UI_STREAM_HEADER]: "v1",
  };
}

function readBody(request: IncomingMessage): Promise<ChatStreamRequest> {
  return new Promise((resolve, reject) => {
    const chunks: Buffer[] = [];
    request.on("data", (chunk: Buffer) => chunks.push(chunk));
    request.on("end", () => {
      try {
        resolve(JSON.parse(Buffer.concat(chunks).toString("utf8")));
      } catch (error) {
        reject(error);
      }
    });
    request.on("error", reject);
  });
}

function canonicalHuman(
  id: string,
  question: string,
): ChatHumanHistoryMessageRead {
  return {
    id,
    parts: [
      { id: `${id}:text:0`, state: "done", text: question, type: "text" },
    ],
    role: "human",
  };
}

function canonicalAssistant(
  run: ControlledRun,
): ChatAssistantHistoryMessageRead {
  const citationId = `${DOC_INDEXED_ID}:chunk:lifecycle-source`;
  return {
    citation_context: { current_pdf_document_id: DOC_INDEXED_ID },
    id: run.assistantId,
    parts: [
      {
        id: `${run.assistantId}:tool:0`,
        type: "tool-retrieve_project_context",
        toolCallId: `tool-${run.streamId}`,
        state: "output-available",
        input: { summary: "Query: lifecycle documents" },
        title: "Lifecycle documents",
      },
      {
        type: "data-rag-sources",
        id: `${run.assistantId}:sources:0`,
        data: {
          sources: [
            {
              citationId,
              sourceRef: "lifecycle-source",
              documentId: DOC_INDEXED_ID,
              title: "Indexed Paper",
              chunkId: "lifecycle-source",
              companions: [],
              regions: [
                { page_index: 0, rect: { x0: 1, y0: 2, x1: 3, y1: 4 } },
              ],
              snippet: "Retained lifecycle source",
            },
          ],
        },
      },
      {
        id: `${run.assistantId}:annotations:0`,
        type: "data-statement-mention-annotations",
        data: { occurrences: [] },
      },
      {
        id: `${run.assistantId}:text:0`,
        type: "text",
        text: run.answer,
        state: "done",
      },
    ],
    role: "ai",
  };
}

function persistedAnchor(run: ControlledRun): ChatAnchorOverlayRead {
  return {
    id: `77777777-7777-4777-8777-${run.streamId.slice(-12)}`,
    pages: [{ page_index: 0, rect: { x0: 72, y0: 690, x1: 280, y1: 724 } }],
    preview: "Retained lifecycle source",
    thread_id: run.threadId,
  };
}

export async function setupResumableChatLifecycleMocks(
  page: Page,
): Promise<ResumableChatLifecycleFixture> {
  const state = createSidebarWorkflowState();
  const runsByThread = new Map<string, ControlledRun>();
  const runsByStream = new Map<string, ControlledRun>();
  const detachActions = new Map<string, "complete" | "lose">();
  const missingMessageFailureThreads = new Set<string>();
  const observationPublishersByThread = new Map<string, Set<() => void>>();
  const observationResponses = new Set<ObservationResponseOwner>();
  let nextRun = 1;
  const log: ResumableChatLifecycleLog = {
    consumerDetached: [],
    deleteOrder: [],
    observationResponseHeaders: [],
    observationSamples: [],
    requestBodies: [],
    resumeRequests: [],
    staleMessageRequests: [],
    startRequests: [],
    stopRequests: [],
  };

  const attach = (
    run: ControlledRun,
    response: ServerResponse,
    startIndex = 0,
  ): void => {
    run.consumers.add(response);
    for (const chunk of run.buffer.slice(startIndex)) response.write(chunk);
    response.on("close", () => {
      run.consumers.delete(response);
      if (!response.writableEnded && run.state === "active") {
        // Producer lifetime is independent of a browser reader; detach only
        // triggers completion/loss when a scenario explicitly controls it.
        log.consumerDetached.push({
          streamId: run.streamId,
          threadId: run.threadId,
        });
        const action = detachActions.get(run.threadId);
        detachActions.delete(run.threadId);
        if (action === "complete") complete(run.threadId);
        if (action === "lose") lose(run.threadId);
      }
    });
  };

  const publishThreadObservation = (threadId: string): void => {
    for (const publish of observationPublishersByThread.get(threadId) ?? []) {
      publish();
    }
  };

  const server = createServer(async (request, response) => {
    const url = new URL(request.url ?? "/", "http://127.0.0.1");
    const streamMatch = /^\/api\/v1\/chat\/threads\/([^/]+)\/stream$/.exec(
      url.pathname,
    );
    const retainedMatch =
      /^\/api\/v1\/chat\/threads\/([^/]+)\/streams\/([^/]+)$/.exec(
        url.pathname,
      );
    const activeStreamMatch =
      /^\/api\/v1\/chat\/threads\/([^/]+)\/active-stream$/.exec(url.pathname);
    const observationMatch =
      /^\/api\/v1\/chat\/threads\/([^/]+)\/observation$/.exec(url.pathname);

    try {
      if (request.method === "POST" && streamMatch) {
        const threadId = decodeURIComponent(streamMatch[1]!);
        const body = await readBody(request);
        log.requestBodies.push({ body, threadId });
        const suffix = String(nextRun++).padStart(12, "0");
        const streamId = `88888888-8888-4888-8888-${suffix}`;
        const assistantId = `99999999-9999-4999-8999-${suffix}`;
        const existing = state.messagesByThread[threadId] ?? [];
        let canonicalBase: HistoryMessage[];
        let humanId: string;
        let question: string;
        if (body.command === "submit") {
          humanId = `77777777-7777-4777-8777-${suffix}`;
          question = body.text;
          canonicalBase = [...existing, canonicalHuman(humanId, question)];
        } else if (body.command === "edit") {
          const targetIndex = existing.findIndex(
            (message) => message.id === body.targetMessageId,
          );
          if (targetIndex < 0 || existing[targetIndex]?.role !== "human") {
            throw new Error("Edit target is not a canonical human message");
          }
          humanId = body.targetMessageId;
          question = body.text;
          canonicalBase = [
            ...existing.slice(0, targetIndex),
            canonicalHuman(humanId, question),
          ];
        } else {
          const targetIndex = existing.findIndex(
            (message) => message.id === body.targetMessageId,
          );
          const humanIndex =
            existing[targetIndex]?.role === "human"
              ? targetIndex
              : targetIndex - 1;
          const human = existing[humanIndex];
          if (human?.role !== "human") {
            throw new Error("Regenerate target has no canonical human turn");
          }
          humanId = human.id;
          const textPart = human.parts?.find((part) => part.type === "text");
          if (!textPart) {
            throw new Error(
              "Regenerate target has no canonical human text part",
            );
          }
          question = textPart.text;
          canonicalBase = existing.slice(0, humanIndex + 1);
        }
        const answer = `Retained answer for ${question}`;
        const run: ControlledRun = {
          answer,
          assistantId,
          buffer: [],
          consumers: new Set(),
          humanId,
          question,
          state: "active",
          streamId,
          threadId,
        };
        runsByThread.set(threadId, run);
        runsByStream.set(streamId, run);
        state.messagesByThread[threadId] = canonicalBase;
        log.startRequests.push({ streamId, threadId });
        publishThreadObservation(threadId);

        response.writeHead(200, streamHeaders(streamId));
        attach(run, response);
        append(run, [
          event({
            type: "start",
            messageId: assistantId,
            messageMetadata: {
              citation_context: {
                current_pdf_document_id: DOC_INDEXED_ID,
              },
            },
          }),
          event({ type: "text-start", id: `text-${assistantId}` }),
          event({
            type: "text-delta",
            id: `text-${assistantId}`,
            delta: `Retained answer for `,
          }),
        ]);
        return;
      }

      if (retainedMatch) {
        const threadId = decodeURIComponent(retainedMatch[1]!);
        const streamId = decodeURIComponent(retainedMatch[2]!);
        const run = runsByStream.get(streamId);
        if (request.method === "GET") {
          log.resumeRequests.push({ streamId, threadId });
          if (!run || run.threadId !== threadId || run.state !== "active") {
            // A terminal 204 makes canonical SQL history authoritative.
            response.writeHead(204, { "access-control-allow-origin": "*" });
            response.end();
            return;
          }
          const cursorValue = url.searchParams.get("cursor");
          const cursor =
            cursorValue === null ? Number.NaN : Number(cursorValue);
          let retainedOffset = 0;
          let startIndex = 0;
          while (startIndex < run.buffer.length && retainedOffset < cursor) {
            retainedOffset += run.buffer[startIndex]!.byteLength;
            startIndex += 1;
          }
          if (
            !Number.isSafeInteger(cursor) ||
            cursor < 0 ||
            retainedOffset !== cursor
          ) {
            response.writeHead(422, {
              "access-control-allow-origin": "*",
              "content-type": "application/json",
            });
            response.end(
              JSON.stringify({
                error: {
                  code: "chat_stream_cursor_invalid",
                  details: {},
                  message: "Chat stream cursor is invalid.",
                  request_id: "fixture-request",
                },
              }),
            );
            return;
          }
          response.writeHead(200, streamHeaders());
          attach(run, response, startIndex);
          return;
        }
      }

      if (request.method === "DELETE" && activeStreamMatch) {
        const threadId = decodeURIComponent(activeStreamMatch[1]!);
        const run = runsByThread.get(threadId);
        if (run) {
          log.stopRequests.push({ streamId: run.streamId, threadId });
        }
        // Production Stop is addressed by thread, not by a browser-retained
        // stream ID. This controlled active branch fixes the Stop-wins outcome.
        if (run?.state === "active") {
          run.state = "stopped";
          publishThreadObservation(threadId);
          endConsumers(run);
        }
        response.writeHead(204, { "access-control-allow-origin": "*" });
        response.end();
        return;
      }

      if (request.method === "GET" && observationMatch) {
        const threadId = decodeURIComponent(observationMatch[1]!);
        if (!findThread(state, threadId)) {
          response.writeHead(404, { "content-type": "text/plain" });
          response.end("Thread not found");
          return;
        }
        response.writeHead(200, {
          "access-control-allow-origin": "*",
          "cache-control": "no-cache",
          "content-type": "text/event-stream",
        });
        const publishObservation = () => {
          if (response.destroyed || response.writableEnded) return;
          const latestRun = runsByThread.get(threadId);
          const activity = latestRun?.state === "active" ? "running" : "idle";
          log.observationSamples.push({ activity, threadId });
          response.write(
            event({
              activity,
              canonical_revision: canonicalHistoryFixtureRevision(
                state,
                threadId,
              ),
            }),
          );
        };
        const publishers =
          observationPublishersByThread.get(threadId) ?? new Set<() => void>();
        publishers.add(publishObservation);
        observationPublishersByThread.set(threadId, publishers);
        let cleanedUp = false;
        const observationResponse: ObservationResponseOwner = {
          async end() {
            if (cleanedUp) return;
            if (response.destroyed || response.writableFinished) {
              cleanup();
              return;
            }
            await new Promise<void>((resolve) => {
              const settle = () => {
                response.off("close", settle);
                response.off("finish", settle);
                resolve();
              };
              response.once("close", settle);
              response.once("finish", settle);
              response.end();
            });
            cleanup();
          },
        };
        const cleanup = () => {
          if (cleanedUp) return;
          cleanedUp = true;
          publishers.delete(publishObservation);
          if (publishers.size === 0) {
            observationPublishersByThread.delete(threadId);
          }
          observationResponses.delete(observationResponse);
        };
        observationResponses.add(observationResponse);
        request.once("aborted", cleanup);
        response.once("close", cleanup);
        publishObservation();
        return;
      }

      response.writeHead(404, { "content-type": "text/plain" });
      response.end("Unknown controlled lifecycle route");
    } catch (error) {
      response.writeHead(500, { "content-type": "text/plain" });
      response.end(error instanceof Error ? error.message : "Fixture failure");
    }
  });
  server.listen(0, "127.0.0.1");
  await once(server, "listening");
  const address = server.address() as AddressInfo;
  const apiOrigin = `http://127.0.0.1:${address.port}`;
  const onPageResponse = (pageResponse: PlaywrightResponse) => {
    const url = new URL(pageResponse.url());
    if (url.origin !== API_ORIGIN && url.origin !== apiOrigin) return;
    const observationMatch =
      /^\/api\/v1\/chat\/threads\/([^/]+)\/observation$/.exec(url.pathname);
    if (!observationMatch) return;
    log.observationResponseHeaders.push({
      threadId: decodeURIComponent(observationMatch[1]!),
    });
  };
  page.on("response", onPageResponse);

  function complete(threadId: string): void {
    const run = runsByThread.get(threadId);
    if (!run || run.state !== "active") return;
    append(run, [
      event({
        type: "text-delta",
        id: `text-${run.assistantId}`,
        delta: run.question,
      }),
      event({ type: "text-end", id: `text-${run.assistantId}` }),
      event({
        type: "tool-input-available",
        toolCallId: `tool-${run.streamId}`,
        toolName: "retrieve_project_context",
        input: { summary: "Query: lifecycle documents" },
        title: "Lifecycle documents",
      }),
      event({
        type: "tool-output-available",
        toolCallId: `tool-${run.streamId}`,
        output: null,
      }),
      event({
        type: "data-rag-sources",
        id: `tool-${run.streamId}`,
        data: {
          sources: [
            {
              citationId: `${DOC_INDEXED_ID}:chunk:lifecycle-source`,
              sourceRef: "lifecycle-source",
              documentId: DOC_INDEXED_ID,
              title: "Indexed Paper",
              chunkId: "lifecycle-source",
              regions: [
                { page_index: 0, rect: { x0: 1, y0: 2, x1: 3, y1: 4 } },
              ],
              snippet: "Retained lifecycle source",
              companions: [],
            },
          ],
        },
      }),
      event({
        type: "data-statement-mention-annotations",
        data: { occurrences: [] },
      }),
      event({ type: "finish", finishReason: "stop" }),
      doneEvent(),
    ]);
    run.state = "completed";
    const canonicalBase = state.messagesByThread[threadId] ?? [];
    state.messagesByThread[threadId] = [
      ...canonicalBase,
      canonicalAssistant(run),
    ];
    recordCanonicalHistoryFixtureReplacement(state, threadId);
    state.anchorsByDocument[DOC_INDEXED_ID] = [
      ...(state.anchorsByDocument[DOC_INDEXED_ID] ?? []),
      persistedAnchor(run),
    ];
    publishThreadObservation(threadId);
    endConsumers(run);
  }

  function lose(threadId: string): void {
    const run = runsByThread.get(threadId);
    if (!run || run.state !== "active") return;
    run.state = "lost";
    publishThreadObservation(threadId);
    endConsumers(run);
  }

  const deleteThread = (threadId: string): void => {
    const run = runsByThread.get(threadId);
    if (run?.state === "active") {
      log.deleteOrder.push(`settle:${threadId}`);
      run.state = "stopped";
      publishThreadObservation(threadId);
      endConsumers(run);
    }
    const thread = findThread(state, threadId);
    if (!thread) return;
    const threads = state.threadsByProject[thread.project_id] ?? [];
    const index = threads.findIndex((candidate) => candidate.id === threadId);
    if (index >= 0) threads.splice(index, 1);
    delete state.messagesByThread[threadId];
    log.deleteOrder.push(`delete:${threadId}`);
  };

  try {
    await installMockApi(
      page,
      [
        async (context) => {
          const messagesMatch = matchApiRoute(
            context,
            apiRoutes.listChatThreadMessages,
          );
          if (!messagesMatch) return false;
          const threadId = messagesMatch.threadId;
          const before = context.url.searchParams.get("before");
          const messages = state.messagesByThread[threadId];
          if (!findThread(state, threadId) && !messages) {
            log.staleMessageRequests.push({
              before,
              reason: "thread-missing",
              threadId,
            });
            if (missingMessageFailureThreads.has(threadId)) {
              await fulfillJson(context.route, {
                canonical_revision: 0,
                has_more: false,
                messages: [],
                next_cursor: null,
              });
              return true;
            }
            missingMessageFailureThreads.add(threadId);
          } else if (
            before &&
            !messages?.some((message) => message.id === before)
          ) {
            log.staleMessageRequests.push({
              before,
              reason: "cursor-missing",
              threadId,
            });
          } else if (before) {
            log.staleMessageRequests.push({
              before,
              reason: "canonical-tail",
              threadId,
            });
          }
          return false;
        },
        async (context) => {
          if (
            matchApiRoute(context, apiRoutes.streamChatResponse) ||
            matchApiRoute(context, apiRoutes.resumeChatResponseStream) ||
            matchApiRoute(context, apiRoutes.stopActiveChatResponseStream) ||
            matchApiRoute(context, apiRoutes.observeChatThread)
          ) {
            await context.route.continue({
              url: new URL(
                `${context.url.pathname}${context.url.search}`,
                apiOrigin,
              ).href,
            });
            return true;
          }
          const deleteMatch = matchApiRoute(
            context,
            apiRoutes.deleteProjectChatThread,
          );
          if (!deleteMatch) return false;
          deleteThread(deleteMatch.threadId);
          await fulfillNoContent(context.route);
          return true;
        },
        ...projectHandlers(state),
        ...documentHandlers(state),
        ...threadHandlers(state),
        ...chatHandlers(state),
        ...chatAnchorHandlers(state),
        ...statementHandlers(state),
        ...settingsHandlers(),
      ],
      undefined,
    );
  } catch (error) {
    page.off("response", onPageResponse);
    await closeServer(server);
    throw error;
  }

  return {
    async close() {
      page.off("response", onPageResponse);
      for (const run of runsByThread.values()) {
        if (run.state === "active") run.state = "stopped";
        endConsumers(run);
      }
      await Promise.all(
        [...observationResponses].map((observation) => observation.end()),
      );
      await closeServer(server);
    },
    complete,
    completeDuringNextDetach(threadId) {
      detachActions.set(threadId, "complete");
    },
    deleteThread,
    lose,
    loseDuringNextDetach(threadId) {
      detachActions.set(threadId, "lose");
    },
    log,
    run(threadId) {
      const run = runsByThread.get(threadId);
      return run
        ? {
            assistantId: run.assistantId,
            humanId: run.humanId,
            streamId: run.streamId,
          }
        : undefined;
    },
    runState(threadId) {
      return runsByThread.get(threadId)?.state;
    },
    state,
  };
}

async function closeServer(server: Server): Promise<void> {
  if (!server.listening) return;
  const closed = once(server, "close");
  server.close();
  await closed;
}

import type { Request, Route } from "@playwright/test";
import { z } from "zod";

import type {
  ActiveSelectionRequest,
  ChatMessageRead,
  ChatRunRequest,
  DocumentChatAnchorRead,
} from "../../../src/lib/api-client/types.gen";
import {
  corsHeaders,
  errorResponse,
  fulfillJson,
  type MockApiHandler,
} from "../api-core";
import { apiRoutes, matchApiRoute } from "../api-routes";
import {
  DOC_INDEXED_ID,
  findThread,
  markdownVerificationResponse,
  MESSAGE_ASSISTANT_ID,
  MESSAGE_HUMAN_ID,
  MESSAGE_STREAMED_ID,
  now,
  type SidebarWorkflowState,
} from "./state";

const nonNegativeIntegerSchema = z.number().int().min(0);
const finiteNumberSchema = z.number().finite();
const nullableStringSchema = z.string().nullable();
const nullableNonNegativeIntegerSchema = nonNegativeIntegerSchema.nullable();

const selectionOffsetRangeSchema = z
  .object({
    end: nullableNonNegativeIntegerSchema,
    start: nullableNonNegativeIntegerSchema,
  })
  .strict()
  .refine(
    ({ end, start }) =>
      (end === null && start === null) ||
      (end !== null && start !== null && end > start),
  );

const selectionMarkdownLocationSchema = z
  .object({
    end_line: nullableNonNegativeIntegerSchema,
    end_offset: nullableNonNegativeIntegerSchema,
    start_line: nullableNonNegativeIntegerSchema,
    start_offset: nullableNonNegativeIntegerSchema,
  })
  .strict();

const selectionStatementSchema = z
  .object({
    author_label: nullableStringSchema.optional(),
    coverage: finiteNumberSchema.nullable().optional(),
    labels: z.array(z.record(z.unknown())).optional(),
    markdown_location: selectionMarkdownLocationSchema.optional(),
    matched_parts: z.array(z.string()).optional(),
    name: z.string(),
    proof_markdown_location: selectionMarkdownLocationSchema.optional(),
    reference_names: z.array(z.string()).optional(),
    references: z.array(z.number().int()).optional(),
    statement_index: z.number().int(),
    statement_type: nullableStringSchema.optional(),
    system_number: nullableStringSchema.optional(),
    used_by: z.array(z.number().int()).optional(),
    used_by_names: z.array(z.string()).optional(),
  })
  .strict();

const selectionRectSchema = z
  .object({
    x0: finiteNumberSchema,
    x1: finiteNumberSchema,
    y0: finiteNumberSchema,
    y1: finiteNumberSchema,
  })
  .strict()
  .refine(({ x0, x1, y0, y1 }) => x1 > x0 && y1 > y0);

const selectionExpansionSchema = z
  .object({
    expanded_offsets: selectionOffsetRangeSchema,
    expanded_statement_indices: z.array(nonNegativeIntegerSchema),
    expanded_statement_names: z.array(z.string()).optional(),
    original_offsets: selectionOffsetRangeSchema,
    threshold: finiteNumberSchema,
  })
  .strict();

const selectionResolutionMethodSchema = z.enum([
  "alignment",
  "alignment_mixed",
  "raw_pdf_text",
  "alignment_statement_expanded",
  "alignment_mixed_statement_expanded",
  "raw_pdf_text_statement_expanded",
]);

const selectionDebugMetricsSchema = z
  .object({
    expanded_statement_indices: z.array(nonNegativeIntegerSchema).optional(),
    fell_back_to_raw: z.boolean().optional(),
    final_resolution_method: selectionResolutionMethodSchema.optional(),
    has_source_offsets: z.boolean().optional(),
    mapped_line_count: nonNegativeIntegerSchema.optional(),
    partial_line_expanded: z.boolean().optional(),
    partial_line_expansion_count: nonNegativeIntegerSchema.optional(),
    preserved_raw_edges: z.boolean().optional(),
    raw_line_count: nonNegativeIntegerSchema.optional(),
    raw_text_length: nonNegativeIntegerSchema.optional(),
    resolution_method: selectionResolutionMethodSchema.optional(),
    resolved_text_length: nonNegativeIntegerSchema.optional(),
    selected_line_count: nonNegativeIntegerSchema.optional(),
    selected_page_indices: z.array(nonNegativeIntegerSchema).optional(),
    statement_expanded: z.boolean().optional(),
    text_match_score: finiteNumberSchema.optional(),
  })
  .strict();

const activeSelectionSchema = z
  .object({
    debug_metrics: selectionDebugMetricsSchema.nullable().optional(),
    document_id: z.string().refine((value) => value.trim().length > 0),
    document_title: nullableStringSchema.optional(),
    pages: z
      .array(
        z
          .object({
            page_index: nonNegativeIntegerSchema,
            rects: z.array(selectionRectSchema).min(1),
          })
          .strict(),
      )
      .min(1),
    raw_pdf_text: nullableStringSchema.optional(),
    selection_expansion: selectionExpansionSchema.nullable().optional(),
    sentence_indices: z.array(nonNegativeIntegerSchema).nullable().optional(),
    source_offsets: selectionOffsetRangeSchema.nullable().optional(),
    statements: z.array(selectionStatementSchema).nullable().optional(),
    text: z.string().refine((value) => value.trim().length > 0),
  })
  .strict();

const chatRunRequestSchema = z
  .object({
    agentApiKey: nullableStringSchema.optional(),
    agentBaseUrl: nullableStringSchema.optional(),
    agentModel: nullableStringSchema.optional(),
    agentProvider: nullableStringSchema.optional(),
    agentReasoningEffort: nullableStringSchema.optional(),
    currentPdfDocumentId: nullableStringSchema.optional(),
    currentPdfName: nullableStringSchema.optional(),
    currentPdfPage: z
      .object({
        document_id: z.string().uuid(),
        page_index: nonNegativeIntegerSchema,
        page_number: z.number().int().min(1),
      })
      .strict()
      .nullable()
      .optional(),
    message: z.string(),
    message_id: z.string().uuid(),
    selections: z.array(activeSelectionSchema).max(32),
    workspaceState: z
      .object({
        activeDocumentId: z.string().uuid().nullable(),
        openDocumentIds: z.array(z.string().uuid()),
        pageByDocumentId: z.record(z.string().uuid(), z.number().int().min(1)),
      })
      .strict(),
  })
  .strict()
  .refine(
    ({ selections }) =>
      selections.reduce(
        (total, selection) => total + selection.text.length,
        0,
      ) <= 50_000,
  );

function readChatRunRequest(request: Request): ChatRunRequest | null {
  let value: unknown;
  try {
    value = request.postDataJSON();
  } catch {
    return null;
  }
  const parsed = chatRunRequestSchema.safeParse(value);
  return parsed.success ? (parsed.data as ChatRunRequest) : null;
}

function submittedAnchorId(index: number): string {
  return `66666666-6666-4666-8666-${String(index + 1).padStart(12, "0")}`;
}

function persistSubmittedAnchors(
  state: SidebarWorkflowState,
  threadId: string,
  humanMessageId: string,
  selections: ActiveSelectionRequest[],
): DocumentChatAnchorRead[] {
  return selections.map((selection, selectionIndex) => {
    const anchor: DocumentChatAnchorRead = {
      created_at: now,
      document_id: selection.document_id,
      id: submittedAnchorId(state.log.submittedAnchors.length),
      message_id: humanMessageId,
      pages: selection.pages,
      selected_text: selection.text,
      selection_index: selectionIndex,
      sentence_indices: selection.sentence_indices ?? null,
      source_offsets: selection.source_offsets ?? null,
      thread_id: threadId,
      updated_at: now,
    };
    state.log.submittedAnchors.push(anchor);
    const documentAnchors =
      state.anchorsByDocument[selection.document_id] ?? [];
    state.anchorsByDocument[selection.document_id] = [
      ...documentAnchors,
      anchor,
    ];
    return anchor;
  });
}

function threadMessages(threadId: string): ChatMessageRead[] {
  return [
    {
      content: "What does Lemma 1 say?",
      created_at: now,
      id: MESSAGE_HUMAN_ID,
      metadata_json: null,
      role: "human",
      thread_id: threadId,
      updated_at: now,
    },
    {
      content: `Existing answer cites [source:${DOC_INDEXED_ID}:statement:0] with sources.`,
      created_at: now,
      id: MESSAGE_ASSISTANT_ID,
      metadata_json: {
        citation_context: { current_pdf_document_id: DOC_INDEXED_ID },
        ui_parts: [
          {
            data: {
              sources: [
                {
                  chunkId: "chunk_001",
                  citationId: `${DOC_INDEXED_ID}:chunk:chunk_001`,
                  documentId: DOC_INDEXED_ID,
                  documentTitle: "Indexed Paper",
                  line_regions: [{ bbox_2d: [1, 2, 3, 4], page_index: 0 }],
                  markdownEndLine: 3,
                  markdownStartLine: 1,
                  pageIndices: [0],
                  pdf_regions: [],
                  snippet: "A cited passage.",
                  sourceId: `${DOC_INDEXED_ID}:chunk:chunk_001`,
                  title: "Indexed Paper chunk 1",
                },
              ],
              toolCallId: "call-rag",
            },
            id: "call-rag",
            type: "data-rag-sources",
          },
        ],
      },
      role: "ai",
      thread_id: threadId,
      updated_at: now,
    },
  ];
}

function canonicalMessages(
  state: SidebarWorkflowState,
  threadId: string,
): ChatMessageRead[] {
  const messages = state.messagesByThread[threadId];
  if (messages) return messages;
  const initial = threadMessages(threadId);
  state.messagesByThread[threadId] = initial;
  return initial;
}

function runStatus(state: SidebarWorkflowState, threadId: string) {
  const messages = canonicalMessages(state, threadId);
  const human = [...messages]
    .reverse()
    .find((message) => message.role === "human");
  const assistant = [...messages]
    .reverse()
    .find((message) => message.role === "ai");
  const running = state.runningThreadIds.has(threadId);
  return {
    activeRunId: running ? `run-${threadId}` : null,
    activity: running ? "running" : "idle",
    error: null,
    regeneration: running
      ? { availability: "unavailable" }
      : human
        ? {
            availability: "eligible",
            target: {
              humanMessageId: human.id,
              expectedAssistantMessageId: assistant?.id ?? null,
            },
          }
        : { availability: "ineligible" },
    threadId,
  };
}

async function fulfillThreadEvents(
  route: Route,
  state: SidebarWorkflowState,
  threadId: string,
) {
  const current = runStatus(state, threadId);
  await route.fulfill({
    body: [
      `event: thread.run.status\ndata: ${JSON.stringify({ type: "thread.run.status", ...current })}\n\n`,
      `event: thread.messages.changed\ndata: ${JSON.stringify({ type: "thread.messages.changed", threadId })}\n\n`,
    ].join(""),
    headers: { ...corsHeaders, "content-type": "text/event-stream" },
    status: 200,
  });
}

function commitAssistantAfterDelay(
  state: SidebarWorkflowState,
  threadId: string,
  canonicalBase: ChatMessageRead[],
  text: string,
  delay: number,
) {
  setTimeout(() => {
    if (state.stoppedThreadIds.has(threadId)) return;
    state.messagesByThread[threadId] = [
      ...canonicalBase.filter((message) => message.id !== MESSAGE_STREAMED_ID),
      {
        content: text,
        created_at: now,
        id: MESSAGE_STREAMED_ID,
        metadata_json: null,
        role: "ai",
        thread_id: threadId,
        updated_at: now,
      },
    ];
    state.runningThreadIds.delete(threadId);
  }, delay);
}

export function chatHandlers(state: SidebarWorkflowState): MockApiHandler[] {
  return [
    async (context) => {
      const { request, route } = context;
      const messagesMatch = matchApiRoute(
        context,
        apiRoutes.listChatThreadMessages,
      );
      if (messagesMatch) {
        if (!findThread(state, messagesMatch.threadId)) {
          await fulfillJson(
            route,
            errorResponse("thread_not_found", "Thread not found."),
            404,
          );
          return true;
        }
        await fulfillJson(
          route,
          canonicalMessages(state, messagesMatch.threadId),
        );
        return true;
      }

      const eventsMatch = matchApiRoute(
        context,
        apiRoutes.observeChatThreadEvents,
      );
      if (eventsMatch) {
        await fulfillThreadEvents(route, state, eventsMatch.threadId);
        return true;
      }

      const startMatch = matchApiRoute(context, apiRoutes.startChatRun);
      if (startMatch) {
        const thread = findThread(state, startMatch.threadId);
        if (!thread) {
          await fulfillJson(
            route,
            errorResponse("thread_not_found", "Thread not found."),
            404,
          );
          return true;
        }
        const body = readChatRunRequest(request);
        if (!body) {
          await fulfillJson(
            route,
            errorResponse(
              "invalid_chat_run_request",
              "The browser fixture requires a canonical plural chat run request.",
            ),
            422,
          );
          return true;
        }
        const projectDocumentIds = new Set(
          (state.documentsByProject[thread.project_id] ?? []).map(
            (document) => document.id,
          ),
        );
        const foreignSelection = body.selections.find(
          (selection) => !projectDocumentIds.has(selection.document_id),
        );
        if (foreignSelection) {
          await fulfillJson(
            route,
            errorResponse(
              "selection_document_not_found",
              `Unknown selection document ${foreignSelection.document_id}.`,
            ),
            422,
          );
          return true;
        }
        state.log.startBodies.push(body);
        const message = body.message;
        const humanMessageId = body.message_id;
        thread.workspaceState = {
          ...body.workspaceState,
          schemaVersion: 1,
        };
        state.stoppedThreadIds.delete(startMatch.threadId);
        state.runningThreadIds.add(startMatch.threadId);
        persistSubmittedAnchors(
          state,
          startMatch.threadId,
          humanMessageId,
          body.selections,
        );
        state.messagesByThread[startMatch.threadId] = [
          ...canonicalMessages(state, startMatch.threadId),
          {
            content: message,
            created_at: now,
            id: humanMessageId,
            metadata_json:
              body.selections.length > 0
                ? { selections: body.selections }
                : null,
            role: "human",
            thread_id: startMatch.threadId,
            updated_at: now,
          },
        ];
        commitAssistantAfterDelay(
          state,
          startMatch.threadId,
          canonicalMessages(state, startMatch.threadId),
          message.includes("Markdown verification")
            ? markdownVerificationResponse()
            : `Streamed answer for ${message}`,
          message.includes("Slow") ? 1500 : 10,
        );
        await fulfillJson(
          route,
          { humanMessageId, threadId: startMatch.threadId },
          202,
        );
        return true;
      }

      const regenerateMatch = matchApiRoute(
        context,
        apiRoutes.regenerateChatResponse,
      );
      if (regenerateMatch) {
        const messages = canonicalMessages(state, regenerateMatch.threadId);
        const human = messages.find(
          (message) =>
            message.role === "human" &&
            message.id === regenerateMatch.humanMessageId,
        );
        if (!human) {
          await fulfillJson(
            route,
            errorResponse("message_not_found", "Message not found."),
            404,
          );
          return true;
        }
        state.log.regenerateBodies.push(request.postDataJSON());
        state.runningThreadIds.add(regenerateMatch.threadId);
        const humanIndex = messages.indexOf(human);
        commitAssistantAfterDelay(
          state,
          regenerateMatch.threadId,
          messages.slice(0, humanIndex + 1),
          "Regenerated answer",
          10,
        );
        await fulfillJson(
          route,
          {
            humanMessageId: regenerateMatch.humanMessageId,
            threadId: regenerateMatch.threadId,
          },
          202,
        );
        return true;
      }

      const editMatch = matchApiRoute(context, apiRoutes.editChatMessage);
      if (editMatch) {
        const messages = canonicalMessages(state, editMatch.threadId);
        const humanIndex = messages.findIndex(
          (message) =>
            message.role === "human" && message.id === editMatch.humanMessageId,
        );
        if (humanIndex < 0) {
          await fulfillJson(
            route,
            errorResponse("message_not_found", "Message not found."),
            404,
          );
          return true;
        }
        const body = request.postDataJSON() as { message?: string };
        state.log.editBodies.push(body);
        const human = {
          ...messages[humanIndex],
          content: body.message ?? messages[humanIndex].content,
          updated_at: now,
        };
        state.runningThreadIds.add(editMatch.threadId);
        commitAssistantAfterDelay(
          state,
          editMatch.threadId,
          [...messages.slice(0, humanIndex), human],
          "Edited answer",
          10,
        );
        await fulfillJson(
          route,
          {
            humanMessageId: editMatch.humanMessageId,
            threadId: editMatch.threadId,
          },
          202,
        );
        return true;
      }

      const stopMatch = matchApiRoute(context, apiRoutes.stopCurrentChatRun);
      if (stopMatch) {
        state.log.stopRequests.push(stopMatch.threadId);
        state.stoppedThreadIds.add(stopMatch.threadId);
        state.runningThreadIds.delete(stopMatch.threadId);
        await route.fulfill({ body: "", status: 204 });
        return true;
      }

      return false;
    },
  ];
}

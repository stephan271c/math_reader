import type {
  ActiveSelectionRequest,
  ChatAssistantHistoryMessageRead,
  ChatHumanHistoryMessageRead,
  ChatStreamRequest,
  PublicChatSelection,
} from "../../../src/lib/api-client/types.gen";
import type { ChatAnchorOverlayRead } from "../../../src/lib/api/backend";
import { zChatAnnotation } from "../../../src/lib/api-client/zod.gen";
import {
  corsHeaders,
  errorResponse,
  fulfillJson,
  fulfillNoContent,
  type MockApiHandler,
} from "../api-core";
import { apiRoutes, matchApiRoute } from "../api-routes";
import {
  canonicalHistoryFixtureRevision,
  initializeCanonicalHistoryFixture,
  recordCanonicalHistoryFixtureReplacement,
} from "../canonical-chat-history";
import {
  DOC_INDEXED_ID,
  findThread,
  markdownVerificationResponse,
  MESSAGE_ASSISTANT_ID,
  MESSAGE_HUMAN_ID,
  type SidebarWorkflowState,
} from "./state";

export type ChatHandlerOptions = Readonly<{
  delayedSubmit?: Readonly<{
    text: string;
    until: Promise<void>;
  }>;
}>;

function submittedAnchorId(index: number): string {
  return `66666666-6666-4666-8666-${String(index + 1).padStart(12, "0")}`;
}

function persistSubmittedAnchors(
  state: SidebarWorkflowState,
  threadId: string,
  humanMessageId: string,
  selections: ActiveSelectionRequest[],
): void {
  selections.forEach((selection, selectionIndex) => {
    state.log.submittedAnchors.push({
      document_id: selection.document_id,
      message_id: humanMessageId,
      selected_text: selection.text,
      selection_index: selectionIndex,
      thread_id: threadId,
    });
    const highlightsByDocument =
      state.selectionHighlightsByThreadDocument[threadId] ?? {};
    highlightsByDocument[selection.document_id] = [
      ...(highlightsByDocument[selection.document_id] ?? []),
      ...selection.pages.flatMap((page) =>
        page.rects.map((rect) => ({ page_index: page.page_index, rect })),
      ),
    ];
    state.selectionHighlightsByThreadDocument[threadId] = highlightsByDocument;
  });
  const alreadyAnchored = Object.values(state.anchorsByDocument).some(
    (anchors) => anchors?.some((anchor) => anchor.thread_id === threadId),
  );
  const firstSelection = selections[0];
  const firstPage = firstSelection?.pages[0];
  const firstRect = firstPage?.rects[0];
  if (alreadyAnchored || !firstSelection || !firstPage || !firstRect) return;
  const anchor: ChatAnchorOverlayRead = {
    id: submittedAnchorId(state.log.submittedAnchors.length),
    pages: [{ page_index: firstPage.page_index, rect: firstRect }],
    preview: Array.from(firstSelection.text).slice(0, 80).join(""),
    thread_id: threadId,
  };
  state.anchorsByDocument[firstSelection.document_id] = [
    ...(state.anchorsByDocument[firstSelection.document_id] ?? []),
    anchor,
  ];
  state.log.stableAnchors.push(anchor);
}

type HistoryMessage =
  ChatHumanHistoryMessageRead | ChatAssistantHistoryMessageRead;

function initialThreadMessages(_threadId: string): HistoryMessage[] {
  const assistantText = `Existing answer cites [source:${DOC_INDEXED_ID}:statement:0] with sources.`;
  return [
    {
      id: MESSAGE_HUMAN_ID,
      parts: [
        {
          id: `${MESSAGE_HUMAN_ID}:text:0`,
          type: "text",
          text: "What does Lemma 1 say?",
          state: "done",
        },
      ],
      role: "human",
    },
    {
      activity_duration_ms: 5_000,
      citation_context: { current_pdf_document_id: DOC_INDEXED_ID },
      id: MESSAGE_ASSISTANT_ID,
      parts: [
        {
          id: `${MESSAGE_ASSISTANT_ID}:reasoning:0`,
          type: "reasoning",
          text: "I checked the statement in the indexed paper.",
          duration_ms: 5_000,
          state: "done",
        },
        {
          id: `${MESSAGE_ASSISTANT_ID}:text:0`,
          type: "text",
          text: assistantText,
          state: "done",
        },
        {
          id: `${MESSAGE_ASSISTANT_ID}:annotations:0`,
          type: "data-statement-mention-annotations",
          data: {
            occurrences: [
              {
                text_part_id: `${MESSAGE_ASSISTANT_ID}:text:0`,
                start_utf16: 0,
                end_utf16: "Existing answer".length,
                overlap_group: null,
                statement_index: 0,
                statement_name: "Lemma 1",
                snippet: null,
              },
            ],
          },
        },
      ],
      role: "ai",
    },
  ];
}

function canonicalMessages(
  state: SidebarWorkflowState,
  threadId: string,
): HistoryMessage[] {
  const existing = state.messagesByThread[threadId];
  if (existing) return existing;
  const messages = initialThreadMessages(threadId);
  state.messagesByThread[threadId] = messages;
  initializeCanonicalHistoryFixture(state, threadId, 2);
  return messages;
}

function submittedText(body: ChatStreamRequest): string {
  return body.command === "regenerate" ? "" : body.text;
}

function publicSelections(
  state: SidebarWorkflowState,
  selections: ActiveSelectionRequest[],
): PublicChatSelection[] {
  return selections.map(
    ({ document_id, pages, text, selected_text, comment }) => ({
      document_id,
      document_title:
        Object.values(state.documentsByProject)
          .flatMap((documents) => documents ?? [])
          .find((document) => document.id === document_id)?.title ?? null,
      pages,
      text,
      selected_text: selected_text ?? text,
      comment: comment ?? null,
    }),
  );
}

function uiMessageStream(messageId: string, text: string): string {
  const chunks = [
    { type: "start", messageId },
    { type: "text-start", id: "text-1" },
    { type: "text-delta", id: "text-1", delta: text },
    { type: "text-end", id: "text-1" },
    { type: "finish", finishReason: "stop" },
  ];
  return `${chunks.map((chunk) => `data: ${JSON.stringify(chunk)}\n\n`).join("")}data: [DONE]\n\n`;
}

export function chatHandlers(
  state: SidebarWorkflowState,
  options: ChatHandlerOptions = {},
): MockApiHandler[] {
  return [
    async (context) => {
      const contextMatch = context.path.match(
        /^\/api\/v1\/chat\/threads\/([^/]+)\/context$/,
      );
      if (context.method === "GET" && contextMatch) {
        await fulfillJson(context.route, {
          canonical_revision: canonicalHistoryFixtureRevision(
            state,
            contextMatch[1]!,
          ),
          provider_slug: context.url.searchParams.get("providerSlug"),
          reason: "accounting_unavailable",
          remote_model_id: context.url.searchParams.get("remoteModelId"),
          status: "unavailable",
          thread_id: contextMatch[1],
        });
        return true;
      }
      const stopMatch = matchApiRoute(
        context,
        apiRoutes.stopActiveChatResponseStream,
      );
      if (stopMatch) {
        if (!findThread(state, stopMatch.threadId)) {
          await fulfillJson(
            context.route,
            errorResponse("thread_not_found", "Thread not found."),
            404,
          );
          return true;
        }
        state.log.stopRequests.push(stopMatch.threadId);
        state.runningThreadIds.delete(stopMatch.threadId);
        state.stoppedThreadIds.add(stopMatch.threadId);
        await fulfillNoContent(context.route);
        return true;
      }

      const messagesMatch = matchApiRoute(
        context,
        apiRoutes.listChatThreadMessages,
      );
      if (messagesMatch) {
        if (
          !findThread(state, messagesMatch.threadId) &&
          !state.messagesByThread[messagesMatch.threadId]
        ) {
          await fulfillJson(
            context.route,
            errorResponse("thread_not_found", "Thread not found."),
            404,
          );
          return true;
        }
        const before = context.url.searchParams.get("before");
        state.log.messageRequests.push({
          before,
          threadId: messagesMatch.threadId,
        });
        const messages = canonicalMessages(state, messagesMatch.threadId);
        const cursorIndex = before
          ? messages.findIndex((message) => message.id === before)
          : messages.length;
        if (before && cursorIndex < 0) {
          await fulfillJson(
            context.route,
            errorResponse(
              "message_cursor_not_found",
              "Message cursor not found in this thread.",
            ),
            404,
          );
          return true;
        }
        const limit = Number(context.url.searchParams.get("limit") ?? "50");
        const available = messages.slice(0, cursorIndex);
        const page = available.slice(-limit);
        await fulfillJson(context.route, {
          canonical_revision: canonicalHistoryFixtureRevision(
            state,
            messagesMatch.threadId,
          ),
          has_more: page.length < available.length,
          messages: page,
          next_cursor:
            page.length < available.length ? (page[0]?.id ?? null) : null,
        });
        return true;
      }

      const streamMatch = matchApiRoute(context, apiRoutes.streamChatResponse);
      if (!streamMatch) return false;
      const thread = findThread(state, streamMatch.threadId);
      if (!thread) {
        await fulfillJson(
          context.route,
          errorResponse("thread_not_found", "Thread not found."),
          404,
        );
        return true;
      }

      const body = context.request.postDataJSON() as ChatStreamRequest;
      const messages = canonicalMessages(state, streamMatch.threadId);
      let canonicalBase = messages;
      let answer = "Regenerated answer";
      let delayResponse = false;

      if (body.command !== "regenerate") {
        if (
          body.command === "submit" &&
          body.chat_annotations?.some(
            (annotation) => !zChatAnnotation.safeParse(annotation).success,
          )
        ) {
          await fulfillJson(
            context.route,
            errorResponse(
              "invalid_chat_annotation",
              "Chat annotations must use the public request shape.",
            ),
            422,
          );
          return true;
        }
        const selections =
          body.command === "submit" ? (body.selections ?? []) : [];
        const projectDocumentIds = new Set(
          (state.documentsByProject[thread.project_id] ?? []).map(
            (document) => document.id,
          ),
        );
        const foreignSelection = selections.find(
          (selection) => !projectDocumentIds.has(selection.document_id),
        );
        if (foreignSelection) {
          await fulfillJson(
            context.route,
            errorResponse(
              "selection_document_not_found",
              `Unknown selection document ${foreignSelection.document_id}.`,
            ),
            422,
          );
          return true;
        }
        const text = submittedText(body);
        delayResponse = text === options.delayedSubmit?.text;
        const targetId =
          body.command === "edit" ? body.targetMessageId : undefined;
        const targetIndex = targetId
          ? messages.findIndex((message) => message.id === targetId)
          : -1;
        const originalHuman =
          targetIndex >= 0 ? messages[targetIndex] : undefined;
        const savedSelections =
          body.command === "edit" && originalHuman?.role === "human"
            ? originalHuman.selections
            : publicSelections(state, selections);
        const chatAnnotations =
          body.command === "submit"
            ? (body.chat_annotations ?? []).map(
                ({
                  id,
                  source_message_id,
                  source_role,
                  selected_text,
                  comment,
                  locator,
                }) => ({
                  id,
                  source_message_id,
                  source_role,
                  selected_text,
                  comment: comment ?? null,
                  locator,
                }),
              )
            : originalHuman?.role === "human"
              ? originalHuman.chat_annotations
              : undefined;
        const submittedHumanId = `55555555-5555-4555-8555-${String(
          state.log.startBodies.length + state.log.editBodies.length + 1,
        ).padStart(12, "0")}`;
        const human: ChatHumanHistoryMessageRead = {
          id: targetId ?? submittedHumanId,
          parts: [
            {
              id: `${targetId ?? submittedHumanId}:text:0`,
              state: "done",
              text,
              type: "text",
            },
          ],
          role: "human",
          ...(savedSelections?.length ? { selections: savedSelections } : {}),
          ...(chatAnnotations?.length
            ? { chat_annotations: chatAnnotations }
            : {}),
        };
        canonicalBase =
          targetIndex >= 0
            ? [...messages.slice(0, targetIndex), human]
            : [...messages, human];
        state.messagesByThread[streamMatch.threadId] = canonicalBase;
        recordCanonicalHistoryFixtureReplacement(state, streamMatch.threadId);
        thread.workspaceState = {
          ...body.workspaceState!,
        };
        persistSubmittedAnchors(
          state,
          streamMatch.threadId,
          human.id,
          selections,
        );
        if (targetId) {
          state.log.editBodies.push(body);
          answer = "Edited answer";
        } else {
          state.log.startBodies.push(body);
          answer = text.includes("Markdown verification")
            ? markdownVerificationResponse()
            : `Streamed answer for ${text}`;
        }
      } else {
        const lastHuman = messages.findLast(
          (message) => message.role === "human",
        );
        const currentAssistant =
          messages.at(-1)?.role === "ai" ? messages.at(-1) : undefined;
        if (
          ![lastHuman?.id, currentAssistant?.id].includes(body.targetMessageId)
        ) {
          await fulfillJson(
            context.route,
            errorResponse(
              "chat_invalid_regeneration",
              "The regeneration message target is stale.",
            ),
            409,
          );
          return true;
        }
        state.log.regenerateBodies.push(body);
        const lastHumanIndex = messages.findLastIndex(
          (message) => message.role === "human",
        );
        canonicalBase = messages.slice(0, lastHumanIndex + 1);
      }

      const assistantMessageId = `44444444-4444-4444-8444-${String(
        state.log.startBodies.length +
          state.log.editBodies.length +
          state.log.regenerateBodies.length +
          100,
      ).padStart(12, "0")}`;
      if (delayResponse) {
        state.runningThreadIds.add(streamMatch.threadId);
        await options.delayedSubmit!.until;
        state.runningThreadIds.delete(streamMatch.threadId);
        if (state.stoppedThreadIds.delete(streamMatch.threadId)) {
          await fulfillNoContent(context.route);
          return true;
        }
      }
      state.messagesByThread[streamMatch.threadId] = [
        ...canonicalBase,
        {
          id: assistantMessageId,
          parts: [
            {
              id: `${assistantMessageId}:text:0`,
              type: "text",
              text: answer,
              state: "done",
            },
          ],
          role: "ai",
        },
      ];
      recordCanonicalHistoryFixtureReplacement(state, streamMatch.threadId);
      await context.route.fulfill({
        body: uiMessageStream(assistantMessageId, answer),
        headers: {
          ...corsHeaders,
          "content-type": "text/event-stream",
          "x-vercel-ai-ui-message-stream": "v1",
        },
        status: 200,
      });
      return true;
    },
  ];
}

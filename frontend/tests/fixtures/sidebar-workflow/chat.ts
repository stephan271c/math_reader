import type {
  ActiveSelectionRequest,
  ChatAssistantHistoryMessageRead,
  ChatHumanHistoryMessageRead,
  ChatStreamRequest,
  PublicChatSelection,
} from "../../../src/lib/api-client/types.gen";
import type { ChatAnchorOverlayRead } from "../../../src/lib/api/backend";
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
  canonicalHistoryFixtureSynchronization,
  initializeCanonicalHistoryFixture,
  recordCanonicalHistoryFixtureReplacement,
} from "../canonical-chat-history";
import {
  DOC_INDEXED_ID,
  findThread,
  markdownVerificationResponse,
  MESSAGE_ASSISTANT_ID,
  MESSAGE_HUMAN_ID,
  now,
  type SidebarWorkflowState,
} from "./state";

export type ChatHandlerOptions = Readonly<{
  delayedSubmit?: Readonly<{
    text: string;
    until: Promise<void>;
  }>;
  failFirstSubmitText?: string;
}>;

function submittedAnchorId(index: number): string {
  return `66666666-6666-4666-8666-${String(index + 1).padStart(12, "0")}`;
}

function unionSelectionRects(
  rects: ActiveSelectionRequest["pages"][number]["rects"],
) {
  const [firstRect, ...rest] = rects;
  if (!firstRect) {
    throw new Error("Submitted selection fixture page has no geometry.");
  }
  return rest.reduce(
    (union, rect) => ({
      x0: Math.min(union.x0, rect.x0),
      y0: Math.min(union.y0, rect.y0),
      x1: Math.max(union.x1, rect.x1),
      y1: Math.max(union.y1, rect.y1),
    }),
    firstRect,
  );
}

function persistSubmittedAnchors(
  state: SidebarWorkflowState,
  threadId: string,
  humanMessageId: string,
  selections: ActiveSelectionRequest[],
): void {
  selections.forEach((selection, selectionIndex) => {
    const anchor: ChatAnchorOverlayRead = {
      id: submittedAnchorId(state.log.submittedAnchors.length),
      pages: selection.pages.map((page) => ({
        page_index: page.page_index,
        rect: unionSelectionRects(page.rects),
      })),
      preview: Array.from(selection.text).slice(0, 80).join(""),
      thread_id: threadId,
    };
    state.log.submittedAnchors.push({
      document_id: selection.document_id,
      message_id: humanMessageId,
      selected_text: selection.text,
      selection_index: selectionIndex,
      thread_id: threadId,
    });
    state.anchorsByDocument[selection.document_id] = [
      ...(state.anchorsByDocument[selection.document_id] ?? []),
      anchor,
    ];
  });
}

type HistoryMessage =
  ChatHumanHistoryMessageRead | ChatAssistantHistoryMessageRead;

function initialThreadMessages(_threadId: string): HistoryMessage[] {
  return [
    {
      id: MESSAGE_HUMAN_ID,
      role: "human",
      text: "What does Lemma 1 say?",
    },
    {
      citation_context: { current_pdf_document_id: DOC_INDEXED_ID },
      id: MESSAGE_ASSISTANT_ID,
      parts: [
        {
          type: "text",
          text: `Existing answer cites [source:${DOC_INDEXED_ID}:statement:0] with sources.`,
          state: "done",
        },
        {
          type: "data-statement-mention-annotations",
          data: { occurrences: [] },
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
  selections: ActiveSelectionRequest[],
): PublicChatSelection[] {
  return selections.map(({ document_id, pages, text }) => ({
    document_id,
    pages,
    text,
  }));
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
  let failedConfiguredSubmit = false;

  return [
    async (context) => {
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

      const syncMatch = matchApiRoute(
        context,
        apiRoutes.syncChatThreadMessages,
      );
      if (syncMatch) {
        const afterRevision = Number(
          context.url.searchParams.get("after_revision") ?? "0",
        );
        const messages = canonicalMessages(state, syncMatch.threadId);
        const synchronization = canonicalHistoryFixtureSynchronization(
          state,
          syncMatch.threadId,
          messages,
          afterRevision,
        );
        if (!synchronization) {
          await fulfillJson(
            context.route,
            errorResponse(
              "chat_history_revision_gap",
              "Chat history revision requires bounded cold hydration.",
            ),
            409,
          );
          return true;
        }
        await fulfillJson(context.route, synchronization);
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
        const submittedHumanId = `55555555-5555-4555-8555-${String(
          state.log.startBodies.length + state.log.editBodies.length + 1,
        ).padStart(12, "0")}`;
        const human: ChatHumanHistoryMessageRead = {
          id: targetId ?? submittedHumanId,
          role: "human",
          ...(selections.length
            ? { selections: publicSelections(selections) }
            : {}),
          text,
        };
        canonicalBase =
          targetIndex >= 0
            ? [...messages.slice(0, targetIndex), human]
            : [...messages, human];
        state.messagesByThread[streamMatch.threadId] = canonicalBase;
        recordCanonicalHistoryFixtureReplacement(
          state,
          streamMatch.threadId,
          targetIndex >= 0
            ? (messages[targetIndex - 1]?.id ?? null)
            : (messages.at(-1)?.id ?? null),
        );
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

        if (
          !targetId &&
          text === options.failFirstSubmitText &&
          !failedConfiguredSubmit
        ) {
          failedConfiguredSubmit = true;
          state.messagesByThread[streamMatch.threadId] = canonicalBase;
          await context.route.fulfill({
            body: `${[
              { type: "start", messageId: `failed-${human.id}` },
              { type: "error", errorText: "Generation failed." },
            ]
              .map((chunk) => `data: ${JSON.stringify(chunk)}\n\n`)
              .join("")}data: [DONE]\n\n`,
            headers: {
              ...corsHeaders,
              "content-type": "text/event-stream",
              "x-resumable-stream-id": `failed-stream-${human.id}`,
              "x-vercel-ai-ui-message-stream": "v1",
            },
            status: 200,
          });
          return true;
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
      state.messagesByThread[streamMatch.threadId] = [
        ...canonicalBase,
        {
          id: assistantMessageId,
          parts: [{ type: "text", text: answer, state: "done" }],
          role: "ai",
        },
      ];
      recordCanonicalHistoryFixtureReplacement(
        state,
        streamMatch.threadId,
        canonicalBase.at(-1)?.id ?? null,
      );
      if (delayResponse) {
        await options.delayedSubmit!.until;
      }
      await context.route.fulfill({
        body: uiMessageStream(assistantMessageId, answer),
        headers: {
          ...corsHeaders,
          "content-type": "text/event-stream",
          "x-resumable-stream-id": `stream-${assistantMessageId}`,
          "x-vercel-ai-ui-message-stream": "v1",
        },
        status: 200,
      });
      return true;
    },
  ];
}

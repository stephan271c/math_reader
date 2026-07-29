import type {
  ActiveSelectionRequest,
  ChatMessageRead,
  ChatStreamRequest,
  DocumentChatAnchorRead,
  PublicChatSelection,
} from "../../../src/lib/api-client/types.gen";
import {
  corsHeaders,
  errorResponse,
  fulfillJson,
  fulfillNoContent,
  type MockApiHandler,
} from "../api-core";
import { apiRoutes, matchApiRoute } from "../api-routes";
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

function persistSubmittedAnchors(
  state: SidebarWorkflowState,
  threadId: string,
  humanMessageId: string,
  selections: ActiveSelectionRequest[],
): void {
  selections.forEach((selection, selectionIndex) => {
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
    state.anchorsByDocument[selection.document_id] = [
      ...(state.anchorsByDocument[selection.document_id] ?? []),
      anchor,
    ];
  });
}

function initialThreadMessages(threadId: string): ChatMessageRead[] {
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
  const existing = state.messagesByThread[threadId];
  if (existing) return existing;
  const messages = initialThreadMessages(threadId);
  state.messagesByThread[threadId] = messages;
  return messages;
}

function submittedText(body: ChatStreamRequest): string {
  if (body.trigger !== "submit-message") return "";
  return body.message.parts.map((part) => part.text).join("");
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
        const fromMessageId = context.url.searchParams.get("from_message_id");
        state.log.messageRequests.push({
          fromMessageId,
          threadId: messagesMatch.threadId,
        });
        const messages = canonicalMessages(state, messagesMatch.threadId);
        const cursorIndex = fromMessageId
          ? messages.findIndex((message) => message.id === fromMessageId)
          : 0;
        if (fromMessageId && cursorIndex < 0) {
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
        await context.route.fulfill({
          body: JSON.stringify(messages.slice(cursorIndex)),
          headers: {
            ...corsHeaders,
            "content-type": "application/json",
            "x-chat-canonical-revision": String(messages.length),
          },
          status: 200,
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

      if (body.trigger === "submit-message") {
        const selections = body.selections ?? [];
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
        const targetId = body.action?.targetMessageId;
        const targetIndex = targetId
          ? messages.findIndex((message) => message.id === targetId)
          : -1;
        const human: ChatMessageRead = {
          content: text,
          created_at: now,
          id: targetId ?? body.message.id,
          metadata_json: selections.length
            ? {
                selections: publicSelections(selections),
              }
            : null,
          role: "human",
          thread_id: streamMatch.threadId,
          updated_at: now,
        };
        canonicalBase =
          targetIndex >= 0
            ? [...messages.slice(0, targetIndex), human]
            : [...messages, human];
        thread.workspaceState = {
          ...body.workspaceState!,
          schemaVersion: 1,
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
              { type: "start", messageId: `failed-${body.message.id}` },
              { type: "error", errorText: "Generation failed." },
            ]
              .map((chunk) => `data: ${JSON.stringify(chunk)}\n\n`)
              .join("")}data: [DONE]\n\n`,
            headers: {
              ...corsHeaders,
              "content-type": "text/event-stream",
              "x-resumable-stream-id": `failed-stream-${body.message.id}`,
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
        if (![lastHuman?.id, currentAssistant?.id].includes(body.messageId)) {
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
          content: answer,
          created_at: now,
          id: assistantMessageId,
          metadata_json: null,
          role: "ai",
          thread_id: streamMatch.threadId,
          updated_at: now,
        },
      ];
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

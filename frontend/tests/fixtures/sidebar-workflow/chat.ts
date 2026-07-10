import type { Route } from "@playwright/test";

import type { ChatMessageRead } from "../../../src/lib/api-client/types.gen";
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

async function fulfillUiStream(route: Route, text: string) {
  await route.fulfill({
    body: [
      `data: ${JSON.stringify({
        messageId: MESSAGE_STREAMED_ID,
        messageMetadata: {
          citation_context: { current_pdf_document_id: DOC_INDEXED_ID },
        },
        type: "start",
      })}\n\n`,
      `data: ${JSON.stringify({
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
      })}\n\n`,
      'data: {"type":"text-start","id":"text-1"}\n\n',
      `data: ${JSON.stringify({ type: "text-delta", id: "text-1", delta: text })}\n\n`,
      'data: {"type":"text-end","id":"text-1"}\n\n',
      'data: {"type":"finish","finishReason":"stop"}\n\n',
      "data: [DONE]\n\n",
    ].join(""),
    headers: {
      ...corsHeaders,
      "content-type": "text/event-stream",
      "x-vercel-ai-ui-message-stream": "v1",
    },
    status: 200,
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
          state.messagesByThread[messagesMatch.threadId] ??
            threadMessages(messagesMatch.threadId),
        );
        return true;
      }

      const runStreamMatch = matchApiRoute(context, apiRoutes.streamChatRun);
      if (runStreamMatch) {
        if (!findThread(state, runStreamMatch.threadId)) {
          await fulfillJson(
            route,
            errorResponse("thread_not_found", "Thread not found."),
            404,
          );
          return true;
        }
        const body = request.postDataJSON();
        state.log.streamBodies.push(body);
        const message = (body as { message?: string }).message ?? "";
        if (message.includes("Slow")) {
          await new Promise((resolve) => setTimeout(resolve, 1500));
        }
        await fulfillUiStream(
          route,
          message.includes("Markdown verification")
            ? markdownVerificationResponse()
            : `Streamed answer for ${message}`,
        );
        return true;
      }

      const rerunMatch = matchApiRoute(
        context,
        apiRoutes.rerunChatMessageStream,
      );
      if (rerunMatch) {
        if (!findThread(state, rerunMatch.threadId)) {
          await fulfillJson(
            route,
            errorResponse("thread_not_found", "Thread not found."),
            404,
          );
          return true;
        }
        if (
          ![MESSAGE_ASSISTANT_ID, MESSAGE_STREAMED_ID].includes(
            rerunMatch.assistantMessageId,
          )
        ) {
          await fulfillJson(
            route,
            errorResponse("message_not_found", "Message not found."),
            404,
          );
          return true;
        }
        state.log.rerunBodies.push(request.postDataJSON());
        await fulfillUiStream(route, "Regenerated answer");
        return true;
      }

      const editMatch = matchApiRoute(context, apiRoutes.editChatMessageStream);
      if (editMatch) {
        if (!findThread(state, editMatch.threadId)) {
          await fulfillJson(
            route,
            errorResponse("thread_not_found", "Thread not found."),
            404,
          );
          return true;
        }
        const existingMessages =
          state.messagesByThread[editMatch.threadId] ??
          threadMessages(editMatch.threadId);
        const humanMessageIndex = existingMessages.findIndex(
          (message) =>
            message.role === "human" && message.id === editMatch.humanMessageId,
        );
        const existingHumanMessage = existingMessages[humanMessageIndex];
        if (!existingHumanMessage) {
          await fulfillJson(
            route,
            errorResponse("message_not_found", "Message not found."),
            404,
          );
          return true;
        }
        const body = request.postDataJSON() as { message?: string };
        state.log.editBodies.push(body);
        const isInitialRun = !existingMessages.some(
          (message) => message.role === "ai",
        );
        const humanMessage = {
          ...existingHumanMessage,
          content: body.message ?? existingHumanMessage.content,
          updated_at: now,
        };
        const responseText = isInitialRun
          ? body.message?.includes("Markdown verification")
            ? markdownVerificationResponse()
            : `Streamed answer for ${body.message ?? ""}`
          : "Edited answer";
        state.messagesByThread[editMatch.threadId] = [
          humanMessage,
          {
            content: responseText,
            created_at: now,
            id: MESSAGE_STREAMED_ID,
            metadata_json: null,
            role: "ai",
            thread_id: editMatch.threadId,
            updated_at: now,
          },
        ];
        await fulfillUiStream(route, responseText);
        return true;
      }

      return false;
    },
  ];
}

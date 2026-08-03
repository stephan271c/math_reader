import { errorResponse, fulfillJson, type MockApiHandler } from "../api-core";
import { apiRoutes, matchApiRoute } from "../api-routes";
import { findThread, type SidebarWorkflowState } from "./state";

export function chatAnchorHandlers(
  state: SidebarWorkflowState,
): MockApiHandler[] {
  return [
    async (context) => {
      const { route } = context;
      const highlightsMatch = matchApiRoute(
        context,
        apiRoutes.listDocumentChatThreadSelectionHighlights,
      );
      if (highlightsMatch) {
        const thread = findThread(state, highlightsMatch.threadId);
        const threadDocumentIds = new Set(
          thread
            ? (state.documentsByProject[thread.project_id] ?? []).map(
                (document) => document.id,
              )
            : [],
        );
        if (!thread || !threadDocumentIds.has(highlightsMatch.documentId)) {
          await fulfillJson(
            route,
            errorResponse(
              thread ? "document_not_found" : "thread_not_found",
              thread ? "Document not found." : "Thread not found.",
            ),
            404,
          );
          return true;
        }
        const pageStart = Number(context.url.searchParams.get("page_start"));
        const pageEnd = Number(context.url.searchParams.get("page_end"));
        const items = (
          state.selectionHighlightsByThreadDocument[highlightsMatch.threadId]?.[
            highlightsMatch.documentId
          ] ?? []
        ).filter(
          (highlight) =>
            highlight.page_index >= pageStart &&
            highlight.page_index <= pageEnd,
        );
        state.log.selectionHighlightResponses.push({
          count: items.length,
          documentId: highlightsMatch.documentId,
          threadId: highlightsMatch.threadId,
        });
        await fulfillJson(route, { items, next_cursor: null });
        return true;
      }
      const chatAnchorsMatch = matchApiRoute(
        context,
        apiRoutes.listDocumentChatAnchors,
      );
      if (!chatAnchorsMatch) {
        return false;
      }

      if (!state.knownDocumentIds.has(chatAnchorsMatch.documentId)) {
        await fulfillJson(
          route,
          errorResponse("document_not_found", "Document not found."),
          404,
        );
        return true;
      }
      const pageStart = Number(context.url.searchParams.get("page_start"));
      const pageEnd = Number(context.url.searchParams.get("page_end"));
      const items = (state.anchorsByDocument[chatAnchorsMatch.documentId] ?? [])
        .map((anchor) => ({
          ...anchor,
          pages: anchor.pages.filter(
            (page) =>
              page.page_index >= pageStart && page.page_index <= pageEnd,
          ),
        }))
        .filter((anchor) => anchor.pages.length > 0);
      state.log.chatAnchorResponses.push({
        documentId: chatAnchorsMatch.documentId,
        previews: items.map((anchor) => anchor.preview),
      });
      await fulfillJson(route, { items, next_cursor: null });
      return true;
    },
  ];
}

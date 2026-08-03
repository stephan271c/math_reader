import { errorResponse, fulfillJson, type MockApiHandler } from "../api-core";
import { apiRoutes, matchApiRoute } from "../api-routes";
import type { SidebarWorkflowState } from "./state";

export function chatAnchorHandlers(
  state: SidebarWorkflowState,
): MockApiHandler[] {
  return [
    async (context) => {
      const { route } = context;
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
      await fulfillJson(route, { items, next_cursor: null });
      return true;
    },
  ];
}

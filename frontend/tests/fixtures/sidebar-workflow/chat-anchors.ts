import { errorResponse, fulfillJson, type MockApiHandler } from "../api-core";
import { apiRoutes, matchApiRoute } from "../api-routes";
import {
  chatAnchorFixture,
  DOC_INDEXED_ID,
  type SidebarWorkflowState,
} from "./state";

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
      await fulfillJson(
        route,
        chatAnchorsMatch.documentId === DOC_INDEXED_ID
          ? [chatAnchorFixture(chatAnchorsMatch.documentId)]
          : [],
      );
      return true;
    },
  ];
}

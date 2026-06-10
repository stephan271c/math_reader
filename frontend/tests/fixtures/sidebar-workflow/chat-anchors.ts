import {
  errorResponse,
  fulfillJson,
  type MockApiHandler,
} from "../api-core";
import {
  chatAnchorFixture,
  DOC_INDEXED_ID,
  type SidebarWorkflowState,
} from "./state";

export function chatAnchorHandlers(
  state: SidebarWorkflowState,
): MockApiHandler[] {
  return [
    async ({ method, path, route }) => {
      const chatAnchorsMatch = path.match(
        /^\/api\/v1\/documents\/([^/]+)\/chat-anchors$/,
      );
      if (!chatAnchorsMatch || method !== "GET") {
        return false;
      }

      if (!state.knownDocumentIds.has(chatAnchorsMatch[1])) {
        await fulfillJson(
          route,
          errorResponse("document_not_found", "Document not found."),
          404,
        );
        return true;
      }
      await fulfillJson(
        route,
        chatAnchorsMatch[1] === DOC_INDEXED_ID
          ? [chatAnchorFixture(chatAnchorsMatch[1])]
          : [],
      );
      return true;
    },
  ];
}

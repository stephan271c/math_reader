import type {
  DocumentStatementCitationTargetRead,
  ExtractionPipelineConfig,
} from "../../../src/lib/api-client/types.gen";
import { errorResponse, fulfillJson, type MockApiHandler } from "../api-core";
import { apiRoutes, matchApiRoute } from "../api-routes";
import {
  documentFixture,
  hasResolvableExtractionConfig,
  type SidebarWorkflowState,
} from "./state";

export function statementHandlers(
  state: SidebarWorkflowState,
): MockApiHandler[] {
  return [
    async (context) => {
      const { request, route } = context;
      const resumeMatch = matchApiRoute(
        context,
        apiRoutes.resumeDocumentStatements,
      );
      if (resumeMatch) {
        if (!state.knownDocumentIds.has(resumeMatch.documentId)) {
          await fulfillJson(
            route,
            errorResponse("document_not_found", "Document not found."),
            404,
          );
          return true;
        }
        const body = request.postData()
          ? (request.postDataJSON() as ExtractionPipelineConfig | null)
          : null;
        if (!hasResolvableExtractionConfig(body)) {
          await fulfillJson(
            route,
            errorResponse(
              "request_validation_failed",
              "Request validation failed.",
              {
                issues: [
                  {
                    message:
                      "Statement extraction requires LLM extraction settings.",
                    path: ["body"],
                    type: "value_error",
                  },
                ],
              },
            ),
            422,
          );
          return true;
        }
        await fulfillJson(
          route,
          documentFixture(
            resumeMatch.documentId,
            "Statement Failed",
            "statements_ready",
          ),
        );
        return true;
      }

      const statementTargetMatch = matchApiRoute(
        context,
        apiRoutes.getDocumentStatementCitationTarget,
      );
      if (statementTargetMatch) {
        if (!state.knownDocumentIds.has(statementTargetMatch.documentId)) {
          await fulfillJson(
            route,
            errorResponse("document_not_found", "Document not found."),
            404,
          );
          return true;
        }
        const statement: DocumentStatementCitationTargetRead = {
          document_id: statementTargetMatch.documentId,
          name: "Lemma 1",
          statement_index: Number(statementTargetMatch.statementIndex),
          target: {
            kind: "lines",
            regions: [{ bbox_2d: [1, 2, 3, 4], page_index: 0 }],
          },
        };
        await fulfillJson(route, statement);
        return true;
      }

      return false;
    },
  ];
}

import type {
  DocumentStatementCatalogItem,
  DocumentStatementDetailRead,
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
      const { request, route, url } = context;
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
        state.log.resumeRequests.push(
          `${resumeMatch.documentId}?${url.searchParams.toString()}`,
        );
        state.log.resumeBodies.push(body);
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

      const catalogMatch = matchApiRoute(
        context,
        apiRoutes.listDocumentStatementCatalog,
      );
      if (catalogMatch) {
        if (!state.knownDocumentIds.has(catalogMatch.documentId)) {
          await fulfillJson(
            route,
            errorResponse("document_not_found", "Document not found."),
            404,
          );
          return true;
        }
        const catalog: DocumentStatementCatalogItem[] = [
          {
            aliases: [],
            author_label: null,
            document_id: catalogMatch.documentId,
            document_title: "Indexed Paper",
            name: "Lemma 1",
            statement_index: 0,
            statement_type: null,
            system_number: null,
          },
        ];
        await fulfillJson(route, catalog);
        return true;
      }

      const statementDetailMatch = matchApiRoute(
        context,
        apiRoutes.getDocumentStatementDetail,
      );
      if (statementDetailMatch) {
        if (!state.knownDocumentIds.has(statementDetailMatch.documentId)) {
          await fulfillJson(
            route,
            errorResponse("document_not_found", "Document not found."),
            404,
          );
          return true;
        }
        const statement: DocumentStatementDetailRead = {
          aliases: [],
          author_label: null,
          document_id: statementDetailMatch.documentId,
          document_title: "Indexed Paper",
          line_regions: [{ bbox_2d: [1, 2, 3, 4], page_index: 0 }],
          markdown_end_line: 3,
          markdown_start_line: 1,
          name: "Lemma 1",
          page_indices: [0],
          pdf_regions: [],
          proof_text: null,
          references: [],
          statement_index: Number(statementDetailMatch.statementIndex),
          statement_text: "Lemma 1 statement.",
          statement_type: "lemma",
          system_number: null,
          used_by: [],
        };
        await fulfillJson(route, statement);
        return true;
      }

      return false;
    },
  ];
}

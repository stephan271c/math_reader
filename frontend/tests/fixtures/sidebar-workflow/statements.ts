import type {
  DocumentStatementCatalogItem,
  DocumentStatementDetailRead,
  ExtractionPipelineConfig,
} from "../../../src/lib/api-client/types.gen";
import {
  errorResponse,
  fulfillJson,
  type MockApiHandler,
} from "../api-core";
import {
  documentFixture,
  hasResolvableExtractionConfig,
  type SidebarWorkflowState,
} from "./state";

export function statementHandlers(
  state: SidebarWorkflowState,
): MockApiHandler[] {
  return [
    async ({ method, path, request, route, url }) => {
      const resumeMatch = path.match(
        /^\/api\/v1\/documents\/([^/]+)\/statements\/resume$/,
      );
      if (resumeMatch && method === "POST") {
        if (!state.knownDocumentIds.has(resumeMatch[1])) {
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
          `${resumeMatch[1]}?${url.searchParams.toString()}`,
        );
        state.log.resumeBodies.push(body);
        await fulfillJson(
          route,
          documentFixture(resumeMatch[1], "Statement Failed", "statements_ready"),
        );
        return true;
      }

      const catalogMatch = path.match(
        /^\/api\/v1\/documents\/([^/]+)\/statement-catalog$/,
      );
      if (catalogMatch && method === "GET") {
        if (!state.knownDocumentIds.has(catalogMatch[1])) {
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
            document_id: catalogMatch[1],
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

      const statementDetailMatch = path.match(
        /^\/api\/v1\/documents\/([^/]+)\/statements\/([^/]+)$/,
      );
      if (statementDetailMatch && method === "GET") {
        if (!state.knownDocumentIds.has(statementDetailMatch[1])) {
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
          document_id: statementDetailMatch[1],
          document_title: "Indexed Paper",
          line_regions: [{ bbox_2d: [1, 2, 3, 4], page_index: 0 }],
          markdown_end_line: 3,
          markdown_start_line: 1,
          name: "Lemma 1",
          page_indices: [0],
          pdf_regions: [],
          proof_text: null,
          references: [],
          statement_index: Number(statementDetailMatch[2]),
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

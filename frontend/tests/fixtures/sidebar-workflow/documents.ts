import {
  corsHeaders,
  errorResponse,
  fulfillJson,
  type MockApiHandler,
} from "../api-core";
import {
  DOC_ARXIV_ID,
  DOC_UPLOADED_ID,
  documentFixture,
  type SidebarWorkflowState,
} from "./state";
import { apiRoutes, matchApiRoute } from "../api-routes";
import { samplePdfBuffer } from "../api-factories";
import { documentAnnotationHandlers } from "../document-annotations";

export function documentHandlers(
  state: SidebarWorkflowState,
): MockApiHandler[] {
  return [
    async (context) => {
      const { request, route } = context;
      const documentsMatch = matchApiRoute(
        context,
        apiRoutes.listProjectDocuments,
      );
      if (documentsMatch) {
        const documents = state.documentsByProject[documentsMatch.projectId];
        if (!documents) {
          await fulfillJson(
            route,
            errorResponse("project_not_found", "Project not found."),
            404,
          );
          return true;
        }
        await fulfillJson(route, { items: documents, next_cursor: null });
        return true;
      }

      const statusesMatch = matchApiRoute(
        context,
        apiRoutes.getProjectDocumentStatuses,
      );
      if (statusesMatch) {
        const documents = state.documentsByProject[statusesMatch.projectId];
        if (!documents) {
          await fulfillJson(
            route,
            errorResponse("project_not_found", "Project not found."),
            404,
          );
          return true;
        }
        const body = request.postDataJSON() as { document_ids: string[] };
        const requestedIds = new Set(body.document_ids);
        await fulfillJson(
          route,
          documents
            .filter((document) => requestedIds.has(document.id))
            .map((document) => ({
              id: document.id,
              title: document.title,
              metadata_status: document.metadata_status ?? null,
              processing_status: document.processing_status,
            })),
        );
        return true;
      }

      const summariesMatch = matchApiRoute(
        context,
        apiRoutes.getProjectDocumentSummaries,
      );
      if (summariesMatch) {
        const documents = state.documentsByProject[summariesMatch.projectId];
        if (!documents) {
          await fulfillJson(
            route,
            errorResponse("project_not_found", "Project not found."),
            404,
          );
          return true;
        }
        const body = request.postDataJSON() as { document_ids: string[] };
        const requestedIds = new Set(body.document_ids);
        await fulfillJson(
          route,
          documents.filter((document) => requestedIds.has(document.id)),
        );
        return true;
      }

      const uploadMatch = matchApiRoute(
        context,
        apiRoutes.uploadProjectDocument,
      );
      if (uploadMatch) {
        const projectDocuments =
          state.documentsByProject[uploadMatch.projectId];
        if (!projectDocuments) {
          await fulfillJson(
            route,
            errorResponse("project_not_found", "Project not found."),
            404,
          );
          return true;
        }
        const multipart = (await request.postDataBuffer()) ?? Buffer.from("");
        const text = multipart.toString("utf8");
        const fileNameMatch = text.match(/filename="([^"]+)"/);
        const title = fileNameMatch?.[1] ?? "Uploaded PDF";
        state.log.uploadedFiles.push(title);
        const document = documentFixture(DOC_UPLOADED_ID, title, "indexed");
        state.knownDocumentIds.add(document.id);
        state.documentsByProject[uploadMatch.projectId] = [
          document,
          ...projectDocuments,
        ];
        await fulfillJson(route, document, 201);
        return true;
      }

      const arxivMatch = matchApiRoute(
        context,
        apiRoutes.importArxivProjectDocument,
      );
      if (arxivMatch) {
        const projectDocuments = state.documentsByProject[arxivMatch.projectId];
        if (!projectDocuments) {
          await fulfillJson(
            route,
            errorResponse("project_not_found", "Project not found."),
            404,
          );
          return true;
        }
        const body = request.postDataJSON() as unknown;
        state.log.importedArxivDocuments.push({
          body,
          contentType: await request.headerValue("content-type"),
          projectId: arxivMatch.projectId,
        });
        const document = documentFixture(
          DOC_ARXIV_ID,
          "Imported arXiv Paper",
          "ocr_pending",
        );
        state.knownDocumentIds.add(document.id);
        state.documentsByProject[arxivMatch.projectId] = [
          document,
          ...projectDocuments,
        ];
        await fulfillJson(route, document, 201);
        return true;
      }

      const retryMatch = matchApiRoute(context, apiRoutes.retryDocumentOcr);
      if (retryMatch) {
        if (!state.knownDocumentIds.has(retryMatch.documentId)) {
          await fulfillJson(
            route,
            errorResponse("document_not_found", "Document not found."),
            404,
          );
          return true;
        }
        for (const [projectId, documents] of Object.entries(
          state.documentsByProject,
        )) {
          if (!documents) continue;
          state.documentsByProject[projectId] = documents.map((document) =>
            document.id === retryMatch.documentId
              ? {
                  ...document,
                  processing_status: {
                    completed: 0,
                    failure: null,
                    phase: "ocr",
                    total: null,
                  },
                }
              : document,
          );
        }
        await route.fulfill({ status: 202 });
        return true;
      }

      const pdfMatch = matchApiRoute(context, apiRoutes.getDocumentPdf);
      if (pdfMatch) {
        if (!state.knownDocumentIds.has(pdfMatch.documentId)) {
          await fulfillJson(
            route,
            errorResponse("document_not_found", "Document not found."),
            404,
          );
          return true;
        }
        await route.fulfill({
          body: samplePdfBuffer(),
          headers: {
            ...corsHeaders,
            "content-type": "application/pdf",
          },
          status: 200,
        });
        return true;
      }

      return false;
    },
    ...documentAnnotationHandlers((documentId) =>
      state.knownDocumentIds.has(documentId),
    ),
  ];
}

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
        await fulfillJson(route, documents);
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
        const titleMatch = text.match(/name="title"\r?\n\r?\n([^\r\n]+)/);
        const fileNameMatch = text.match(/filename="([^"]+)"/);
        const title = titleMatch?.[1] ?? fileNameMatch?.[1] ?? "Uploaded PDF";
        state.log.uploadedFiles.push(fileNameMatch?.[1] ?? title);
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
        await fulfillJson(
          route,
          documentFixture(retryMatch.documentId, "Failed OCR", "ocr_ready"),
        );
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

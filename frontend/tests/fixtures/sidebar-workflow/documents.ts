import {
  corsHeaders,
  errorResponse,
  fulfillJson,
  type MockApiHandler,
} from "../api-core";
import {
  DOC_UPLOADED_ID,
  documentFixture,
  samplePdfBase64,
  type SidebarWorkflowState,
} from "./state";

export function documentHandlers(
  state: SidebarWorkflowState,
): MockApiHandler[] {
  return [
    async ({ method, path, request, route }) => {
      const documentsMatch = path.match(
        /^\/api\/v1\/projects\/([^/]+)\/documents$/,
      );
      if (documentsMatch && method === "GET") {
        const documents = state.documentsByProject[documentsMatch[1]];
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

      const uploadMatch = path.match(
        /^\/api\/v1\/projects\/([^/]+)\/documents\/upload$/,
      );
      if (uploadMatch && method === "POST") {
        const projectDocuments = state.documentsByProject[uploadMatch[1]];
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
        const title = titleMatch?.[1]?.trim();
        if (!title) {
          await fulfillJson(
            route,
            errorResponse("missing_title", "Document title is required."),
            422,
          );
          return true;
        }
        state.log.uploadedTitles.push(title);
        if (state.uploadFailuresRemaining > 0) {
          state.uploadFailuresRemaining -= 1;
          await fulfillJson(
            route,
            errorResponse("upload_failed", "Upload failed."),
            500,
          );
          return true;
        }
        const document = documentFixture(DOC_UPLOADED_ID, title, "indexed");
        state.knownDocumentIds.add(document.id);
        state.documentsByProject[uploadMatch[1]] = [
          document,
          ...projectDocuments,
        ];
        await fulfillJson(route, document, 201);
        return true;
      }

      const retryMatch = path.match(/^\/api\/v1\/documents\/([^/]+)\/ocr\/retry$/);
      if (retryMatch && method === "POST") {
        if (!state.knownDocumentIds.has(retryMatch[1])) {
          await fulfillJson(
            route,
            errorResponse("document_not_found", "Document not found."),
            404,
          );
          return true;
        }
        state.log.retryOcrDocumentIds.push(retryMatch[1]);
        await fulfillJson(
          route,
          documentFixture(retryMatch[1], "Failed OCR", "ocr_ready"),
        );
        return true;
      }

      const pdfMatch = path.match(/^\/api\/v1\/documents\/([^/]+)\/pdf$/);
      if (pdfMatch && method === "GET") {
        if (!state.knownDocumentIds.has(pdfMatch[1])) {
          await fulfillJson(
            route,
            errorResponse("document_not_found", "Document not found."),
            404,
          );
          return true;
        }
        await route.fulfill({
          body: Buffer.from(samplePdfBase64, "base64"),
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
  ];
}

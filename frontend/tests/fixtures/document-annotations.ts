import type {
  DocumentAnnotationSnapshot,
  SaveDocumentAnnotationsRequest,
} from "../../src/lib/api-client/types.gen";
import {
  corsHeaders,
  errorResponse,
  fulfillJson,
  type MockApiHandler,
} from "./api-core";
import { apiRoutes, matchApiRoute } from "./api-routes";

type StoredAnnotations = {
  revision: number;
  snapshot: DocumentAnnotationSnapshot;
};

const emptySnapshot = (): DocumentAnnotationSnapshot => ({
  annotations: [],
  deleted_annotation_ids: [],
  version: 1,
});

export function documentAnnotationHandlers(
  hasDocument: (documentId: string) => boolean,
): MockApiHandler[] {
  const annotationsByDocument = new Map<string, StoredAnnotations>();
  const annotationsFor = (documentId: string): StoredAnnotations => {
    const existing = annotationsByDocument.get(documentId);
    if (existing) return existing;
    const created = { revision: 0, snapshot: emptySnapshot() };
    annotationsByDocument.set(documentId, created);
    return created;
  };

  return [
    async (context) => {
      const readMatch = matchApiRoute(
        context,
        apiRoutes.getDocumentAnnotations,
      );
      const saveMatch = matchApiRoute(
        context,
        apiRoutes.saveDocumentAnnotations,
      );
      const documentId = readMatch?.documentId ?? saveMatch?.documentId;
      if (!documentId) return false;

      if (!hasDocument(documentId)) {
        await fulfillJson(
          context.route,
          errorResponse("document_not_found", "Document not found."),
          404,
        );
        return true;
      }

      const stored = annotationsFor(documentId);
      const etag = `"${stored.revision}"`;
      if (readMatch) {
        if (context.request.headers()["if-none-match"] === etag) {
          await context.route.fulfill({
            body: "",
            headers: { ...corsHeaders, ETag: etag },
            status: 304,
          });
          return true;
        }
        await context.route.fulfill({
          body: JSON.stringify(stored),
          headers: {
            ...corsHeaders,
            "content-type": "application/json",
            ETag: etag,
          },
          status: 200,
        });
        return true;
      }

      const request = context.request.postDataJSON() as
        SaveDocumentAnnotationsRequest | undefined;
      if (request?.expected_revision !== stored.revision) {
        await fulfillJson(
          context.route,
          errorResponse(
            "document_annotation_revision_conflict",
            "Document annotations changed elsewhere.",
            { current_revision: stored.revision },
          ),
          409,
        );
        return true;
      }

      stored.snapshot = request.snapshot;
      stored.revision += 1;
      await context.route.fulfill({
        body: "",
        headers: { ...corsHeaders, ETag: `"${stored.revision}"` },
        status: 204,
      });
      return true;
    },
  ];
}

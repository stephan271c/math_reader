import type { PdfAnnotationObject } from "@embedpdf/models";

import {
  assertBoundedAnnotationSnapshot,
  persistedAnnotationFromViewer,
  viewerAnnotationFromPersisted,
  type PersistedAnnotation,
} from "@/sections/pdf-viewer/annotations/annotation-snapshot";
import type { AnnotationAutosaveHandle } from "./types";
import type { AnnotationCapability } from "./embedpdf-capabilities";

type SourceAnnotation = Readonly<{
  object: PdfAnnotationObject;
  persisted: PersistedAnnotation | null;
}>;

export type SourceAnnotationBaselines = Map<
  string,
  Map<string, SourceAnnotation>
>;
export function createEmbedPdfAnnotationAutosaveHandle(
  annotationCapability: AnnotationCapability,
  sourceAnnotations: SourceAnnotationBaselines,
): AnnotationAutosaveHandle {
  return {
    captureSourceAnnotations: (viewerDocumentId) => {
      if (sourceAnnotations.has(viewerDocumentId)) return;
      const scope = annotationCapability.forDocument(viewerDocumentId);
      if (!scope.getAnnotations)
        throw new Error("PDF annotation serialization is unavailable.");
      const baseline = new Map<string, SourceAnnotation>();
      for (const tracked of scope.getAnnotations()) {
        if (tracked.commitState === "deleted") continue;
        const custom = tracked.object.custom as
          { transient?: boolean } | undefined;
        if (custom?.transient) continue;
        const sourceObject = structuredClone(tracked.object);
        let persisted: PersistedAnnotation | null = null;
        try {
          persisted = persistedAnnotationFromViewer(sourceObject);
        } catch {
          // Source PDFs can contain immutable types outside the application DTO.
        }
        baseline.set(sourceObject.id, { object: sourceObject, persisted });
      }
      sourceAnnotations.set(viewerDocumentId, baseline);
    },
    serializeSnapshot: async (viewerDocumentId) => {
      const scope = annotationCapability.forDocument(viewerDocumentId);
      if (!scope.getAnnotations)
        throw new Error("PDF annotation serialization is unavailable.");
      const baseline = sourceAnnotations.get(viewerDocumentId);
      if (!baseline)
        throw new Error("PDF source annotations were not initialized.");
      const annotations: PersistedAnnotation[] = [];
      const visibleIds = new Set<string>();
      for (const tracked of scope.getAnnotations()) {
        if (tracked.commitState === "deleted") continue;
        const custom = tracked.object.custom as
          { transient?: boolean } | undefined;
        if (custom?.transient) continue;
        visibleIds.add(tracked.object.id);
        const source = baseline.get(tracked.object.id);
        if (source?.persisted === null) continue;
        const persisted = persistedAnnotationFromViewer(tracked.object);
        if (!persisted) continue;
        if (
          source === undefined ||
          JSON.stringify(source.persisted) !== JSON.stringify(persisted)
        ) {
          annotations.push(persisted);
        }
      }
      return assertBoundedAnnotationSnapshot({
        annotations,
        deleted_annotation_ids: [...baseline.keys()].filter(
          (id) => !visibleIds.has(id),
        ),
        version: 1,
      });
    },
    applySnapshot: async (viewerDocumentId, snapshot) => {
      const scope = annotationCapability.forDocument(viewerDocumentId);
      if (
        !scope.getAnnotations ||
        !scope.importAnnotations ||
        !scope.deleteAnnotation
      ) {
        throw new Error("PDF annotation hydration is unavailable.");
      }
      const existing = new Map(
        scope
          .getAnnotations()
          .filter(
            (tracked) =>
              tracked.commitState !== "deleted" &&
              (tracked.object.custom as { transient?: boolean } | undefined)
                ?.transient !== true,
          )
          .map((tracked) => [tracked.object.id, tracked.object]),
      );
      const baseline = sourceAnnotations.get(viewerDocumentId);
      if (!baseline)
        throw new Error("PDF source annotations were not initialized.");
      const upserts = new Map(
        snapshot.annotations.map((annotation) => [annotation.id, annotation]),
      );
      const tombstones = new Set(snapshot.deleted_annotation_ids);
      for (const [id, current] of [...existing]) {
        if (upserts.has(id)) continue;
        const source = baseline.get(id);
        if (source && !tombstones.has(id)) {
          if (JSON.stringify(current) !== JSON.stringify(source.object)) {
            scope.deleteAnnotation(current.pageIndex, id);
            scope.importAnnotations([{ annotation: source.object }]);
            existing.set(id, source.object);
          }
        } else {
          scope.deleteAnnotation(current.pageIndex, id);
          existing.delete(id);
        }
      }
      for (const [id, source] of baseline) {
        if (existing.has(id) || tombstones.has(id) || upserts.has(id)) continue;
        scope.importAnnotations([{ annotation: source.object }]);
        existing.set(id, source.object);
      }
      const imports: Array<{ annotation: PdfAnnotationObject }> = [];
      for (const persisted of snapshot.annotations) {
        const annotation = viewerAnnotationFromPersisted(persisted);
        const current = existing.get(persisted.id);
        if (current) {
          // updateAnnotation merges a partial patch into the current object.
          // Replace it so fields omitted by canonical state are removed.
          scope.deleteAnnotation(current.pageIndex, persisted.id);
        }
        imports.push({ annotation });
        existing.set(persisted.id, annotation);
      }
      if (imports.length) scope.importAnnotations(imports);
    },
    resetDocument: (viewerDocumentId) => {
      sourceAnnotations.delete(viewerDocumentId);
    },
  };
}

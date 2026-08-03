import type { AnnotationTransferItem } from "@embedpdf/plugin-annotation";

import {
  assertBoundedAnnotationSnapshot,
  persistedAnnotationFromViewer,
  persistedAnnotationId,
  viewerAnnotationFromPersisted,
  type PersistedAnnotation,
} from "@/sections/pdf-viewer/annotations/annotation-snapshot";
import type { AnnotationAutosaveHandle } from "./types";
import {
  taskToPromise,
  type AnnotationCapability,
} from "./embedpdf-capabilities";

type SourceAnnotation = Readonly<{
  item: AnnotationTransferItem;
  persisted: PersistedAnnotation;
}>;

export type SourceAnnotationBaselines = Map<
  string,
  Map<string, SourceAnnotation>
>;

function transient(item: AnnotationTransferItem): boolean {
  return (
    (item.annotation.custom as { transient?: boolean } | undefined)
      ?.transient === true
  );
}

async function exportDurableAnnotations(
  annotationCapability: AnnotationCapability,
  viewerDocumentId: string,
): Promise<AnnotationTransferItem[]> {
  const scope = annotationCapability.forDocument(viewerDocumentId);
  if (!scope.exportAnnotations) {
    throw new Error("PDF annotation serialization is unavailable.");
  }
  return (await taskToPromise(scope.exportAnnotations())).filter(
    (item) => !transient(item),
  );
}

export function createEmbedPdfAnnotationAutosaveHandle(
  annotationCapability: AnnotationCapability,
  sourceAnnotations: SourceAnnotationBaselines,
): AnnotationAutosaveHandle {
  return {
    captureSourceAnnotations: async (viewerDocumentId) => {
      if (sourceAnnotations.has(viewerDocumentId)) return;
      const baseline = new Map<string, SourceAnnotation>();
      for (const exported of await exportDurableAnnotations(
        annotationCapability,
        viewerDocumentId,
      )) {
        const item = structuredClone(exported);
        const persisted = persistedAnnotationFromViewer(item);
        if (!persisted) continue;
        baseline.set(persistedAnnotationId(persisted), { item, persisted });
      }
      sourceAnnotations.set(viewerDocumentId, baseline);
    },
    serializeSnapshot: async (viewerDocumentId) => {
      const baseline = sourceAnnotations.get(viewerDocumentId);
      if (!baseline) {
        throw new Error("PDF source annotations were not initialized.");
      }
      const annotations: PersistedAnnotation[] = [];
      const visibleIds = new Set<string>();
      for (const item of await exportDurableAnnotations(
        annotationCapability,
        viewerDocumentId,
      )) {
        const persisted = persistedAnnotationFromViewer(item);
        if (!persisted) continue;
        const id = persistedAnnotationId(persisted);
        visibleIds.add(id);
        const source = baseline.get(id);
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
        !scope.exportAnnotations ||
        !scope.importAnnotations ||
        !scope.deleteAnnotation
      ) {
        throw new Error("PDF annotation hydration is unavailable.");
      }
      const existing = new Map(
        (
          await exportDurableAnnotations(annotationCapability, viewerDocumentId)
        ).map((item) => [item.annotation.id, item]),
      );
      const baseline = sourceAnnotations.get(viewerDocumentId);
      if (!baseline) {
        throw new Error("PDF source annotations were not initialized.");
      }
      const upserts = new Map(
        snapshot.annotations.map((item) => [persistedAnnotationId(item), item]),
      );
      const tombstones = new Set(snapshot.deleted_annotation_ids);

      for (const [id, current] of [...existing]) {
        if (upserts.has(id)) continue;
        const source = baseline.get(id);
        if (source && !tombstones.has(id)) {
          const currentPersisted = persistedAnnotationFromViewer(current);
          if (
            !currentPersisted ||
            JSON.stringify(currentPersisted) !==
              JSON.stringify(source.persisted)
          ) {
            scope.deleteAnnotation(current.annotation.pageIndex, id);
            scope.importAnnotations([structuredClone(source.item)]);
            existing.set(id, source.item);
          }
        } else {
          scope.deleteAnnotation(current.annotation.pageIndex, id);
          existing.delete(id);
        }
      }
      for (const [id, source] of baseline) {
        if (existing.has(id) || tombstones.has(id) || upserts.has(id)) continue;
        scope.importAnnotations([structuredClone(source.item)]);
        existing.set(id, source.item);
      }

      const imports: AnnotationTransferItem[] = [];
      for (const persisted of snapshot.annotations) {
        const item = viewerAnnotationFromPersisted(persisted);
        const id = persistedAnnotationId(persisted);
        const current = existing.get(id);
        if (current) {
          // Native import is additive, so replacement first removes omitted fields.
          scope.deleteAnnotation(current.annotation.pageIndex, id);
        }
        imports.push(item);
        existing.set(id, item);
      }
      if (imports.length) scope.importAnnotations(imports);
    },
    resetDocument: (viewerDocumentId) => {
      sourceAnnotations.delete(viewerDocumentId);
    },
  };
}

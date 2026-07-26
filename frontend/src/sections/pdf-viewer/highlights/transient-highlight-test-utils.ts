import type { HighlightRect } from "@/lib/pdf/highlights";
import type { TransientAnnotationAdapterPort } from "@/sections/pdf-viewer/adapter/types";
import type { ViewerHighlightAnnotationRef } from "@/sections/pdf-viewer/pdf-viewer-facade-types";

type AnnotationMutation = TransientAnnotationAdapterPort["createAnnotation"];
type AnnotationPurge = TransientAnnotationAdapterPort["purgeAnnotation"];

function cloneHighlightRect(rect: HighlightRect): HighlightRect {
  return {
    origin: { ...rect.origin },
    size: { ...rect.size },
  };
}

function cloneHighlightRef(
  ref: ViewerHighlightAnnotationRef,
): ViewerHighlightAnnotationRef {
  return {
    ...ref,
    rect: cloneHighlightRect(ref.rect),
    segmentRects: ref.segmentRects.map(cloneHighlightRect),
  };
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null;
}

function isHighlightRect(value: unknown): value is HighlightRect {
  if (!isRecord(value) || !isRecord(value.origin) || !isRecord(value.size)) {
    return false;
  }
  return (
    typeof value.origin.x === "number" &&
    typeof value.origin.y === "number" &&
    typeof value.size.width === "number" &&
    typeof value.size.height === "number"
  );
}

function highlightRefFromAnnotation(
  pageIndex: number,
  annotation: unknown,
): ViewerHighlightAnnotationRef {
  if (!isRecord(annotation)) {
    throw new Error(
      "Visible annotation fake received a non-object annotation.",
    );
  }
  const { contents, id, rect, segmentRects } = annotation;
  if (
    typeof id !== "string" ||
    typeof contents !== "string" ||
    !isHighlightRect(rect) ||
    !Array.isArray(segmentRects) ||
    !segmentRects.every(isHighlightRect)
  ) {
    throw new Error(
      "Visible annotation fake received a malformed highlight annotation.",
    );
  }

  return cloneHighlightRef({
    contents,
    id,
    pageIndex,
    rect,
    segmentRects,
  });
}

export function createVisibleAnnotationAdapter({
  createAnnotation = () => true,
  purgeAnnotation = () => true,
}: {
  createAnnotation?: AnnotationMutation;
  purgeAnnotation?: AnnotationPurge;
} = {}) {
  const visibleAnnotationsByDocument = new Map<
    string,
    Map<string, ViewerHighlightAnnotationRef>
  >();
  const keyFor = (pageIndex: number, annotationId: string) =>
    `${pageIndex}:${annotationId}`;
  const annotationsForDocument = (viewerDocumentId: string) => {
    const existing = visibleAnnotationsByDocument.get(viewerDocumentId);
    if (existing) return existing;
    const annotations = new Map<string, ViewerHighlightAnnotationRef>();
    visibleAnnotationsByDocument.set(viewerDocumentId, annotations);
    return annotations;
  };

  const adapter: TransientAnnotationAdapterPort = {
    createAnnotation: (viewerDocumentId, pageIndex, annotation) => {
      const accepted = createAnnotation(
        viewerDocumentId,
        pageIndex,
        annotation,
      );
      if (!accepted) return false;

      const ref = highlightRefFromAnnotation(pageIndex, annotation);
      annotationsForDocument(viewerDocumentId).set(
        keyFor(pageIndex, ref.id),
        cloneHighlightRef(ref),
      );
      return true;
    },
    purgeAnnotation: (viewerDocumentId, pageIndex, annotationId) => {
      const accepted = purgeAnnotation(
        viewerDocumentId,
        pageIndex,
        annotationId,
      );
      if (!accepted) return false;

      annotationsForDocument(viewerDocumentId).delete(
        keyFor(pageIndex, annotationId),
      );
      return true;
    },
  };

  return {
    adapter,
    visibleRefsFor(viewerDocumentId: string): ViewerHighlightAnnotationRef[] {
      return [
        ...(visibleAnnotationsByDocument.get(viewerDocumentId) ?? []),
      ].map(([, ref]) => cloneHighlightRef(ref));
    },
  };
}

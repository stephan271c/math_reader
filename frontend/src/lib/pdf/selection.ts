import {
  createPendingSelection,
  isPendingSelectionValidationError,
  type PendingSelection,
  type PendingSelectionInput,
  type SelectionPage,
  type SelectionRect,
} from "@/lib/chat/scope";
import type { ResolvedSelection } from "@/lib/api/backend";
import type { DrawableHighlightRegion } from "@/lib/pdf/highlights";

interface EmbedPdfPoint {
  x: number;
  y: number;
}

interface EmbedPdfSize {
  width: number;
  height: number;
}

interface EmbedPdfRect {
  origin?: EmbedPdfPoint;
  size?: EmbedPdfSize;
  x?: number;
  y?: number;
  width?: number;
  height?: number;
}

interface EmbedPdfFormattedSelection {
  pageIndex: number;
  rect?: EmbedPdfRect;
  segmentRects?: EmbedPdfRect[];
}

function toSelectionRect(rect: EmbedPdfRect): SelectionRect | null {
  const x = rect.origin?.x ?? rect.x;
  const y = rect.origin?.y ?? rect.y;
  const width = rect.size?.width ?? rect.width;
  const height = rect.size?.height ?? rect.height;

  if (
    typeof x !== "number" ||
    typeof y !== "number" ||
    typeof width !== "number" ||
    typeof height !== "number" ||
    !Number.isFinite(x) ||
    !Number.isFinite(y) ||
    !Number.isFinite(width) ||
    !Number.isFinite(height) ||
    width <= 0 ||
    height <= 0
  ) {
    return null;
  }

  const x1 = x + width;
  const y1 = y + height;
  if (!Number.isFinite(x1) || !Number.isFinite(y1)) {
    return null;
  }

  return {
    x0: x,
    y0: y,
    x1,
    y1,
  };
}

export function buildPendingSelectionFromEmbedPdf(
  documentId: string,
  selections: EmbedPdfFormattedSelection[],
  textSegments: string[],
  documentTitle?: string | null,
): PendingSelection | null {
  const pages: SelectionPage[] = [];
  for (const selection of selections) {
    if (!Number.isInteger(selection.pageIndex) || selection.pageIndex < 0) {
      return null;
    }

    const rectSources =
      selection.segmentRects && selection.segmentRects.length > 0
        ? selection.segmentRects
        : selection.rect
          ? [selection.rect]
          : null;
    if (!rectSources?.length) {
      return null;
    }

    const rects: SelectionRect[] = [];
    for (const rectSource of rectSources) {
      const rect = toSelectionRect(rectSource);
      if (rect === null) {
        return null;
      }
      rects.push(rect);
    }

    pages.push({
      page_index: selection.pageIndex,
      rects,
    });
  }

  pages.sort((left, right) => left.page_index - right.page_index);

  const text = textSegments.join("\n").trim();

  if (!pages.length || !text) {
    return null;
  }

  try {
    return createPendingSelection({
      identity: {
        type: "viewer",
        viewerDocumentId: documentId,
      },
      ...(documentTitle?.trim()
        ? { document_title: documentTitle.trim() }
        : {}),
      pages,
      text,
    });
  } catch (error) {
    if (isPendingSelectionValidationError(error)) {
      return null;
    }
    throw error;
  }
}

export function pendingSelectionFromResolvedSelection(
  rawSelection: PendingSelection,
  resolvedDocId: string,
  resolved: ResolvedSelection,
): PendingSelection {
  const rawSelectionInput: PendingSelectionInput = rawSelection;
  return createPendingSelection({
    ...rawSelectionInput,
    identity: {
      type: "backend",
      backendDocumentId: resolvedDocId,
      viewerDocumentId: rawSelection.identity.viewerDocumentId,
    },
    pages: resolved.resolved_pages ?? rawSelection.pages,
    text: resolved.text,
    ...(resolved.raw_pdf_text !== undefined
      ? { raw_pdf_text: resolved.raw_pdf_text }
      : {}),
    ...(resolved.sentence_indices !== undefined
      ? { sentence_indices: resolved.sentence_indices }
      : {}),
    ...(resolved.source_offsets !== undefined
      ? { source_offsets: resolved.source_offsets }
      : {}),
    ...(resolved.statements !== undefined
      ? { statements: resolved.statements }
      : {}),
    ...(resolved.selection_expansion !== undefined
      ? { selection_expansion: resolved.selection_expansion }
      : {}),
    ...(resolved.debug_metrics !== undefined
      ? { debug_metrics: resolved.debug_metrics }
      : {}),
  });
}

export function pendingSelectionHighlightRegions(
  selection: PendingSelection,
): DrawableHighlightRegion[] {
  return selection.pages.flatMap((page) =>
    page.rects.map((rect) => ({
      page_index: page.page_index,
      bbox_2d: [rect.x0, rect.y0, rect.x1, rect.y1],
    })),
  );
}

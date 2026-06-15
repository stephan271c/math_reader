import type {
  PendingSelection,
  SelectionPage,
  SelectionRect,
} from "@/lib/chat-scope";
import type { ResolvedSelection } from "@/lib/backend-api";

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
    if (
      !Number.isInteger(selection.pageIndex) ||
      selection.pageIndex < 0
    ) {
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

  return {
    document_id: documentId,
    ...(documentTitle?.trim() ? { document_title: documentTitle.trim() } : {}),
    pages,
    text,
  };
}

export function pendingSelectionFromResolvedSelection(
  rawSelection: PendingSelection,
  resolvedDocId: string,
  resolved: ResolvedSelection,
): PendingSelection {
  return {
    document_id: resolvedDocId,
    ...(rawSelection.document_title
      ? { document_title: rawSelection.document_title }
      : {}),
    pages: resolved.resolved_pages ?? rawSelection.pages,
    text: resolved.text,
    raw_pdf_text: resolved.raw_pdf_text,
    sentence_indices: resolved.sentence_indices,
    source_offsets: resolved.source_offsets,
    ...(resolved.statements?.length ? { statements: resolved.statements } : {}),
    ...(resolved.selection_expansion
      ? { selection_expansion: resolved.selection_expansion }
      : {}),
    ...(resolved.debug_metrics
      ? { debug_metrics: resolved.debug_metrics }
      : {}),
  };
}

export function pendingSelectionFromResolutionFailure(
  rawSelection: PendingSelection,
  resolvedDocId = rawSelection.document_id,
): PendingSelection {
  return {
    ...rawSelection,
    document_id: resolvedDocId,
  };
}

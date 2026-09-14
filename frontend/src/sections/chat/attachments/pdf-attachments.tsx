"use client";

import { MessageSquare } from "lucide-react";
import { useCallback, useState } from "react";

import {
  formatSelectionPages,
  pendingSelectionDocumentTitle,
  type SelectionDocumentTitleSource,
} from "@/lib/chat/scope";
import { useSelection } from "@/providers/selection";
import { usePdfAdapterGeometry } from "@/sections/pdf-viewer/adapter/pdf-viewer-adapter-context";
import { usePdfViewerDocument } from "@/sections/pdf-viewer/pdf-viewer-document-context";
import { usePdfViewerSelection } from "@/sections/pdf-viewer/selection/pdf-viewer-selection-context";
import {
  useViewerLayoutObservation,
  type ViewerLayoutObservation,
} from "@/sections/pdf-viewer/use-viewer-layout-observation";
import { AttachmentReviewBadge } from "./attachment-review-badge";

export function PendingPdfAttachmentBadge({
  projectDocuments,
}: {
  projectDocuments?: SelectionDocumentTitleSource[];
}) {
  const { pendingSelections } = useSelection();
  return pendingSelections.length ? (
    <PopulatedPdfAttachmentBadge documents={projectDocuments} />
  ) : null;
}

function PopulatedPdfAttachmentBadge({
  documents,
}: {
  documents?: SelectionDocumentTitleSource[];
}) {
  const { pendingSelections } = useSelection();
  const { deletePendingSelectionComment, openPendingSelectionComment } =
    usePdfViewerSelection();
  return (
    <AttachmentReviewBadge
      kind="pdf"
      entries={pendingSelections.map((entry) => ({
        id: entry.id,
        selectedText: entry.rawSelection.text,
        comment: entry.comment,
        sourceLabel: `${pendingSelectionDocumentTitle(entry.selection, documents)} · ${formatSelectionPages(entry.selection.pages)}${entry.status === "resolving" ? " · Resolving…" : ""}`,
        disabled: Boolean(entry.submissionId),
        onEdit: () => {
          void openPendingSelectionComment(entry.id);
        },
        onDelete: () => deletePendingSelectionComment(entry.id),
      }))}
    />
  );
}

export function PendingPdfCommentMarkers() {
  const { pendingSelections } = useSelection();
  return pendingSelections.length ? <PopulatedPdfCommentMarkers /> : null;
}

function PopulatedPdfCommentMarkers() {
  const { pendingSelections } = useSelection();
  const {
    openPendingSelectionComment: edit,
    getPendingSelectionSourceRects: sourceRects,
  } = usePdfViewerSelection();
  const { geometry } = usePdfAdapterGeometry();
  const { viewerState } = usePdfViewerDocument();
  const [positions, setPositions] = useState<
    Record<string, { left: number; top: number }>
  >({});
  const recompute = useCallback(
    ({ overlayElement, layoutElements }: ViewerLayoutObservation) => {
      if (!overlayElement || !layoutElements) return;
      const overlay = overlayElement.getBoundingClientRect();
      const viewport = layoutElements.viewportElement.getBoundingClientRect();
      const content = layoutElements.scrollerElement.getBoundingClientRect();
      const markerWidth = 36;
      const minLeft = viewport.left - overlay.left + 4;
      const maxLeft = viewport.right - overlay.left - markerWidth - 4;
      const next: Record<string, { left: number; top: number }> = {};
      const occupied: { left: number; top: number }[] = [];
      for (const entry of pendingSelections) {
        const rect = sourceRects(entry.id).find(
          (candidate) =>
            candidate.bottom >= viewport.top &&
            candidate.top <= viewport.bottom &&
            candidate.right >= viewport.left &&
            candidate.left <= viewport.right,
        );
        if (!rect) continue;
        // Keep the numbered bubble in the page gutter, away from words that
        // follow the quotation on the same printed line.
        let desiredLeft = maxLeft;
        for (const pageIndex of new Set(
          entry.highlightRegions.map((region) => region.page_index),
        )) {
          const page = geometry.getPageContentBounds(
            entry.viewerDocumentId,
            pageIndex,
          );
          if (
            !page ||
            rect.top < content.top + page.origin.y ||
            rect.top > content.top + page.origin.y + page.size.height
          )
            continue;
          const pageLeft = content.left - overlay.left + page.origin.x;
          const pageRight = pageLeft + page.size.width;
          if (pageRight + 4 <= maxLeft) desiredLeft = pageRight + 4;
          else if (pageLeft - markerWidth - 4 >= minLeft)
            desiredLeft = pageLeft - markerWidth - 4;
          else {
            const leftMarginSpace = rect.left - overlay.left - pageLeft;
            const rightMarginSpace = pageRight - (rect.right - overlay.left);
            desiredLeft =
              rightMarginSpace >= leftMarginSpace
                ? pageRight - markerWidth - 8
                : pageLeft + 8;
          }
          break;
        }
        const left = Math.max(minLeft, Math.min(desiredLeft, maxLeft));
        let top = Math.max(
          4,
          Math.min(rect.top - overlay.top, overlay.height - 28),
        );
        while (
          occupied.some(
            (point) =>
              Math.abs(point.left - left) < markerWidth + 4 &&
              Math.abs(point.top - top) < 26,
          )
        )
          top += 28;
        next[entry.id] = { left, top };
        occupied.push({ left, top });
      }
      setPositions(next);
    },
    [geometry, pendingSelections, sourceRects],
  );
  const overlayRef = useViewerLayoutObservation({
    activeViewerDocumentId: viewerState.activeDocumentId,
    ...geometry,
    onLayoutChange: recompute,
  });

  return (
    <div
      ref={overlayRef}
      className="pointer-events-none absolute inset-0 z-30 overflow-hidden"
      data-testid="pending-pdf-comment-markers"
    >
      {pendingSelections.map((entry, index) =>
        positions[entry.id] ? (
          <button
            key={entry.id}
            type="button"
            aria-label={`Edit selection ${index + 1} comment`}
            disabled={Boolean(entry.submissionId)}
            data-pdf-comment-marker={entry.id}
            className="pointer-events-auto absolute flex h-6 w-9 items-center justify-center gap-0.5 rounded-full border border-brand/40 bg-card px-1 text-[10px] font-medium text-brand shadow-sm focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring disabled:opacity-50"
            style={positions[entry.id]}
            onClick={(event) => {
              void edit(entry.id, false, event.currentTarget);
            }}
          >
            <MessageSquare className="size-3" />
            {index + 1}
          </button>
        ) : null,
      )}
    </div>
  );
}

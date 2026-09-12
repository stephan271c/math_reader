"use client";

/* eslint-disable react-refresh/only-export-components -- PDF attachment presentation and navigation share their source interface. */

import { MessageSquare } from "lucide-react";
import { useCallback, useEffect, useRef, useState } from "react";

import {
  formatSelectionPages,
  pendingSelectionDocumentTitle,
  type SelectionDocumentTitleSource,
} from "@/lib/chat/scope";
import { regionToHighlightRect } from "@/lib/pdf/highlights";
import {
  useSelection,
  type PendingSelectionEntry,
} from "@/providers/selection";
import { usePdfAdapterGeometry } from "@/sections/pdf-viewer/adapter/pdf-viewer-adapter-context";
import { usePdfViewerDocument } from "@/sections/pdf-viewer/pdf-viewer-document-context";
import { usePdfViewerHighlights } from "@/sections/pdf-viewer/pdf-viewer-highlight-context";
import { usePdfViewerSelection } from "@/sections/pdf-viewer/selection/pdf-viewer-selection-context";
import { useWorkspaceArtifact } from "@/sections/workspace/workspace-artifact-context";
import {
  useViewerLayoutObservation,
  type ViewerLayoutObservation,
} from "@/sections/pdf-viewer/use-viewer-layout-observation";
import { AttachmentReviewBadge } from "./attachment-review-badge";
import { useCommentEditor } from "./comment-editor";

export function pdfCommentEditorKey(projectId: string, entryId: string) {
  return `pdf:${projectId}:${entryId}`;
}

export function usePdfCommentActions(
  removeEntries: (
    entries: readonly Pick<PendingSelectionEntry, "id">[],
  ) => void,
) {
  const {
    scope,
    getPendingSelection,
    beginPendingSelectionComment,
    setPendingSelectionCommentBuffer,
    savePendingSelectionComment,
    dismissPendingSelectionComment,
  } = useSelection();
  const { geometry } = usePdfAdapterGeometry();
  const documents = usePdfViewerDocument();
  const highlights = usePdfViewerHighlights();
  const { selectedArtifact } = useWorkspaceArtifact();
  const { activeKey, open, guardSend, suspend, getRevision } =
    useCommentEditor();
  const navigationRevision = useRef(0);
  const mounted = useRef(true);
  useEffect(() => {
    if (selectedArtifact) navigationRevision.current += 1;
  }, [selectedArtifact]);
  useEffect(() => {
    mounted.current = true;
    return () => {
      mounted.current = false;
    };
  }, []);

  const sourceRects = useCallback(
    (id: string): DOMRect[] => {
      const entry = getPendingSelection(id);
      if (!entry) return [];
      const documentId =
        documents.viewerIdentity.openViewerDocumentIdForBackendId(
          entry.backendDocumentId,
        ) ?? entry.viewerDocumentId;
      if (
        documents.getViewerSnapshot().viewerState.activeDocumentId !==
        documentId
      )
        return [];
      const layout = geometry.getViewerLayoutElements();
      if (!layout) return [];
      const origin = layout.scrollerElement.getBoundingClientRect();
      const rects: DOMRect[] = [];
      for (const region of entry.highlightRegions) {
        const rect = geometry.getPageRectContentPosition(
          documentId,
          region.page_index,
          regionToHighlightRect(region),
        );
        if (!rect) continue;
        const left = origin.left + rect.origin.x;
        const top = origin.top + rect.origin.y;
        rects.push(new DOMRect(left, top, rect.size.width, rect.size.height));
      }
      return rects;
    },
    [documents, geometry, getPendingSelection],
  );

  const remove = useCallback(
    (id: string) => {
      const entry = getPendingSelection(id);
      if (!entry || entry.submissionId) return;
      navigationRevision.current += 1;
      suspend(pdfCommentEditorKey(scope.projectId, id));
      removeEntries([entry]);
    },
    [getPendingSelection, removeEntries, scope.projectId, suspend],
  );

  const edit = useCallback(
    async (id: string, navigate = true, returnFocus?: HTMLElement | null) => {
      const entry = getPendingSelection(id);
      if (!entry || entry.submissionId) return false;
      const key = pdfCommentEditorKey(scope.projectId, id);
      // Revealing this editor must preserve its unchecked buffer. Switching
      // entries still requires confirmation of the current comment.
      if (activeKey !== key && !guardSend()) return false;
      const requestRevision = ++navigationRevision.current;
      const editorRevision = getRevision();
      if (navigate) {
        const navigated = await highlights.highlightBackendDocumentRegions(
          entry.backendDocumentId,
          entry.highlightRegions,
          { navigationRegions: entry.highlightRegions },
        );
        if (
          !navigated ||
          !mounted.current ||
          navigationRevision.current !== requestRevision ||
          getRevision() !== editorRevision ||
          !getPendingSelection(id)
        )
          return false;
      }
      const current = getPendingSelection(id);
      if (!current || current.submissionId) return false;
      const accepted = open({
        key,
        initialValue: current.commentBuffer ?? current.comment ?? "",
        savedValue: current.comment ?? "",
        onChange: (text) => setPendingSelectionCommentBuffer(id, text),
        onSave: (text) => {
          setPendingSelectionCommentBuffer(id, text);
          savePendingSelectionComment(id);
        },
        onDismissEmpty: () => dismissPendingSelectionComment(id),
        onDelete: () => remove(id),
        // Page layout normally survives virtualization. If it is temporarily
        // unavailable, keep Save/Delete reachable in the PDF pane; the entry's
        // pencil uses the existing source navigation to restore its geometry.
        getAnchorRect: () =>
          sourceRects(id)[0] ??
          geometry
            .getViewerLayoutElements()
            ?.viewportElement.getBoundingClientRect() ??
          null,
        getBoundaryRect: () =>
          geometry
            .getViewerLayoutElements()
            ?.viewportElement.getBoundingClientRect() ?? null,
        subscribeToLayout: (listener) => {
          const unsubscribe = geometry.subscribeToPdfViewportChanges(
            current.viewerDocumentId,
            listener,
          );
          const target = geometry.getViewerLayoutMutationTarget();
          const observer = target ? new MutationObserver(listener) : null;
          if (target)
            observer?.observe(target, {
              childList: true,
              attributes: true,
              subtree: true,
            });
          return () => {
            unsubscribe();
            observer?.disconnect();
          };
        },
        returnFocus:
          returnFocus ??
          Array.from(
            document.querySelectorAll<HTMLElement>("[data-pdf-comment-marker]"),
          ).find((marker) => marker.dataset.pdfCommentMarker === id),
      });
      if (accepted) beginPendingSelectionComment(id);
      return accepted;
    },
    [
      activeKey,
      beginPendingSelectionComment,
      dismissPendingSelectionComment,
      geometry,
      getPendingSelection,
      getRevision,
      guardSend,
      highlights,
      open,
      remove,
      savePendingSelectionComment,
      scope.projectId,
      setPendingSelectionCommentBuffer,
      sourceRects,
    ],
  );
  return { edit, remove, sourceRects };
}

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
  const { pendingSelections, scope, getPendingSelection } = useSelection();
  const { removePendingEntries, openPendingSelectionComment } =
    usePdfViewerSelection();
  const { suspend } = useCommentEditor();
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
        onDelete: () => {
          const current = getPendingSelection(entry.id);
          if (!current || current.submissionId) return;
          suspend(pdfCommentEditorKey(scope.projectId, entry.id));
          removePendingEntries([current]);
        },
      }))}
    />
  );
}

export function PendingPdfCommentMarkers() {
  const { pendingSelections } = useSelection();
  return pendingSelections.length ? <PopulatedPdfCommentMarkers /> : null;
}

function PopulatedPdfCommentMarkers() {
  const { selectedArtifact } = useWorkspaceArtifact();
  const { pendingSelections, scope } = useSelection();
  const { removePendingEntries } = usePdfViewerSelection();
  const { edit, sourceRects } = usePdfCommentActions(removePendingEntries);
  const { geometry } = usePdfAdapterGeometry();
  const { viewerState } = usePdfViewerDocument();
  const { activeKey, suspend } = useCommentEditor();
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

  useEffect(() => {
    if (activeKey?.startsWith(`pdf:${scope.projectId}:`)) {
      const entry = pendingSelections.find(
        (candidate) =>
          pdfCommentEditorKey(scope.projectId, candidate.id) === activeKey,
      );
      if (
        selectedArtifact ||
        !entry ||
        entry.viewerDocumentId !== viewerState.activeDocumentId
      )
        suspend(activeKey);
    }
  }, [
    activeKey,
    pendingSelections,
    scope.projectId,
    selectedArtifact,
    suspend,
    viewerState.activeDocumentId,
  ]);

  useEffect(() => {
    if (activeKey || selectedArtifact) return;
    const entry = pendingSelections.find(
      (candidate) =>
        candidate.commentBuffer !== undefined &&
        !candidate.submissionId &&
        candidate.viewerDocumentId === viewerState.activeDocumentId &&
        positions[candidate.id],
    );
    if (entry) void edit(entry.id, false);
  }, [
    activeKey,
    edit,
    pendingSelections,
    positions,
    selectedArtifact,
    viewerState.activeDocumentId,
  ]);

  useEffect(
    () => () => {
      if (activeKey?.startsWith(`pdf:${scope.projectId}:`)) suspend(activeKey);
    },
    [activeKey, scope.projectId, suspend],
  );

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

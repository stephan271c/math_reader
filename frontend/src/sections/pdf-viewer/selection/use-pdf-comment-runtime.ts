import { useCallback, useEffect, useLayoutEffect, useRef } from "react";
import { useLatestRef } from "@/hooks/use-latest-ref";
import { regionToHighlightRect } from "@/lib/pdf/highlights";
import {
  useSelection,
  type PendingSelectionEntry,
} from "@/providers/selection";
import { usePdfAdapterGeometry } from "@/sections/pdf-viewer/adapter/pdf-viewer-adapter-context";
import { usePdfViewerDocument } from "@/sections/pdf-viewer/pdf-viewer-document-context";
import { usePdfViewerHighlights } from "@/sections/pdf-viewer/pdf-viewer-highlight-context";
import { useWorkspaceArtifact } from "@/sections/workspace/workspace-artifact-context";
import { useCommentEditor } from "@/sections/chat/attachments/comment-editor";
import type { PdfCommentOpenOutcome } from "./pdf-viewer-selection-context";

export function pdfCommentEditorKey(projectId: string, entryId: string) {
  return `pdf:${projectId}:${entryId}`;
}

export function usePdfCommentRuntime(
  removeEntries: (
    entries: readonly Pick<PendingSelectionEntry, "id">[],
  ) => void,
) {
  const {
    scope,
    pendingSelections,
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
  const activeKeyRef = useLatestRef(activeKey);
  const navigationRevision = useRef(0);
  const mounted = useRef(true);
  useLayoutEffect(() => {
    if (selectedArtifact) navigationRevision.current += 1;
  }, [selectedArtifact]);
  useLayoutEffect(() => {
    mounted.current = true;
    return () => {
      mounted.current = false;
      navigationRevision.current += 1;
      // This is an editor key, not a DOM ref; cleanup must retire the latest editor.
      // eslint-disable-next-line react-hooks/exhaustive-deps
      const key = activeKeyRef.current;
      if (key?.startsWith(`pdf:${scope.projectId}:`)) suspend(key);
    };
  }, [activeKeyRef, scope.projectId, suspend]);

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
    async (
      id: string,
      navigate = true,
      returnFocus?: HTMLElement | null,
    ): Promise<PdfCommentOpenOutcome> => {
      const entry = getPendingSelection(id);
      if (!entry || entry.submissionId) return { status: "unavailable" };
      if (!navigate && selectedArtifact) return { status: "cancelled" };
      const key = pdfCommentEditorKey(scope.projectId, id);
      // Revealing this editor must preserve its unchecked buffer. Switching
      // entries still requires confirmation of the current comment.
      if (activeKey !== key && !guardSend()) return { status: "blocked" };
      const requestRevision = ++navigationRevision.current;
      const editorRevision = getRevision();
      if (navigate) {
        const navigated = await highlights.navigateBackendDocumentRegions(
          entry.backendDocumentId,
          entry.highlightRegions,
        );
        if (navigated.status === "failed") return navigated;
        if (
          navigated.status === "stale" ||
          !mounted.current ||
          navigationRevision.current !== requestRevision ||
          getRevision() !== editorRevision ||
          !getPendingSelection(id)
        )
          return { status: "cancelled" };
      }
      const current = getPendingSelection(id);
      if (!current || current.submissionId) return { status: "unavailable" };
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
      return { status: accepted ? "opened" : "blocked" };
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
      selectedArtifact,
      setPendingSelectionCommentBuffer,
      sourceRects,
    ],
  );
  useLayoutEffect(() => {
    if (!activeKey?.startsWith(`pdf:${scope.projectId}:`)) return;
    const entry = pendingSelections.find(
      (candidate) =>
        pdfCommentEditorKey(scope.projectId, candidate.id) === activeKey,
    );
    const viewerDocumentId =
      entry &&
      (documents.viewerIdentity.openViewerDocumentIdForBackendId(
        entry.backendDocumentId,
      ) ??
        entry.viewerDocumentId);
    if (
      selectedArtifact ||
      !entry ||
      entry.submissionId ||
      viewerDocumentId !== documents.viewerState.activeDocumentId
    ) {
      suspend(activeKey);
    }
  }, [
    activeKey,
    documents,
    pendingSelections,
    scope.projectId,
    selectedArtifact,
    suspend,
  ]);

  useEffect(() => {
    if (activeKey || selectedArtifact) return;
    const entry = pendingSelections.find(
      (candidate) =>
        candidate.commentBuffer !== undefined &&
        !candidate.submissionId &&
        (documents.viewerIdentity.openViewerDocumentIdForBackendId(
          candidate.backendDocumentId,
        ) ?? candidate.viewerDocumentId) ===
          documents.viewerState.activeDocumentId,
    );
    // Restoration follows pane/document visibility, independently of marker
    // mounting or page geometry. The editor can anchor to the pane while a
    // virtualized source page is unavailable.
    if (entry) void edit(entry.id, false);
  }, [activeKey, documents, edit, pendingSelections, selectedArtifact]);

  return { edit, remove, sourceRects };
}

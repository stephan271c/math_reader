"use client";

import { MessageCircle } from "lucide-react";

import { useDocumentChatAnchors } from "@/hooks/use-server-state";
import {
  Tooltip,
  TooltipContent,
  TooltipTrigger,
} from "@/components/ui/tooltip";
import { useWorkspaceScope } from "@/sections/workspace/workspace-scope";
import { useWorkspaceNavigation } from "@/sections/workspace/workspace-navigation";
import { usePdfViewerGeometry } from "@/sections/pdf-viewer/pdf-viewer-geometry-context";
import { usePdfViewerDocument } from "@/sections/pdf-viewer/pdf-viewer-document-context";
import { useChatAnchorPositions } from "./use-chat-anchor-positions";
import { useVisibleChatAnchorPageRange } from "./use-visible-chat-anchor-page-range";

export function ChatAnchorOverlay() {
  const { apiUrl } = useWorkspaceScope();
  const { selectThreadById } = useWorkspaceNavigation();
  const { currentPageByDocument } = usePdfViewerDocument();
  const {
    activeViewerDocumentId,
    backendDocumentIdForViewerId,
    getPageRectContentPosition,
    getPageContentBounds,
    getViewerLayoutElements,
    getViewerLayoutMutationTarget,
    getVisiblePageNumbers,
    subscribeToPdfViewportChanges,
  } = usePdfViewerGeometry();
  const activeDocumentId = activeViewerDocumentId;
  const backendDocumentId = activeDocumentId
    ? backendDocumentIdForViewerId(activeDocumentId)
    : null;
  const currentPageNumber = activeDocumentId
    ? (currentPageByDocument[activeDocumentId] ?? 1)
    : 1;
  const visiblePageRange = useVisibleChatAnchorPageRange({
    activeViewerDocumentId: activeDocumentId,
    currentPageNumber,
    getVisiblePageNumbers,
    subscribeToPdfViewportChanges,
  });
  const anchors = useDocumentChatAnchors(
    apiUrl,
    backendDocumentId ?? "",
    visiblePageRange?.pageStart ?? 0,
    visiblePageRange?.pageEnd ?? 0,
    Boolean(backendDocumentId && visiblePageRange),
  );

  const { overlayRef, positions } = useChatAnchorPositions({
    activeBackendDocumentId: backendDocumentId,
    activeViewerDocumentId: activeDocumentId,
    anchors,
    getPageContentBounds,
    getPageRectContentPosition,
    getViewerLayoutElements,
    getViewerLayoutMutationTarget,
    subscribeToPdfViewportChanges,
  });

  return (
    <div ref={overlayRef} className="pointer-events-none absolute inset-0 z-20">
      {positions.map((anchor) => (
        <Tooltip key={anchor.id}>
          <TooltipTrigger asChild>
            <button
              type="button"
              className="pointer-events-auto absolute flex size-6 items-center justify-center rounded-full border border-[#2F6868]/30 bg-white text-[#2F6868] shadow-sm hover:bg-[#2F6868] hover:text-white"
              style={{ left: anchor.left, top: anchor.top }}
              onClick={() => {
                selectThreadById(anchor.threadId);
              }}
            >
              <MessageCircle className="size-3.5" />
              <span className="sr-only">{anchor.preview}</span>
            </button>
          </TooltipTrigger>
          <TooltipContent>{anchor.preview}</TooltipContent>
        </Tooltip>
      ))}
    </div>
  );
}

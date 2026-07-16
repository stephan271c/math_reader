"use client";

import { MessageCircle } from "lucide-react";

import { useDocumentChatAnchors } from "@/hooks/use-server-state";
import type { DocumentChatAnchorRead } from "@/lib/api/backend";
import {
  Tooltip,
  TooltipContent,
  TooltipTrigger,
} from "@/components/ui/tooltip";
import { useWorkspaceScope } from "@/sections/workspace/workspace-scope";
import { useWorkspaceNavigation } from "@/sections/workspace/workspace-navigation";
import { usePdfViewerGeometry } from "@/sections/pdf-viewer/pdf-viewer-geometry-context";
import { useChatAnchorPositions } from "./use-chat-anchor-positions";

const EMPTY_CHAT_ANCHORS: DocumentChatAnchorRead[] = [];

export function ChatAnchorOverlay() {
  const { apiUrl } = useWorkspaceScope();
  const { selectThreadById } = useWorkspaceNavigation();
  const {
    activeViewerDocumentId,
    backendDocumentIdForViewerId,
    getPageRectContentPosition,
    getPageContentBounds,
    getViewerLayoutElements,
    getViewerLayoutMutationTarget,
    subscribeToPdfViewportChanges,
  } = usePdfViewerGeometry();
  const activeDocumentId = activeViewerDocumentId;
  const backendDocumentId = activeDocumentId
    ? backendDocumentIdForViewerId(activeDocumentId)
    : null;
  const anchorsQuery = useDocumentChatAnchors(apiUrl, backendDocumentId ?? "", {
    enabled: Boolean(backendDocumentId),
  });
  const anchors = anchorsQuery.data ?? EMPTY_CHAT_ANCHORS;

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

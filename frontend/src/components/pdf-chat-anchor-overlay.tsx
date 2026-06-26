"use client";

import { useMemo } from "react";
import { MessageCircle } from "lucide-react";
import { useQueryState } from "nuqs";

import {
  Tooltip,
  TooltipContent,
  TooltipTrigger,
} from "@/components/ui/tooltip";
import { usePdfViewer } from "@/providers/PdfViewer";
import { useChatAnchorPositions } from "./use-chat-anchor-positions";

export function ChatAnchorOverlay() {
  const [, setThreadId] = useQueryState("threadId");
  const {
    viewerRef,
    viewerState,
    chatAnchorsByDocument,
    backendDocumentIdForViewerId,
    getPageRectContentPosition,
    getPageContentBounds,
    subscribeToPdfViewportChanges,
  } = usePdfViewer();
  const activeDocumentId = viewerState.activeDocumentId;
  const backendDocumentId = activeDocumentId
    ? backendDocumentIdForViewerId(activeDocumentId)
    : null;
  const anchors = useMemo(
    () =>
      backendDocumentId ? (chatAnchorsByDocument[backendDocumentId] ?? []) : [],
    [backendDocumentId, chatAnchorsByDocument],
  );

  const { overlayRef, positions } = useChatAnchorPositions({
    activeDocumentId,
    anchors,
    getPageContentBounds,
    getPageRectContentPosition,
    subscribeToPdfViewportChanges,
    viewerRef,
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
                void setThreadId(anchor.threadId);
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

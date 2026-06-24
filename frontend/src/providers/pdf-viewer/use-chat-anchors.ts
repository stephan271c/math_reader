import { useCallback, useState, type RefObject } from "react";

import {
  listDocumentChatAnchors,
  type DocumentChatAnchorRead,
} from "@/lib/backend-api";
import { removeChatAnchorsForThreadFromCache } from "@/lib/chat-anchor-cache";
import { logApiError } from "@/lib/frontend-logger";
import {
  backendDocumentIdForViewerId,
  type ViewerState,
} from "@/lib/pdf-viewer-state";
import type { ChatAnchorRefreshOptions } from "./types";

interface UseChatAnchorsOptions {
  apiUrl: string;
  viewerDocumentsRef: RefObject<ViewerState["documents"]>;
}

interface RefreshChatAnchorsWhenCurrentOptions {
  applyAnchors: (
    backendDocumentId: string,
    anchors: DocumentChatAnchorRead[],
  ) => void;
  backendDocumentId: string;
  isCurrent?: () => boolean;
  listAnchors: () => Promise<DocumentChatAnchorRead[]>;
  onError: (error: unknown) => void;
}

function refreshIsCurrent(isCurrent: (() => boolean) | undefined): boolean {
  return isCurrent ? isCurrent() : true;
}

export async function refreshChatAnchorsWhenCurrent({
  applyAnchors,
  backendDocumentId,
  isCurrent,
  listAnchors,
  onError,
}: RefreshChatAnchorsWhenCurrentOptions): Promise<void> {
  if (!backendDocumentId || !refreshIsCurrent(isCurrent)) {
    return;
  }
  try {
    const anchors = await listAnchors();
    if (!refreshIsCurrent(isCurrent)) {
      return;
    }
    applyAnchors(backendDocumentId, anchors);
  } catch (error) {
    if (!refreshIsCurrent(isCurrent)) {
      return;
    }
    onError(error);
  }
}

export function useChatAnchors({
  apiUrl,
  viewerDocumentsRef,
}: UseChatAnchorsOptions) {
  const [chatAnchorsByDocument, setChatAnchorsByDocument] = useState<
    Record<string, DocumentChatAnchorRead[]>
  >({});

  const refreshBackendDocumentChatAnchors = useCallback(
    async (
      backendDocumentId: string,
      options: ChatAnchorRefreshOptions = {},
    ) => {
      if (!apiUrl) return;
      await refreshChatAnchorsWhenCurrent({
        applyAnchors: (targetDocumentId, anchors) => {
          setChatAnchorsByDocument((current) => ({
            ...current,
            [targetDocumentId]: anchors,
          }));
        },
        backendDocumentId,
        isCurrent: options.isCurrent,
        listAnchors: () => listDocumentChatAnchors(apiUrl, backendDocumentId),
        onError: (error) => {
          logApiError("Failed to refresh document chat anchors", error);
        },
      });
    },
    [apiUrl],
  );

  const removeChatAnchorsForThread = useCallback((threadId: string) => {
    setChatAnchorsByDocument((current) =>
      removeChatAnchorsForThreadFromCache(current, threadId),
    );
  }, []);

  const clearChatAnchors = useCallback(() => {
    setChatAnchorsByDocument({});
  }, []);

  const clearChatAnchorsForViewerDocument = useCallback(
    (viewerDocumentId: string) => {
      setChatAnchorsByDocument((current) => {
        const next = { ...current };
        const backendDocumentId = backendDocumentIdForViewerId(
          { documents: viewerDocumentsRef.current },
          viewerDocumentId,
        );
        if (backendDocumentId) delete next[backendDocumentId];
        return next;
      });
    },
    [viewerDocumentsRef],
  );

  return {
    chatAnchorsByDocument,
    clearChatAnchors,
    clearChatAnchorsForViewerDocument,
    refreshBackendDocumentChatAnchors,
    removeChatAnchorsForThread,
  };
}

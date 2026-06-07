import { useCallback, useState, type RefObject } from "react";

import {
  listDocumentChatAnchors,
  type DocumentChatAnchorRead,
} from "@/lib/backend-api";
import { removeChatAnchorsForThreadFromCache } from "@/lib/chat-anchor-cache";
import { logApiError } from "@/lib/frontend-logger";

interface UseChatAnchorsOptions {
  apiUrl: string;
  idMapRef: RefObject<Map<string, string>>;
}

export function useChatAnchors({ apiUrl, idMapRef }: UseChatAnchorsOptions) {
  const [chatAnchorsByDocument, setChatAnchorsByDocument] = useState<
    Record<string, DocumentChatAnchorRead[]>
  >({});

  const refreshDocumentChatAnchors = useCallback(
    async (documentId: string) => {
      const backendDocumentId = idMapRef.current.get(documentId) ?? documentId;
      if (!apiUrl || !backendDocumentId) return;
      try {
        const anchors = await listDocumentChatAnchors(
          apiUrl,
          backendDocumentId,
        );
        setChatAnchorsByDocument((current) => ({
          ...current,
          [backendDocumentId]: anchors,
          [documentId]: anchors,
        }));
      } catch (error) {
        logApiError("Failed to refresh document chat anchors", error);
      }
    },
    [apiUrl, idMapRef],
  );

  const removeChatAnchorsForThread = useCallback((threadId: string) => {
    setChatAnchorsByDocument((current) =>
      removeChatAnchorsForThreadFromCache(current, threadId),
    );
  }, []);

  const clearChatAnchors = useCallback(() => {
    setChatAnchorsByDocument({});
  }, []);

  const clearChatAnchorsForDocument = useCallback(
    (documentId: string) => {
      setChatAnchorsByDocument((current) => {
        const next = { ...current };
        delete next[documentId];
        const backendDocumentId = idMapRef.current.get(documentId);
        if (backendDocumentId) delete next[backendDocumentId];
        return next;
      });
    },
    [idMapRef],
  );

  return {
    chatAnchorsByDocument,
    clearChatAnchors,
    clearChatAnchorsForDocument,
    refreshDocumentChatAnchors,
    removeChatAnchorsForThread,
  };
}

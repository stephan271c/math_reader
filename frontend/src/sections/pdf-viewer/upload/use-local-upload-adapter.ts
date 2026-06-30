import { useMemo } from "react";

import type { ViewerState } from "@/lib/pdf-viewer-state";
import type { LocalUploadAdapterPort } from "./use-local-upload-actions";

interface UseLocalUploadAdapterOptions {
  getViewerState: () => ViewerState;
  openLocalBuffer: (input: {
    file: File;
    fileName: string;
    openDocumentIds: string[];
    tempId: string;
  }) => Promise<string>;
}

export function useLocalUploadAdapter({
  getViewerState,
  openLocalBuffer,
}: UseLocalUploadAdapterOptions): LocalUploadAdapterPort {
  return useMemo<LocalUploadAdapterPort>(
    () => ({
      hasPreview: (viewerDocumentId) =>
        getViewerState().openDocumentIds.includes(viewerDocumentId),
      openPreview: ({ file, fileName, tempId }) => {
        const openDocumentIds = [...getViewerState().openDocumentIds, tempId];
        return openLocalBuffer({
          file,
          fileName,
          openDocumentIds,
          tempId,
        }).then(() => undefined);
      },
    }),
    [getViewerState, openLocalBuffer],
  );
}

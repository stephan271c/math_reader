import { useMemo, type RefObject } from "react";

import type { ViewerState } from "@/lib/pdf-viewer-state";
import { resolvedDocumentOrder } from "@/providers/pdf-viewer/document-open-action-helpers";
import type { LocalUploadAdapterPort } from "./use-local-upload-actions";

interface UseLocalUploadAdapterOptions {
  openLocalBuffer: (input: {
    file: File;
    fileName: string;
    openDocumentIds: string[];
    tempId: string;
  }) => Promise<string>;
  viewerStateRef: RefObject<ViewerState>;
}

export function useLocalUploadAdapter({
  openLocalBuffer,
  viewerStateRef,
}: UseLocalUploadAdapterOptions): LocalUploadAdapterPort {
  return useMemo<LocalUploadAdapterPort>(
    () => ({
      hasPreview: (viewerDocumentId) =>
        viewerStateRef.current.openDocumentIds.includes(viewerDocumentId),
      openPreview: ({ file, fileName, tempId }) => {
        const openDocumentIds = [
          ...viewerStateRef.current.openDocumentIds,
          tempId,
        ];
        return openLocalBuffer({
          file,
          fileName,
          openDocumentIds,
          tempId,
        }).then(() => undefined);
      },
      resolveSelectedDocumentIds: ({
        backendDocumentIdOverrides = {},
        localUploadBackendDocumentIds,
      }) => {
        const viewerState = viewerStateRef.current;
        return resolvedDocumentOrder(
          viewerState.openDocumentIds,
          viewerState.documents,
          backendDocumentIdOverrides,
          { localUploadBackendDocumentIds },
        );
      },
    }),
    [openLocalBuffer, viewerStateRef],
  );
}

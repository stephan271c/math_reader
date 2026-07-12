import { useEffect, useMemo, useState, useSyncExternalStore } from "react";

import { LocalUploadDraftStore } from "./local-upload-draft-store";
import type { LocalUploadDraft } from "./local-upload-types";

export function localUploadBackendDocumentIdsByTempId(
  localUploadDraftsByTempId: Readonly<Record<string, LocalUploadDraft>>,
): Record<string, string> {
  const result: Record<string, string> = {};
  for (const [tempId, draft] of Object.entries(localUploadDraftsByTempId)) {
    if (draft.backendDocumentId) {
      result[tempId] = draft.backendDocumentId;
    }
  }
  return result;
}

export function useLocalUploadDrafts() {
  const [localUploadDraftStore] = useState(() => new LocalUploadDraftStore());

  useEffect(() => {
    localUploadDraftStore.activate();
    return () => localUploadDraftStore.dispose();
  }, [localUploadDraftStore]);

  const localUploadDraftsByTempId = useSyncExternalStore(
    localUploadDraftStore.subscribe,
    localUploadDraftStore.getSnapshot,
    localUploadDraftStore.getServerSnapshot,
  );

  const localUploadBackendDocumentIds = useMemo(
    () => localUploadBackendDocumentIdsByTempId(localUploadDraftsByTempId),
    [localUploadDraftsByTempId],
  );

  return {
    localUploadBackendDocumentIds,
    localUploadDraftStore,
    localUploadDraftsByTempId,
  };
}

export function useLocalUploadDraftCleanup({
  apiUrl,
  localUploadDraftStore,
  localUploadDraftsByTempId,
  openViewerDocumentIds,
  projectId,
}: {
  apiUrl: string;
  localUploadDraftStore: LocalUploadDraftStore;
  localUploadDraftsByTempId: Readonly<Record<string, LocalUploadDraft>>;
  openViewerDocumentIds: readonly string[];
  projectId: string;
}) {
  useEffect(() => {
    localUploadDraftStore.reconcileScope(apiUrl, projectId);
  }, [apiUrl, localUploadDraftStore, projectId]);

  useEffect(() => {
    localUploadDraftStore.reconcileOpenPreviews(openViewerDocumentIds);
  }, [localUploadDraftStore, localUploadDraftsByTempId, openViewerDocumentIds]);
}

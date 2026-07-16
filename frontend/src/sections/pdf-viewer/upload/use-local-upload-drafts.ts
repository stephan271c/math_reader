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

function sameStringRecord(
  left: Readonly<Record<string, string>>,
  right: Readonly<Record<string, string>>,
): boolean {
  const leftKeys = Object.keys(left);
  const rightKeys = Object.keys(right);
  return (
    leftKeys.length === rightKeys.length &&
    leftKeys.every((key) => left[key] === right[key])
  );
}

function createLocalUploadBackendDocumentIdSelector() {
  let previous: Record<string, string> = {};
  return (
    localUploadDraftsByTempId: Readonly<Record<string, LocalUploadDraft>>,
  ) => {
    const next = localUploadBackendDocumentIdsByTempId(
      localUploadDraftsByTempId,
    );
    if (sameStringRecord(previous, next)) return previous;
    previous = next;
    return next;
  };
}

export function useLocalUploadDrafts() {
  const [localUploadDraftStore] = useState(() => new LocalUploadDraftStore());
  const [selectLocalUploadBackendDocumentIds] = useState(
    createLocalUploadBackendDocumentIdSelector,
  );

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
    () => selectLocalUploadBackendDocumentIds(localUploadDraftsByTempId),
    [localUploadDraftsByTempId, selectLocalUploadBackendDocumentIds],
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

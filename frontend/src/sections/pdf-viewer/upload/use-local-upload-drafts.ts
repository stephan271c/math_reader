import { useCallback, useEffect, useMemo, useRef, useState } from "react";

import type {
  LocalUploadDraft,
  LocalUploadDraftPatch,
} from "./local-upload-types";

function hasText(value: unknown): value is string {
  return typeof value === "string" && value.trim().length > 0;
}

function requireLocalUploadTempId(tempId: string): string {
  if (!hasText(tempId)) {
    throw new Error("Local upload temp ID is required.");
  }
  return tempId.trim();
}

function requireLocalUploadProjectId(projectId: string): string {
  if (!hasText(projectId)) {
    throw new Error("Local upload project ID is required.");
  }
  return projectId.trim();
}

export function localUploadBackendDocumentIdsByTempId(
  localUploadDraftsByTempId: Record<string, LocalUploadDraft>,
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
  const [localUploadDraftsByTempId, setLocalUploadDraftsByTempId] = useState<
    Record<string, LocalUploadDraft>
  >({});
  const localUploadDraftsRef = useRef(localUploadDraftsByTempId);

  const commitLocalUploadDrafts = useCallback(
    (next: Record<string, LocalUploadDraft>) => {
      localUploadDraftsRef.current = next;
      setLocalUploadDraftsByTempId(next);
    },
    [],
  );

  const rememberLocalUploadDraft = useCallback(
    (draft: LocalUploadDraft) => {
      const tempId = requireLocalUploadTempId(draft.tempId);
      const projectId = requireLocalUploadProjectId(draft.projectId);
      commitLocalUploadDrafts({
        ...localUploadDraftsRef.current,
        [tempId]: {
          ...draft,
          tempId,
          projectId,
        },
      });
    },
    [commitLocalUploadDrafts],
  );

  const updateLocalUploadDraft = useCallback(
    (tempId: string, patch: LocalUploadDraftPatch) => {
      const trimmedTempId = requireLocalUploadTempId(tempId);
      const current = localUploadDraftsRef.current[trimmedTempId];
      if (!current) return;
      commitLocalUploadDrafts({
        ...localUploadDraftsRef.current,
        [trimmedTempId]: {
          ...current,
          ...patch,
          projectId: patch.projectId
            ? requireLocalUploadProjectId(patch.projectId)
            : current.projectId,
        },
      });
    },
    [commitLocalUploadDrafts],
  );

  const forgetLocalUploadDraft = useCallback(
    (tempId: string) => {
      const trimmedTempId = requireLocalUploadTempId(tempId);
      if (!(trimmedTempId in localUploadDraftsRef.current)) return;
      const next = { ...localUploadDraftsRef.current };
      delete next[trimmedTempId];
      commitLocalUploadDrafts(next);
    },
    [commitLocalUploadDrafts],
  );

  const retainLocalUploadDraftsForProject = useCallback(
    (projectId: string) => {
      const trimmedProjectId = requireLocalUploadProjectId(projectId);
      const next = Object.fromEntries(
        Object.entries(localUploadDraftsRef.current).filter(
          ([, draft]) => draft.projectId === trimmedProjectId,
        ),
      );
      if (
        Object.keys(next).length ===
        Object.keys(localUploadDraftsRef.current).length
      ) {
        return;
      }
      commitLocalUploadDrafts(next);
    },
    [commitLocalUploadDrafts],
  );

  const clearAllLocalUploadDrafts = useCallback(() => {
    if (Object.keys(localUploadDraftsRef.current).length === 0) return;
    commitLocalUploadDrafts({});
  }, [commitLocalUploadDrafts]);

  const localUploadBackendDocumentIds = useMemo(
    () => localUploadBackendDocumentIdsByTempId(localUploadDraftsByTempId),
    [localUploadDraftsByTempId],
  );

  return {
    clearAllLocalUploadDrafts,
    forgetLocalUploadDraft,
    localUploadBackendDocumentIds,
    localUploadDraftsByTempId,
    localUploadDraftsRef,
    rememberLocalUploadDraft,
    retainLocalUploadDraftsForProject,
    updateLocalUploadDraft,
  };
}

export function useLocalUploadDraftCleanup({
  apiUrl,
  clearAllLocalUploadDrafts,
  forgetLocalUploadDraft,
  localUploadDraftsByTempId,
  openViewerDocumentIds,
  projectId,
  retainLocalUploadDraftsForProject,
}: {
  apiUrl: string;
  clearAllLocalUploadDrafts: () => void;
  forgetLocalUploadDraft: (tempId: string) => void;
  localUploadDraftsByTempId: Record<string, LocalUploadDraft>;
  openViewerDocumentIds: string[];
  projectId: string;
  retainLocalUploadDraftsForProject: (projectId: string) => void;
}) {
  const scopeRef = useRef({ apiUrl, projectId });

  useEffect(() => {
    const previousScope = scopeRef.current;
    scopeRef.current = { apiUrl, projectId };
    if (previousScope.apiUrl !== apiUrl) {
      clearAllLocalUploadDrafts();
      return;
    }
    if (previousScope.projectId !== projectId) {
      if (hasText(projectId)) {
        retainLocalUploadDraftsForProject(projectId);
        return;
      }
      clearAllLocalUploadDrafts();
    }
  }, [
    apiUrl,
    clearAllLocalUploadDrafts,
    projectId,
    retainLocalUploadDraftsForProject,
  ]);

  useEffect(() => {
    const openDocumentIds = new Set(openViewerDocumentIds);
    for (const tempId of Object.keys(localUploadDraftsByTempId)) {
      if (!openDocumentIds.has(tempId)) {
        forgetLocalUploadDraft(tempId);
      }
    }
  }, [
    forgetLocalUploadDraft,
    localUploadDraftsByTempId,
    openViewerDocumentIds,
  ]);
}

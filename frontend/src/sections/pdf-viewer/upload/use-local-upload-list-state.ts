import { useMemo } from "react";
import { useMutationState } from "@tanstack/react-query";

import type { DocumentRead } from "@/lib/backend-api";
import type { ViewerState } from "@/lib/pdf-viewer-state";
import type {
  LocalUploadDraft,
  LocalUploadListState,
  LocalUploadListStateByTempId,
  UploadDocumentMutationSnapshot,
} from "./local-upload-types";
import { isUploadDocumentMutationVariables } from "./local-upload-types";
import { uploadErrorMessage } from "./upload-document-messages";
import { uploadDocumentMutationKeys } from "./use-upload-document";

function mutationByTempId(
  snapshots: UploadDocumentMutationSnapshot[],
): Record<string, UploadDocumentMutationSnapshot> {
  const result: Record<string, UploadDocumentMutationSnapshot> = {};
  for (const snapshot of snapshots) {
    const tempId = snapshot.variables?.tempId;
    if (!tempId) continue;
    result[tempId] = snapshot;
  }
  return result;
}

export function localUploadBackendDocumentIdsFromListState(
  localUploadListStateByTempId: LocalUploadListStateByTempId,
): Record<string, string> {
  const result: Record<string, string> = {};
  for (const [tempId, state] of Object.entries(localUploadListStateByTempId)) {
    if (state.backendDocumentId) {
      result[tempId] = state.backendDocumentId;
    }
  }
  return result;
}

export function deriveLocalUploadListStateByTempId(options: {
  localUploadDraftsByTempId: Record<string, LocalUploadDraft>;
  mutationSnapshots: UploadDocumentMutationSnapshot[];
  viewerState: ViewerState;
}): LocalUploadListStateByTempId {
  const mutationsByTempId = mutationByTempId(options.mutationSnapshots);
  const result: LocalUploadListStateByTempId = {};

  for (const viewerDocumentId of options.viewerState.openDocumentIds) {
    const document = options.viewerState.documents[viewerDocumentId];
    if (!document || document.source !== "local-upload") continue;

    const draft = options.localUploadDraftsByTempId[viewerDocumentId];
    const mutation = mutationsByTempId[viewerDocumentId];
    const backendDocumentId = draft?.backendDocumentId ?? mutation?.data?.id;

    if (document.status === "loading") {
      result[viewerDocumentId] = {
        backendDocumentId,
        canRetry: false,
        status: "opening",
      };
      continue;
    }

    if (mutation?.status === "pending") {
      result[viewerDocumentId] = {
        backendDocumentId,
        canRetry: false,
        status: "uploading",
      };
      continue;
    }

    if (mutation?.status === "error" && draft?.file) {
      result[viewerDocumentId] = {
        backendDocumentId,
        canRetry: true,
        errorMessage: mutation.error
          ? uploadErrorMessage(mutation.error)
          : "Upload failed.",
        status: "error",
      };
      continue;
    }

    if (backendDocumentId) {
      result[viewerDocumentId] = {
        backendDocumentId,
        canRetry: false,
        status: "synced",
      };
      continue;
    }
  }

  return result;
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null;
}

function isDocumentRead(value: unknown): value is DocumentRead {
  return isRecord(value) && typeof value.id === "string";
}

function mutationErrorSnapshot(error: unknown): Error | null | undefined {
  return error === null || error === undefined
    ? error
    : error instanceof Error
      ? error
      : undefined;
}

export function useLocalUploadMutationSnapshots(apiUrl: string) {
  return useMutationState<UploadDocumentMutationSnapshot>({
    filters: { mutationKey: uploadDocumentMutationKeys.all(apiUrl) },
    select: (mutation) => ({
      data: isDocumentRead(mutation.state.data)
        ? mutation.state.data
        : undefined,
      error: mutationErrorSnapshot(mutation.state.error),
      status: mutation.state.status,
      variables: isUploadDocumentMutationVariables(mutation.state.variables)
        ? mutation.state.variables
        : undefined,
    }),
  });
}

export function usePendingLocalUploadTempIds(apiUrl: string): Set<string> {
  const pendingTempIds = useMutationState<string | null>({
    filters: {
      mutationKey: uploadDocumentMutationKeys.all(apiUrl),
      status: "pending",
    },
    select: (mutation) => {
      const variables = isUploadDocumentMutationVariables(
        mutation.state.variables,
      )
        ? mutation.state.variables
        : undefined;
      return variables?.tempId ?? null;
    },
  });

  return useMemo(
    () =>
      new Set(pendingTempIds.filter((tempId): tempId is string => !!tempId)),
    [pendingTempIds],
  );
}

export function useLocalUploadListState(options: {
  apiUrl: string;
  localUploadDraftsByTempId: Record<string, LocalUploadDraft>;
  viewerState: ViewerState;
}): LocalUploadListStateByTempId {
  const mutationSnapshots = useLocalUploadMutationSnapshots(options.apiUrl);

  return useMemo(
    () =>
      deriveLocalUploadListStateByTempId({
        localUploadDraftsByTempId: options.localUploadDraftsByTempId,
        mutationSnapshots,
        viewerState: options.viewerState,
      }),
    [mutationSnapshots, options.localUploadDraftsByTempId, options.viewerState],
  );
}

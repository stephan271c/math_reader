import { useMemo } from "react";
import { useMutationState } from "@tanstack/react-query";

import { mutationKeys } from "@/lib/query-keys";
import type { ViewerState } from "@/lib/pdf-viewer-state";
import type {
  LocalUploadDraft,
  LocalUploadListStateByTempId,
} from "./local-upload-types";
import { isUploadDocumentMutationVariables } from "./local-upload-types";
import { uploadErrorMessage } from "./upload-document-messages";

export interface LocalUploadMutationDisplayInputs {
  pendingUploadTempIds: ReadonlySet<string>;
  uploadErrorByTempId: ReadonlyMap<string, Error | null | undefined>;
}

type UploadMutationAttemptStatus = "idle" | "pending" | "success" | "error";

interface UploadMutationAttempt {
  error: Error | null | undefined;
  status: UploadMutationAttemptStatus;
  submittedAt: number;
  tempId: string;
}

interface UploadMutationStateSnapshot {
  error: unknown;
  status: UploadMutationAttemptStatus;
  submittedAt: number;
  variables: unknown;
}

function uploadMutationAttemptFromState(
  state: UploadMutationStateSnapshot,
): UploadMutationAttempt | null {
  const variables = isUploadDocumentMutationVariables(state.variables)
    ? state.variables
    : null;
  if (!variables) return null;
  return {
    error: mutationErrorSnapshot(state.error),
    status: state.status,
    submittedAt: state.submittedAt,
    tempId: variables.tempId,
  };
}

function latestLocalUploadMutationDisplayInputs(
  attempts: readonly UploadMutationAttempt[],
): LocalUploadMutationDisplayInputs {
  const latestAttemptByTempId = new Map<
    string,
    { attempt: UploadMutationAttempt; order: number }
  >();

  attempts.forEach((attempt, order) => {
    const current = latestAttemptByTempId.get(attempt.tempId);
    if (
      !current ||
      attempt.submittedAt > current.attempt.submittedAt ||
      (attempt.submittedAt === current.attempt.submittedAt &&
        order > current.order)
    ) {
      latestAttemptByTempId.set(attempt.tempId, { attempt, order });
    }
  });

  const pendingUploadTempIds = new Set<string>();
  const uploadErrorByTempId = new Map<string, Error | null | undefined>();

  for (const { attempt } of latestAttemptByTempId.values()) {
    if (attempt.status === "pending") {
      pendingUploadTempIds.add(attempt.tempId);
      continue;
    }
    if (attempt.status === "error") {
      uploadErrorByTempId.set(attempt.tempId, attempt.error);
    }
  }

  return { pendingUploadTempIds, uploadErrorByTempId };
}

export function localUploadMutationDisplayInputsFromMutationStates(
  states: readonly UploadMutationStateSnapshot[],
): LocalUploadMutationDisplayInputs {
  return latestLocalUploadMutationDisplayInputs(
    states
      .map(uploadMutationAttemptFromState)
      .filter((attempt): attempt is UploadMutationAttempt => Boolean(attempt)),
  );
}

export function deriveLocalUploadListStateByTempId(options: {
  localUploadDraftsByTempId: Readonly<Record<string, LocalUploadDraft>>;
  pendingUploadTempIds: ReadonlySet<string>;
  uploadErrorByTempId: ReadonlyMap<string, Error | null | undefined>;
  viewerState: ViewerState;
}): LocalUploadListStateByTempId {
  const result: LocalUploadListStateByTempId = {};

  for (const viewerDocumentId of options.viewerState.openDocumentIds) {
    const document = options.viewerState.documents[viewerDocumentId];
    if (!document || document.source !== "local-upload") continue;

    const draft = options.localUploadDraftsByTempId[viewerDocumentId];
    const backendDocumentId = draft?.backendDocumentId;

    if (document.status === "loading") {
      result[viewerDocumentId] = {
        canRetry: false,
        status: "opening",
      };
      continue;
    }

    if (options.pendingUploadTempIds.has(viewerDocumentId)) {
      result[viewerDocumentId] = {
        canRetry: false,
        status: "uploading",
      };
      continue;
    }

    if (options.uploadErrorByTempId.has(viewerDocumentId) && draft?.file) {
      const error = options.uploadErrorByTempId.get(viewerDocumentId);
      result[viewerDocumentId] = {
        canRetry: true,
        errorMessage: error ? uploadErrorMessage(error) : "Upload failed.",
        status: "error",
      };
      continue;
    }

    if (backendDocumentId) {
      result[viewerDocumentId] = {
        canRetry: false,
        status: "synced",
      };
      continue;
    }
  }

  return result;
}

function mutationErrorSnapshot(error: unknown): Error | null | undefined {
  return error === null || error === undefined
    ? error
    : error instanceof Error
      ? error
      : undefined;
}

export function useLocalUploadMutationDisplayInputs(
  apiUrl: string,
): LocalUploadMutationDisplayInputs {
  const states = useMutationState<UploadMutationStateSnapshot>({
    filters: { mutationKey: mutationKeys.uploadDocument(apiUrl) },
    select: (mutation) => ({
      error: mutation.state.error,
      status: mutation.state.status,
      submittedAt: mutation.state.submittedAt,
      variables: mutation.state.variables,
    }),
  });

  return useMemo(
    () => localUploadMutationDisplayInputsFromMutationStates(states),
    [states],
  );
}

export function usePendingLocalUploadTempIds(apiUrl: string): Set<string> {
  const pendingTempIds = useMutationState<string | null>({
    filters: {
      mutationKey: mutationKeys.uploadDocument(apiUrl),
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
  localUploadDraftsByTempId: Readonly<Record<string, LocalUploadDraft>>;
  viewerState: ViewerState;
}): LocalUploadListStateByTempId {
  const { pendingUploadTempIds, uploadErrorByTempId } =
    useLocalUploadMutationDisplayInputs(options.apiUrl);

  return useMemo(
    () =>
      deriveLocalUploadListStateByTempId({
        localUploadDraftsByTempId: options.localUploadDraftsByTempId,
        pendingUploadTempIds,
        uploadErrorByTempId,
        viewerState: options.viewerState,
      }),
    [
      pendingUploadTempIds,
      uploadErrorByTempId,
      options.localUploadDraftsByTempId,
      options.viewerState,
    ],
  );
}

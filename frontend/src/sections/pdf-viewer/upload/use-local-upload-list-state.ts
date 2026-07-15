import { useMemo } from "react";
import { useMutationState } from "@tanstack/react-query";

import { mutationKeys } from "@/lib/query-keys";
import type { ViewerState } from "@/lib/pdf/viewer-state";
import type {
  LocalUploadDraft,
  LocalUploadListStateByTempId,
} from "./local-upload-types";
import { isUploadDocumentMutationVariables } from "./local-upload-types";

export interface LocalUploadMutationDisplayInputs {
  pendingUploadTempIds: ReadonlySet<string>;
  uploadErrorTempIds: ReadonlySet<string>;
}

type UploadMutationAttemptStatus = "idle" | "pending" | "success" | "error";

interface UploadMutationAttempt {
  status: UploadMutationAttemptStatus;
  submittedAt: number;
  tempId: string;
}

interface UploadMutationStateSnapshot {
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
  const uploadErrorTempIds = new Set<string>();

  for (const { attempt } of latestAttemptByTempId.values()) {
    if (attempt.status === "pending") {
      pendingUploadTempIds.add(attempt.tempId);
      continue;
    }
    if (attempt.status === "error") {
      uploadErrorTempIds.add(attempt.tempId);
    }
  }

  return { pendingUploadTempIds, uploadErrorTempIds };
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
  uploadErrorTempIds: ReadonlySet<string>;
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
        status: "opening",
      };
      continue;
    }

    if (options.pendingUploadTempIds.has(viewerDocumentId)) {
      result[viewerDocumentId] = {
        status: "uploading",
      };
      continue;
    }

    if (options.uploadErrorTempIds.has(viewerDocumentId) && draft?.file) {
      result[viewerDocumentId] = {
        status: "error",
      };
      continue;
    }

    if (backendDocumentId) {
      result[viewerDocumentId] = {
        status: "synced",
      };
      continue;
    }
  }

  return result;
}

export function useLocalUploadMutationDisplayInputs(
  apiUrl: string,
): LocalUploadMutationDisplayInputs {
  const states = useMutationState<UploadMutationStateSnapshot>({
    filters: { mutationKey: mutationKeys.uploadDocument(apiUrl) },
    select: (mutation) => ({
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

export function useLocalUploadListState(options: {
  apiUrl: string;
  localUploadDraftsByTempId: Readonly<Record<string, LocalUploadDraft>>;
  viewerState: ViewerState;
}): LocalUploadListStateByTempId {
  const { pendingUploadTempIds, uploadErrorTempIds } =
    useLocalUploadMutationDisplayInputs(options.apiUrl);

  return useMemo(
    () =>
      deriveLocalUploadListStateByTempId({
        localUploadDraftsByTempId: options.localUploadDraftsByTempId,
        pendingUploadTempIds,
        uploadErrorTempIds,
        viewerState: options.viewerState,
      }),
    [
      pendingUploadTempIds,
      uploadErrorTempIds,
      options.localUploadDraftsByTempId,
      options.viewerState,
    ],
  );
}

export interface LocalUploadDraft {
  tempId: string;
  projectId: string;
  fileName: string;
  file: File;
  backendDocumentId?: string;
  uploadRequestId?: string;
}

export type LocalUploadDraftPatch = Partial<
  Pick<
    LocalUploadDraft,
    "projectId" | "fileName" | "backendDocumentId" | "uploadRequestId"
  >
>;

export interface UploadDocumentMutationVariables {
  tempId: string;
  projectId: string;
  file: File;
  fileName: string;
  failureDescriptionPrefix?: string;
  requestId: string;
  storeGeneration: number;
}

export interface LocalUploadListState {
  canRetry: boolean;
  errorMessage?: string;
  status: "opening" | "uploading" | "error" | "synced";
}

export type LocalUploadListStateByTempId = Record<string, LocalUploadListState>;

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null;
}

function isBrowserFile(value: unknown): value is File {
  return typeof File === "undefined"
    ? isRecord(value) &&
        typeof value.name === "string" &&
        typeof value.arrayBuffer === "function"
    : value instanceof File;
}

export function isUploadDocumentMutationVariables(
  value: unknown,
): value is UploadDocumentMutationVariables {
  return (
    isRecord(value) &&
    typeof value.tempId === "string" &&
    typeof value.projectId === "string" &&
    typeof value.fileName === "string" &&
    typeof value.requestId === "string" &&
    typeof value.storeGeneration === "number" &&
    (value.failureDescriptionPrefix === undefined ||
      typeof value.failureDescriptionPrefix === "string") &&
    isBrowserFile(value.file)
  );
}

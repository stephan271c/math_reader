import type { DocumentRead } from "@/lib/backend-api";

export interface LocalUploadDraft {
  tempId: string;
  projectId: string;
  fileName: string;
  file: File;
  backendDocumentId?: string;
}

export type LocalUploadDraftPatch = Partial<
  Pick<LocalUploadDraft, "projectId" | "fileName" | "backendDocumentId">
>;

export interface UploadDocumentMutationVariables {
  tempId: string;
  projectId: string;
  file: File;
  fileName: string;
  failureDescriptionPrefix?: string;
}

export interface UploadDocumentMutationSnapshot {
  data?: DocumentRead;
  error?: Error | null;
  status: "idle" | "pending" | "success" | "error";
  variables?: UploadDocumentMutationVariables;
}

export interface LocalUploadListState {
  backendDocumentId?: string;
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
    (value.failureDescriptionPrefix === undefined ||
      typeof value.failureDescriptionPrefix === "string") &&
    isBrowserFile(value.file)
  );
}

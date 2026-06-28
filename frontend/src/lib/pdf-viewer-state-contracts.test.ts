import type {
  UploadingLocalViewerDocumentSnapshotOptions,
  ViewerDocumentSession,
} from "@/lib/pdf-viewer-state";

const legacyUploadStatusRejected = {
  id: "viewer-temp",
  name: "Local.pdf",
  status: "loaded",
  error: null,
  source: "local-upload",
  upload: { status: "uploading", attemptId: "upload-attempt-1" },
  // @ts-expect-error legacy uploadStatus is not part of the canonical model.
  uploadStatus: "uploading",
} satisfies ViewerDocumentSession;

const mixedLocalBackendIdentityRejected = {
  id: "viewer-temp",
  name: "Local.pdf",
  status: "loaded",
  error: null,
  source: "local-upload",
  // @ts-expect-error local sessions cannot carry top-level backend identity.
  backendDocumentId: "backend-doc",
  upload: { status: "error" },
} satisfies ViewerDocumentSession;

const annotationSaveStateRejected = {
  viewerId: "viewer-uploading-saving",
  name: "Uploading.pdf",
  status: "loaded",
  error: null,
  upload: { status: "uploading", attemptId: "upload-attempt-1" },
  // @ts-expect-error annotation save state is owned by the autosave runtime, not viewer state.
  annotationSave: { status: "saving", operationId: "save-operation-1" },
} satisfies UploadingLocalViewerDocumentSnapshotOptions;

const uploadingAttemptIdRejected = {
  viewerId: "viewer-uploading-attemptless",
  name: "Uploading.pdf",
  status: "loaded",
  error: null,
  // @ts-expect-error uploading local sessions require an upload attempt identity.
  upload: { status: "uploading" },
} satisfies UploadingLocalViewerDocumentSnapshotOptions;

void legacyUploadStatusRejected;
void mixedLocalBackendIdentityRejected;
void annotationSaveStateRejected;
void uploadingAttemptIdRejected;

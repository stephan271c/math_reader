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
  upload: { status: "uploading" },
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
  upload: { status: "uploading" },
  // @ts-expect-error annotation save state is owned by the autosave runtime, not viewer state.
  annotationSave: { status: "saving", operationId: "save-operation-1" },
} satisfies UploadingLocalViewerDocumentSnapshotOptions;

const uploadingAttemptIdRejected = {
  viewerId: "viewer-uploading-attempt",
  name: "Uploading.pdf",
  status: "loaded",
  error: null,
  upload: {
    status: "uploading",
    // @ts-expect-error upload attempts are not part of viewer display state.
    attemptId: "upload-attempt-1",
  },
} satisfies UploadingLocalViewerDocumentSnapshotOptions;

void legacyUploadStatusRejected;
void mixedLocalBackendIdentityRejected;
void annotationSaveStateRejected;
void uploadingAttemptIdRejected;

import type {
  FailedLocalViewerDocumentSnapshotOptions,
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
  annotationSave: { status: "idle" },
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
  annotationSave: { status: "idle" },
} satisfies ViewerDocumentSession;

const uploadingAnnotationSavingRejected = {
  viewerId: "viewer-uploading-saving",
  name: "Uploading.pdf",
  status: "loaded",
  error: null,
  upload: { status: "uploading", attemptId: "upload-attempt-1" },
  // @ts-expect-error uploading local constructor options only allow idle/deferred annotation state.
  annotationSave: { status: "saving", operationId: "save-operation-1" },
} satisfies UploadingLocalViewerDocumentSnapshotOptions;

const uploadingAnnotationSavedRejected = {
  viewerId: "viewer-uploading-saved",
  name: "Uploading.pdf",
  status: "loaded",
  error: null,
  upload: { status: "uploading", attemptId: "upload-attempt-1" },
  // @ts-expect-error uploading local constructor options only allow idle/deferred annotation state.
  annotationSave: { status: "saved", revision: 1 },
} satisfies UploadingLocalViewerDocumentSnapshotOptions;

const uploadingAttemptIdRejected = {
  viewerId: "viewer-uploading-attemptless",
  name: "Uploading.pdf",
  status: "loaded",
  error: null,
  // @ts-expect-error uploading local sessions require an upload attempt identity.
  upload: { status: "uploading" },
  annotationSave: { status: "idle" },
} satisfies UploadingLocalViewerDocumentSnapshotOptions;

const failedAnnotationSavingRejected = {
  viewerId: "viewer-failed-saving",
  name: "Failed.pdf",
  status: "loaded",
  error: null,
  upload: { status: "error" },
  // @ts-expect-error failed local constructor options only allow idle/deferred annotation state.
  annotationSave: { status: "saving", operationId: "save-operation-1" },
} satisfies FailedLocalViewerDocumentSnapshotOptions;

const failedAnnotationSavedRejected = {
  viewerId: "viewer-failed-saved",
  name: "Failed.pdf",
  status: "loaded",
  error: null,
  upload: { status: "error" },
  // @ts-expect-error failed local constructor options only allow idle/deferred annotation state.
  annotationSave: { status: "saved", revision: 1 },
} satisfies FailedLocalViewerDocumentSnapshotOptions;

void legacyUploadStatusRejected;
void mixedLocalBackendIdentityRejected;
void uploadingAnnotationSavingRejected;
void uploadingAnnotationSavedRejected;
void uploadingAttemptIdRejected;
void failedAnnotationSavingRejected;
void failedAnnotationSavedRejected;

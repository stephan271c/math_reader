import type { ViewerDocumentSession } from "@/lib/pdf-viewer-state";

const uploadLifecycleRejected = {
  id: "viewer-temp",
  name: "Local.pdf",
  status: "loaded",
  error: null,
  source: "local-upload",
  // @ts-expect-error upload lifecycle is owned by local upload state, not viewer sessions.
  upload: { status: "uploading" },
} satisfies ViewerDocumentSession;

const legacyUploadStatusRejected = {
  id: "viewer-temp",
  name: "Local.pdf",
  status: "loaded",
  error: null,
  source: "local-upload",
  // @ts-expect-error legacy uploadStatus is not part of the viewer model.
  uploadStatus: "uploading",
} satisfies ViewerDocumentSession;

const mixedLocalBackendIdentityRejected = {
  id: "viewer-temp",
  name: "Local.pdf",
  status: "loaded",
  error: null,
  source: "local-upload",
  // @ts-expect-error local viewer sessions cannot carry top-level backend identity.
  backendDocumentId: "backend-doc",
} satisfies ViewerDocumentSession;

const annotationSaveStateRejected = {
  id: "viewer-temp",
  name: "Local.pdf",
  status: "loaded",
  error: null,
  source: "local-upload",
  // @ts-expect-error annotation save state is owned by autosave runtime.
  annotationSave: { status: "saving", operationId: "save-operation-1" },
} satisfies ViewerDocumentSession;

void uploadLifecycleRejected;
void legacyUploadStatusRejected;
void mixedLocalBackendIdentityRejected;
void annotationSaveStateRejected;

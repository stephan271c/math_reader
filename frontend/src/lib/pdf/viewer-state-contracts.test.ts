import type {
  ViewerDocumentSession,
  ViewerState,
} from "@/lib/pdf/viewer-state";
import type { PdfViewerRuntimeSnapshot } from "@/sections/pdf-viewer/adapter/pdf-viewer-runtime-store";
import type {
  PdfAdapterSelectors,
  PdfAdapterState,
} from "@/sections/pdf-viewer/adapter/types";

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

function assertReadonlyViewerContracts(
  runtimeSnapshot: PdfViewerRuntimeSnapshot,
  adapterState: PdfAdapterState,
  selectors: PdfAdapterSelectors,
  viewerState: ViewerState,
) {
  // @ts-expect-error published document order cannot be appended to.
  runtimeSnapshot.viewerState.openDocumentIds.push("another-document");
  // @ts-expect-error published document order cannot be assigned through an index.
  runtimeSnapshot.viewerState.openDocumentIds[0] = "another-document";
  // @ts-expect-error published document maps cannot be assigned through an index.
  runtimeSnapshot.viewerState.documents["another-document"] =
    runtimeSnapshot.viewerState.documents["document-1"];
  // @ts-expect-error published document maps cannot have entries deleted.
  delete runtimeSnapshot.viewerState.documents["document-1"];

  const document = runtimeSnapshot.viewerState.documents["document-1"];
  if (document) {
    // @ts-expect-error published document records cannot be mutated.
    document.status = "error";
    if (document.source === "project") {
      const backendDocumentId: string = document.backendDocumentId;
      void backendDocumentId;
    }
  }

  // @ts-expect-error published page maps cannot be assigned through an index.
  runtimeSnapshot.currentPageByDocument["document-1"] = 2;
  // @ts-expect-error adapter state exposes the canonical readonly document order.
  adapterState.openViewerDocumentIds.splice(0, 1);
  // @ts-expect-error adapter state exposes the canonical readonly document map.
  delete adapterState.openDocuments["document-1"];
  // @ts-expect-error adapter state exposes the readonly page map.
  adapterState.pageByViewerDocumentId["document-1"] = 3;
  // @ts-expect-error selector viewer-state document maps use the canonical readonly shape.
  selectors.getViewerState().documents["document-1"] = document;
  // @ts-expect-error selector viewer state uses the canonical readonly shape.
  selectors.getViewerState().openDocumentIds.push("another-document");
  // @ts-expect-error selector page maps are readonly.
  selectors.getCurrentPageByDocument()["document-1"] = 4;
  // @ts-expect-error the canonical viewer state itself is readonly.
  viewerState.activeDocumentId = "another-document";
}

void assertReadonlyViewerContracts;

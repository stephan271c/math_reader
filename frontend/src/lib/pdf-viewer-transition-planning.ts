import {
  applyAnnotationSaveDeferredByUpload,
  applyAnnotationSaveFailed,
  applyAnnotationSaveQueued,
  applyAnnotationSaveStarted,
  applyLocalUploadFailed,
  applyLocalUploadSynced,
  backendDocumentIdForViewerDocument,
  isPersistableViewerDocument,
  type PersistableViewerDocumentSession,
  type ViewerDocumentSession,
  type ViewerState,
} from "@/lib/pdf-viewer-state";
import { requireCurrentLocalUploadAttempt } from "@/lib/pdf-viewer-state-invariants";

export type AnnotationSaveStartCommand = {
  type: "run-annotation-save";
  viewerDocumentId: string;
  backendDocumentId: string;
  operationId: string;
};

export type AnnotationSaveStartPlan =
  | {
      kind: "run-annotation-save";
      nextState: ViewerState;
      command: AnnotationSaveStartCommand;
    }
  | {
      kind:
        | "defer-annotation-save"
        | "queue-annotation-save"
        | "ignore-stale-save-start";
      nextState: ViewerState;
      command: null;
    };

export type AnnotationSaveFailureCompletionCommand = {
  type: "report-annotation-save-failure";
  viewerDocumentId: string;
  backendDocumentId: string;
  operationId: string;
};

export type AnnotationSaveFailureCompletionPlan =
  | {
      kind: "apply-annotation-save-failure";
      nextState: ViewerState;
      command: AnnotationSaveFailureCompletionCommand;
    }
  | {
      kind: "ignore-stale-save-failure";
      nextState: ViewerState;
      command: null;
    };

export type LocalUploadCompletionCommand =
  | {
      type: "run-upload-success-effects";
      viewerDocumentId: string;
      backendDocumentId: string;
      uploadAttemptId: string;
    }
  | {
      type: "run-upload-failure-effects";
      viewerDocumentId: string;
      message: string;
      uploadAttemptId: string;
    };

export type LocalUploadCompletionPlan =
  | {
      kind: "run-upload-success-effects" | "run-upload-failure-effects";
      nextState: ViewerState;
      command: LocalUploadCompletionCommand;
    }
  | {
      kind: "ignore-stale-completion";
      nextState: ViewerState;
      command: null;
    };

function isExplicitStaleUploadAttempt(
  document: ViewerDocumentSession | undefined,
  uploadAttemptId: string,
): boolean {
  return (
    document?.source === "local-upload" &&
    (document.upload.status !== "uploading" ||
      document.upload.attemptId !== uploadAttemptId)
  );
}

function currentAnnotationSaveOperationMatches(
  document: ViewerDocumentSession | undefined,
  expectedBackendDocumentId: string,
  operationId: string,
): document is PersistableViewerDocumentSession {
  return (
    isPersistableViewerDocument(document) &&
    backendDocumentIdForViewerDocument(document) === expectedBackendDocumentId &&
    document.annotationSave.status === "saving" &&
    document.annotationSave.operationId === operationId
  );
}

export function planAnnotationSaveStart(
  state: ViewerState,
  viewerDocumentId: string,
  expectedBackendDocumentId: string | null,
  operationId: string,
): AnnotationSaveStartPlan {
  const document = state.documents[viewerDocumentId];
  if (!document) {
    return {
      kind: "ignore-stale-save-start",
      nextState: state,
      command: null,
    };
  }
  if (!isPersistableViewerDocument(document)) {
    return {
      kind: "defer-annotation-save",
      nextState: applyAnnotationSaveDeferredByUpload(state, viewerDocumentId),
      command: null,
    };
  }

  const backendDocumentId = backendDocumentIdForViewerDocument(document);
  if (
    expectedBackendDocumentId === null ||
    backendDocumentId !== expectedBackendDocumentId
  ) {
    return {
      kind: "ignore-stale-save-start",
      nextState: state,
      command: null,
    };
  }

  if (document.annotationSave.status === "saving") {
    return {
      kind: "queue-annotation-save",
      nextState: applyAnnotationSaveQueued(state, viewerDocumentId),
      command: null,
    };
  }

  return {
    kind: "run-annotation-save",
    nextState: applyAnnotationSaveStarted(state, viewerDocumentId, operationId),
    command: {
      type: "run-annotation-save",
      viewerDocumentId,
      backendDocumentId,
      operationId,
    },
  };
}

export function planAnnotationSaveFailedCompletion(
  state: ViewerState,
  viewerDocumentId: string,
  expectedBackendDocumentId: string,
  operationId: string,
): AnnotationSaveFailureCompletionPlan {
  const document = state.documents[viewerDocumentId];
  if (
    !currentAnnotationSaveOperationMatches(
      document,
      expectedBackendDocumentId,
      operationId,
    )
  ) {
    return {
      kind: "ignore-stale-save-failure",
      nextState: state,
      command: null,
    };
  }

  return {
    kind: "apply-annotation-save-failure",
    nextState: applyAnnotationSaveFailed(state, viewerDocumentId),
    command: {
      type: "report-annotation-save-failure",
      viewerDocumentId,
      backendDocumentId: expectedBackendDocumentId,
      operationId,
    },
  };
}

export function planLocalUploadSyncedCompletion(
  state: ViewerState,
  viewerDocumentId: string,
  uploadAttemptId: string,
  backendDocumentId: string,
  fallbackName?: string,
): LocalUploadCompletionPlan {
  const document = state.documents[viewerDocumentId];
  if (isExplicitStaleUploadAttempt(document, uploadAttemptId)) {
    return {
      kind: "ignore-stale-completion",
      nextState: state,
      command: null,
    };
  }
  requireCurrentLocalUploadAttempt(
    state,
    viewerDocumentId,
    uploadAttemptId,
    "local upload sync completion",
  );

  return {
    kind: "run-upload-success-effects",
    nextState: applyLocalUploadSynced(
      state,
      viewerDocumentId,
      backendDocumentId,
      fallbackName,
    ),
    command: {
      type: "run-upload-success-effects",
      viewerDocumentId,
      backendDocumentId,
      uploadAttemptId,
    },
  };
}

export function planLocalUploadFailedCompletion(
  state: ViewerState,
  viewerDocumentId: string,
  uploadAttemptId: string,
  message: string,
  fallbackName?: string,
): LocalUploadCompletionPlan {
  const document = state.documents[viewerDocumentId];
  if (isExplicitStaleUploadAttempt(document, uploadAttemptId)) {
    return {
      kind: "ignore-stale-completion",
      nextState: state,
      command: null,
    };
  }
  requireCurrentLocalUploadAttempt(
    state,
    viewerDocumentId,
    uploadAttemptId,
    "local upload failure completion",
  );

  return {
    kind: "run-upload-failure-effects",
    nextState: applyLocalUploadFailed(
      state,
      viewerDocumentId,
      message,
      fallbackName,
    ),
    command: {
      type: "run-upload-failure-effects",
      viewerDocumentId,
      message,
      uploadAttemptId,
    },
  };
}

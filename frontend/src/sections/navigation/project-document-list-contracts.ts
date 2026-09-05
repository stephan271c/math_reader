import type { ProjectDocumentSummaryRead } from "@/lib/api/backend";
import { documentStatusLabelForDocument } from "@/lib/document-status";
import type {
  ViewerDocumentSnapshot,
  ViewerState,
} from "@/lib/pdf/viewer-state";
import type { LocalDocumentUploadListStateByViewerId } from "@/sections/pdf-viewer/pdf-viewer-upload-context";
import {
  documentProcessingRetryIntentsForDocument,
  type DocumentProcessingRetryIntent,
} from "@/sections/navigation/document-processing-retry";

export interface DocumentRetryAction {
  disabled: boolean;
  id: string;
  label: string;
  loading: boolean;
  onClick: () => void;
}

interface DocumentCardAction {
  label: string;
  onClick: () => void;
}

export interface ProjectDocumentListItem {
  active: boolean;
  actionsDisabled: boolean;
  cardAction: DocumentCardAction;
  closeAction?: {
    label: string;
    onClick: () => void;
  };
  error?: string | null;
  id: string;
  removeAction: {
    label: string;
    onClick: () => void;
  };
  retryActions: DocumentRetryAction[];
  statusLabel: string | null;
  title: string;
}

export interface LocalDocumentListItem {
  active: boolean;
  cardAction: DocumentCardAction;
  closeAction: {
    label: string;
    onClick: () => void;
  };
  id: string;
  retryUploadAction?: {
    label: string;
    onClick: () => void;
  };
  statusIcon: "uploading" | "synced" | null;
  statusLabel: string;
  title?: string;
}

export interface NavigationViewerIdentity {
  backendDocumentIdForViewerId: (viewerDocumentId: string) => string | null;
  openViewerDocumentIdForBackendId: (backendId: string) => string | null;
}

export function getLocalViewerDocuments(options: {
  projectDocuments: ProjectDocumentSummaryRead[];
  viewerIdentity: NavigationViewerIdentity;
  viewerState: ViewerState;
}): ViewerDocumentSnapshot[] {
  const projectDocumentIds = new Set(
    options.projectDocuments.map((document) => document.id),
  );

  return options.viewerState.openDocumentIds
    .map((documentId) => {
      const document = options.viewerState.documents[documentId];
      if (!document) {
        throw new Error(
          `Viewer state invariant violated: open document "${documentId}" has no document snapshot.`,
        );
      }
      return document;
    })
    .filter((document) => {
      const backendDocumentId =
        options.viewerIdentity.backendDocumentIdForViewerId(document.id);
      return !backendDocumentId || !projectDocumentIds.has(backendDocumentId);
    });
}

function projectDocumentStatusLabel(
  document: ProjectDocumentSummaryRead,
  viewerDocument: ViewerDocumentSnapshot | undefined,
) {
  if (
    viewerDocument?.status === "loading" ||
    viewerDocument?.status === "error"
  ) {
    return viewerDocument.status;
  }

  const statusLabel = documentStatusLabelForDocument(document);
  const metadataLabel =
    document.metadata_status === "failed"
      ? "Title and concept extraction failed"
      : document.metadata_status === "pending" ||
          document.metadata_status === "running"
        ? "Extracting title and concepts"
        : null;
  return (
    [statusLabel === "Ready" ? null : statusLabel, metadataLabel]
      .filter(Boolean)
      .join(" · ") || null
  );
}

function projectDocumentRetryActions(options: {
  document: ProjectDocumentSummaryRead;
  retrying: boolean;
  onRetryProcessing: (intent: DocumentProcessingRetryIntent) => void;
}): DocumentRetryAction[] {
  return documentProcessingRetryIntentsForDocument(options.document).map(
    (intent) =>
      retryActionForIntent(intent, {
        retrying: options.retrying,
        onRetryProcessing: options.onRetryProcessing,
      }),
  );
}

function retryActionForIntent(
  intent: DocumentProcessingRetryIntent,
  options: {
    retrying: boolean;
    onRetryProcessing: (intent: DocumentProcessingRetryIntent) => void;
  },
): DocumentRetryAction {
  switch (intent.type) {
    case "retry-metadata":
      return {
        disabled: options.retrying,
        id: `${intent.documentId}:retry-metadata`,
        label: "Retry metadata",
        loading: options.retrying,
        onClick: () => options.onRetryProcessing(intent),
      };
    case "resume-statements":
      return {
        disabled: options.retrying,
        id: `${intent.documentId}:resume-extraction`,
        label: "Resume extraction",
        loading: options.retrying,
        onClick: () => options.onRetryProcessing(intent),
      };
    case "retry-ocr":
      return {
        disabled: options.retrying,
        id: `${intent.documentId}:retry-processing`,
        label: "Retry OCR",
        loading: options.retrying,
        onClick: () => options.onRetryProcessing(intent),
      };
    case "resume-indexing":
      return {
        disabled: options.retrying,
        id: `${intent.documentId}:resume-indexing`,
        label: "Resume indexing",
        loading: options.retrying,
        onClick: () => options.onRetryProcessing(intent),
      };
    default: {
      const exhaustiveIntent: never = intent;
      return exhaustiveIntent;
    }
  }
}

export function buildProjectDocumentListItems(options: {
  activateDocument: (documentId: string) => void;
  closeDocument: (documentId: string) => void;
  onRemoveDocument?: (document: ProjectDocumentSummaryRead) => void;
  onRetryProcessing: (intent: DocumentProcessingRetryIntent) => void;
  openDocument: (document: ProjectDocumentSummaryRead) => void;
  projectDocuments: ProjectDocumentSummaryRead[];
  retryingDocumentIds: Set<string>;
  removingDocumentId?: string | null;
  viewerIdentity: NavigationViewerIdentity;
  viewerState: ViewerState;
}): ProjectDocumentListItem[] {
  return options.projectDocuments.map((document) => {
    const resolvedOpenDocumentViewerId =
      options.viewerIdentity.openViewerDocumentIdForBackendId(document.id);
    const openDocumentViewerId =
      resolvedOpenDocumentViewerId &&
      options.viewerState.openDocumentIds.includes(resolvedOpenDocumentViewerId)
        ? resolvedOpenDocumentViewerId
        : null;
    const active =
      openDocumentViewerId !== null &&
      options.viewerState.activeDocumentId === openDocumentViewerId;
    const viewerDocument = openDocumentViewerId
      ? options.viewerState.documents[openDocumentViewerId]
      : options.viewerState.documents[document.id];
    const cardAction = openDocumentViewerId
      ? {
          label: `Activate ${document.title}`,
          onClick: () => options.activateDocument(openDocumentViewerId),
        }
      : {
          label: `Open ${document.title}`,
          onClick: () => options.openDocument(document),
        };

    return {
      active,
      actionsDisabled: options.removingDocumentId === document.id,
      cardAction,
      closeAction: openDocumentViewerId
        ? {
            label: `Close ${document.title}`,
            onClick: () => options.closeDocument(openDocumentViewerId),
          }
        : undefined,
      error: viewerDocument?.error,
      id: document.id,
      removeAction: {
        label: `Remove ${document.title}`,
        onClick: () => options.onRemoveDocument?.(document),
      },
      retryActions: projectDocumentRetryActions({
        document,
        retrying: options.retryingDocumentIds.has(document.id),
        onRetryProcessing: options.onRetryProcessing,
      }),
      statusLabel: projectDocumentStatusLabel(document, viewerDocument),
      title: document.title,
    };
  });
}

export function buildLocalDocumentListItems(options: {
  activateDocument: (documentId: string) => void;
  closeDocument: (documentId: string) => void;
  localUploadRowStateByViewerId?: LocalDocumentUploadListStateByViewerId;
  projectDocuments: ProjectDocumentSummaryRead[];
  retryUpload: (viewerDocumentId: string) => void;
  viewerIdentity: NavigationViewerIdentity;
  viewerState: ViewerState;
}): LocalDocumentListItem[] {
  return getLocalViewerDocuments(options).map((document) => {
    const uploadState = options.localUploadRowStateByViewerId?.[document.id];
    const active = options.viewerState.activeDocumentId === document.id;

    return {
      active,
      cardAction: {
        label: `Activate ${document.name}`,
        onClick: () => options.activateDocument(document.id),
      },
      closeAction: {
        label: `Close ${document.name}`,
        onClick: () => options.closeDocument(document.id),
      },
      id: document.id,
      retryUploadAction:
        uploadState?.status === "error"
          ? {
              label: "Retry upload",
              onClick: () => options.retryUpload(document.id),
            }
          : undefined,
      statusIcon:
        uploadState?.status === "uploading" || uploadState?.status === "synced"
          ? uploadState.status
          : null,
      statusLabel:
        uploadState?.status === "opening"
          ? "opening"
          : uploadState?.status === "uploading"
            ? "uploading…"
            : uploadState?.status === "error"
              ? "local only"
              : uploadState?.status === "synced"
                ? "synced"
                : document.status,
      title: document.name,
    };
  });
}

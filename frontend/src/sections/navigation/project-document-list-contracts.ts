import type { DocumentRead } from "@/lib/api/backend";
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

export type DocumentListItemActionIcon = "open" | "refresh";

export interface DocumentListItemAction {
  disabled?: boolean;
  icon?: DocumentListItemActionIcon;
  id: string;
  label: string;
  loading?: boolean;
  variant: "primary" | "secondary" | "outline";
  onClick?: () => void;
}

export interface ProjectDocumentListItem {
  active: boolean;
  closeAction?: {
    label: string;
    onClick: () => void;
  };
  error?: string | null;
  id: string;
  open: boolean;
  primaryAction: DocumentListItemAction;
  retryActions: DocumentListItemAction[];
  statusLabel: string;
  title: string;
}

export interface LocalDocumentListItem {
  active: boolean;
  closeAction: {
    label: string;
    onClick: () => void;
  };
  id: string;
  primaryAction: DocumentListItemAction;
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
  projectDocuments: DocumentRead[];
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
  document: DocumentRead,
  viewerDocument: ViewerDocumentSnapshot | undefined,
) {
  if (
    viewerDocument?.status === "loading" ||
    viewerDocument?.status === "error"
  ) {
    return viewerDocument.status;
  }

  return documentStatusLabelForDocument(document);
}

function projectDocumentRetryActions(options: {
  document: DocumentRead;
  retrying: boolean;
  onRetryProcessing: (intent: DocumentProcessingRetryIntent) => void;
}): DocumentListItemAction[] {
  return documentProcessingRetryIntentsForDocument(options.document).map(
    (intent) => retryActionForIntent(intent, options),
  );
}

function retryActionForIntent(
  intent: DocumentProcessingRetryIntent,
  options: {
    retrying: boolean;
    onRetryProcessing: (intent: DocumentProcessingRetryIntent) => void;
  },
): DocumentListItemAction {
  switch (intent.type) {
    case "resume-statements":
      return {
        disabled: options.retrying,
        icon: "refresh",
        id: `${intent.documentId}:resume-extraction`,
        label: "Resume extraction",
        loading: options.retrying,
        variant: "outline",
        onClick: () => options.onRetryProcessing(intent),
      };
    case "restart-statements":
      return {
        disabled: options.retrying,
        icon: "refresh",
        id: `${intent.documentId}:restart-extraction`,
        label: "Restart extraction",
        loading: options.retrying,
        variant: "outline",
        onClick: () => options.onRetryProcessing(intent),
      };
    case "retry-ocr":
      return {
        disabled: options.retrying,
        icon: "refresh",
        id: `${intent.documentId}:retry-processing`,
        label: "Retry OCR",
        loading: options.retrying,
        variant: "outline",
        onClick: () => options.onRetryProcessing(intent),
      };
    case "start-indexing":
      return {
        disabled: options.retrying,
        icon: "refresh",
        id: `${intent.documentId}:start-indexing`,
        label: "Start indexing",
        loading: options.retrying,
        variant: "outline",
        onClick: () => options.onRetryProcessing(intent),
      };
    case "resume-indexing":
      return {
        disabled: options.retrying,
        icon: "refresh",
        id: `${intent.documentId}:resume-indexing`,
        label: "Resume indexing",
        loading: options.retrying,
        variant: "outline",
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
  onRetryProcessing: (intent: DocumentProcessingRetryIntent) => void;
  openDocument: (document: DocumentRead) => void;
  projectDocuments: DocumentRead[];
  retryingDocumentIds: Set<string>;
  viewerIdentity: NavigationViewerIdentity;
  viewerState: ViewerState;
}): ProjectDocumentListItem[] {
  return options.projectDocuments.map((document) => {
    const openDocumentViewerId =
      options.viewerIdentity.openViewerDocumentIdForBackendId(document.id);
    const open = !!openDocumentViewerId;
    const active =
      options.viewerState.activeDocumentId === openDocumentViewerId;
    const viewerDocument = openDocumentViewerId
      ? options.viewerState.documents[openDocumentViewerId]
      : options.viewerState.documents[document.id];
    const viewerId = openDocumentViewerId || document.id;

    const primaryAction: DocumentListItemAction = !open
      ? {
          icon: "open",
          id: `${document.id}:open`,
          label: "Open",
          variant: "primary",
          onClick: () => options.openDocument(document),
        }
      : active
        ? {
            disabled: true,
            id: `${document.id}:active`,
            label: "Active",
            variant: "secondary",
          }
        : {
            id: `${document.id}:activate`,
            label: "Activate",
            variant: "outline",
            onClick: () => options.activateDocument(viewerId),
          };

    return {
      active,
      closeAction: open
        ? {
            label: `Close ${document.title}`,
            onClick: () => options.closeDocument(viewerId),
          }
        : undefined,
      error: viewerDocument?.error,
      id: document.id,
      open,
      primaryAction,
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
  projectDocuments: DocumentRead[];
  retryUpload: (viewerDocumentId: string) => void;
  viewerIdentity: NavigationViewerIdentity;
  viewerState: ViewerState;
}): LocalDocumentListItem[] {
  return getLocalViewerDocuments(options).map((document) => {
    const uploadState = options.localUploadRowStateByViewerId?.[document.id];
    const active = options.viewerState.activeDocumentId === document.id;

    return {
      active,
      closeAction: {
        label: `Close ${document.name}`,
        onClick: () => options.closeDocument(document.id),
      },
      id: document.id,
      primaryAction: active
        ? {
            disabled: true,
            id: `${document.id}:active`,
            label: "Active",
            variant: "secondary",
          }
        : {
            id: `${document.id}:activate`,
            label: "Activate",
            variant: "outline",
            onClick: () => options.activateDocument(document.id),
          },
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

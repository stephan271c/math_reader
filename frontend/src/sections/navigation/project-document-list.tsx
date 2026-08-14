"use client";

import type { ProjectDocumentSummaryRead } from "@/lib/api/backend";
import { Button } from "@/components/ui/button";
import type { ViewerState } from "@/lib/pdf/viewer-state";
import type { LocalDocumentUploadListStateByViewerId } from "@/sections/pdf-viewer/pdf-viewer-upload-context";
import type { DocumentProcessingRetryIntent } from "@/sections/navigation/document-processing-retry";
import type { PendingArxivImport } from "@/sections/navigation/use-import-arxiv-document";

import { LocalDocumentCard } from "./local-document-card";
import {
  buildLocalDocumentListItems,
  buildProjectDocumentListItems,
  type NavigationViewerIdentity,
} from "./project-document-list-contracts";
import { PendingArxivDocumentCard } from "./pending-arxiv-document-card";
import { ProjectDocumentCard } from "./project-document-card";

interface ProjectDocumentListProps {
  hasMore: boolean;
  isFetchingMore: boolean;
  loadMore: () => Promise<void>;
  loadMoreError: Error | null;
  localUploadRowStateByViewerId?: LocalDocumentUploadListStateByViewerId;
  pendingArxivImports: PendingArxivImport[];
  projectDocuments: ProjectDocumentSummaryRead[];
  removingDocumentId: string | null;
  retryingDocumentIds: Set<string>;
  viewerIdentity: NavigationViewerIdentity;
  viewerState: ViewerState;
  activateDocument: (documentId: string) => void;
  closeDocument: (documentId: string) => Promise<void>;
  openDocument: (document: ProjectDocumentSummaryRead) => Promise<void>;
  requestRemoveDocument: (document: ProjectDocumentSummaryRead) => void;
  retryUpload: (viewerDocumentId: string) => void;
  onRetryProcessing: (intent: DocumentProcessingRetryIntent) => Promise<void>;
}

export function ProjectDocumentList(props: ProjectDocumentListProps) {
  const projectItems = buildProjectDocumentListItems({
    activateDocument: props.activateDocument,
    closeDocument: (documentId) => {
      void props.closeDocument(documentId);
    },
    onRemoveDocument: props.requestRemoveDocument,
    onRetryProcessing: (intent) => {
      void props.onRetryProcessing(intent);
    },
    openDocument: (targetDocument) => {
      void props.openDocument(targetDocument);
    },
    projectDocuments: props.projectDocuments,
    retryingDocumentIds: props.retryingDocumentIds,
    removingDocumentId: props.removingDocumentId,
    viewerIdentity: props.viewerIdentity,
    viewerState: props.viewerState,
  });
  const localItems = buildLocalDocumentListItems({
    activateDocument: props.activateDocument,
    closeDocument: (documentId) => {
      void props.closeDocument(documentId);
    },
    localUploadRowStateByViewerId: props.localUploadRowStateByViewerId,
    projectDocuments: props.projectDocuments,
    retryUpload: props.retryUpload,
    viewerIdentity: props.viewerIdentity,
    viewerState: props.viewerState,
  });

  return (
    <div className="mt-4 flex flex-col gap-3">
      {props.projectDocuments.length === 0 &&
        props.pendingArxivImports.length === 0 &&
        props.viewerState.openDocumentIds.length === 0 && (
          <div className="rounded-2xl border border-dashed border-border bg-card px-4 py-5 text-sm text-muted-foreground">
            No documents are linked to this project yet.
          </div>
        )}

      {props.pendingArxivImports.map((pendingImport) => (
        <PendingArxivDocumentCard
          key={`${pendingImport.submittedAt}:${pendingImport.arxivIdentifier}`}
          pendingImport={pendingImport}
        />
      ))}

      {projectItems.map((item) => (
        <ProjectDocumentCard key={item.id} item={item} />
      ))}

      {props.hasMore ? (
        <Button
          type="button"
          variant="outline"
          disabled={props.isFetchingMore}
          onClick={() => {
            void props.loadMore();
          }}
        >
          {props.isFetchingMore ? "Loading documents…" : "Load more documents"}
        </Button>
      ) : null}

      {props.loadMoreError ? (
        <p role="alert" className="text-sm text-destructive">
          Could not load more documents. Try again.
        </p>
      ) : null}

      {localItems.map((item) => (
        <LocalDocumentCard key={item.id} item={item} />
      ))}
    </div>
  );
}

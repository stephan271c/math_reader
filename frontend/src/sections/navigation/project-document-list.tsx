"use client";

import type { DocumentRead } from "@/lib/backend-api";
import type { DocumentProcessingRetryIntent } from "@/lib/document-processing-retry-intents";
import type { ViewerState } from "@/lib/pdf-viewer-state";
import type { LocalUploadListStateByTempId } from "@/sections/pdf-viewer/upload/local-upload-types";

import { LocalDocumentCard } from "./local-document-card";
import {
  buildLocalDocumentListItems,
  buildProjectDocumentListItems,
} from "./project-document-list-contracts";
import { ProjectDocumentCard } from "./project-document-card";

interface ProjectDocumentListProps {
  isReady: boolean;
  localUploadListStateByTempId?: LocalUploadListStateByTempId;
  projectDocuments: DocumentRead[];
  retryingDocumentIds: Set<string>;
  viewerState: ViewerState;
  activateDocument: (documentId: string) => void;
  closeDocument: (documentId: string) => Promise<void>;
  openDocument: (document: DocumentRead) => Promise<void>;
  retryUpload: (viewerDocumentId: string) => void;
  onNavigate?: () => void;
  onRetryProcessing: (intent: DocumentProcessingRetryIntent) => Promise<void>;
}

export function ProjectDocumentList(props: ProjectDocumentListProps) {
  const projectItems = buildProjectDocumentListItems({
    activateDocument: (documentId) => {
      props.activateDocument(documentId);
      props.onNavigate?.();
    },
    closeDocument: (documentId) => {
      void props.closeDocument(documentId);
    },
    isReady: props.isReady,
    localUploadListStateByTempId: props.localUploadListStateByTempId,
    onRetryProcessing: (intent) => {
      void props.onRetryProcessing(intent);
    },
    openDocument: (targetDocument) => {
      void props.openDocument(targetDocument);
      props.onNavigate?.();
    },
    projectDocuments: props.projectDocuments,
    retryingDocumentIds: props.retryingDocumentIds,
    viewerState: props.viewerState,
  });
  const localItems = buildLocalDocumentListItems({
    activateDocument: (documentId) => {
      props.activateDocument(documentId);
      props.onNavigate?.();
    },
    closeDocument: (documentId) => {
      void props.closeDocument(documentId);
    },
    localUploadListStateByTempId: props.localUploadListStateByTempId,
    projectDocuments: props.projectDocuments,
    retryUpload: props.retryUpload,
    viewerState: props.viewerState,
  });

  return (
    <div className="mt-4 flex flex-col gap-3">
      {props.projectDocuments.length === 0 &&
        props.viewerState.openDocumentIds.length === 0 && (
          <div className="rounded-2xl border border-dashed border-slate-300 bg-white px-4 py-5 text-sm text-slate-600">
            No documents are linked to this project yet.
          </div>
        )}

      {projectItems.map((item) => (
        <ProjectDocumentCard key={item.id} item={item} />
      ))}

      {localItems.map((item) => (
        <LocalDocumentCard key={item.id} item={item} />
      ))}
    </div>
  );
}

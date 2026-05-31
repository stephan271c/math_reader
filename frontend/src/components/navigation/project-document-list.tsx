"use client";

import type { DocumentRead } from "@/lib/backend-api";
import type { ViewerState } from "@/lib/pdf-viewer-state";

import { LocalDocumentCard } from "./local-document-card";
import { ProjectDocumentCard } from "./project-document-card";

interface ProjectDocumentListProps {
  isReady: boolean;
  projectDocuments: DocumentRead[];
  retryingDocumentIds: Set<string>;
  viewerState: ViewerState;
  activateDocument: (documentId: string) => void;
  closeDocument: (documentId: string) => Promise<void>;
  openDocument: (document: DocumentRead) => Promise<void>;
  resolveDocumentId: (viewerId: string) => string;
  retryUpload: (viewerDocumentId: string) => void;
  onNavigate?: () => void;
  onRetryProcessing: (
    document: DocumentRead,
    options?: { forceRefresh?: boolean },
  ) => Promise<void>;
}

export function ProjectDocumentList(props: ProjectDocumentListProps) {
  const localDocumentIds = props.viewerState.openDocumentIds.filter(
    (id) =>
      !props.projectDocuments.some(
        (document) => document.id === props.resolveDocumentId(id),
      ),
  );

  return (
    <div className="mt-4 flex flex-col gap-3">
      {props.projectDocuments.length === 0 &&
        props.viewerState.openDocumentIds.length === 0 && (
          <div className="rounded-2xl border border-dashed border-slate-300 bg-white px-4 py-5 text-sm text-slate-600">
            No documents are linked to this project yet.
          </div>
        )}

      {props.projectDocuments.map((document) => {
        const openDocumentViewerId = props.viewerState.openDocumentIds.find(
          (id) => props.resolveDocumentId(id) === document.id,
        );
        const isOpen = !!openDocumentViewerId;
        const isActive =
          props.viewerState.activeDocumentId === document.id ||
          props.viewerState.activeDocumentId === openDocumentViewerId;
        const viewerDocument = openDocumentViewerId
          ? props.viewerState.documents[openDocumentViewerId]
          : props.viewerState.documents[document.id];

        return (
          <ProjectDocumentCard
            key={document.id}
            document={document}
            isActive={isActive}
            isOpen={isOpen}
            isReady={props.isReady}
            openDocumentViewerId={openDocumentViewerId}
            retrying={props.retryingDocumentIds.has(document.id)}
            viewerDocument={viewerDocument}
            onActivate={(documentId) => {
              props.activateDocument(documentId);
              props.onNavigate?.();
            }}
            onClose={(documentId) => {
              void props.closeDocument(documentId);
            }}
            onOpen={(targetDocument) => {
              void props.openDocument(targetDocument);
              props.onNavigate?.();
            }}
            onRetryProcessing={(targetDocument, options) => {
              void props.onRetryProcessing(targetDocument, options);
            }}
          />
        );
      })}

      {localDocumentIds.map((documentId) => {
        const document = props.viewerState.documents[documentId];
        if (!document) return null;

        return (
          <LocalDocumentCard
            key={documentId}
            document={document}
            isActive={props.viewerState.activeDocumentId === documentId}
            onActivate={(targetDocumentId) => {
              props.activateDocument(targetDocumentId);
              props.onNavigate?.();
            }}
            onClose={(targetDocumentId) => {
              void props.closeDocument(targetDocumentId);
            }}
            onRetryUpload={props.retryUpload}
          />
        );
      })}
    </div>
  );
}

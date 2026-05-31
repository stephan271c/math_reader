"use client";

import { ExternalLink, Loader2, RefreshCw, X } from "lucide-react";

import { Button } from "@/components/ui/button";
import type { DocumentRead } from "@/lib/backend-api";
import {
  documentStatusLabel,
  documentStatusLabelForDocument,
  isDocumentRetryableFailure,
} from "@/lib/document-status";
import type { ViewerDocumentSnapshot } from "@/lib/pdf-viewer-state";
import { cn } from "@/lib/utils";

interface ProjectDocumentCardProps {
  document: DocumentRead;
  isActive: boolean;
  isOpen: boolean;
  isReady: boolean;
  openDocumentViewerId?: string;
  retrying: boolean;
  viewerDocument?: ViewerDocumentSnapshot;
  onActivate: (documentId: string) => void;
  onClose: (documentId: string) => void;
  onOpen: (document: DocumentRead) => void;
  onRetryProcessing: (
    document: DocumentRead,
    options?: { forceRefresh?: boolean },
  ) => void;
}

export function ProjectDocumentCard(props: ProjectDocumentCardProps) {
  const displayStatus =
    props.viewerDocument?.status === "loading" ||
    props.viewerDocument?.status === "error"
      ? props.viewerDocument.status
      : props.document.status;
  const statusLabel =
    props.viewerDocument?.status === "loading" ||
    props.viewerDocument?.status === "error"
      ? documentStatusLabel(displayStatus)
      : documentStatusLabelForDocument(props.document);
  const viewerId = props.openDocumentViewerId || props.document.id;

  return (
    <div
      className={cn(
        "rounded-2xl border bg-white p-4 shadow-sm transition-colors",
        props.isActive
          ? "border-[#2F6868]/50 bg-[#2F6868]/6"
          : "border-slate-200",
      )}
    >
      <div className="flex items-start justify-between gap-3">
        <div className="min-w-0">
          <p className="truncate text-sm font-semibold text-slate-900">
            {props.document.title}
          </p>
          <p className="mt-1 text-xs uppercase tracking-[0.16em] text-slate-500">
            {statusLabel}
          </p>
          {props.viewerDocument?.error && (
            <p className="mt-2 text-xs text-rose-600">
              {props.viewerDocument.error}
            </p>
          )}
        </div>

        {props.isOpen && (
          <button
            type="button"
            className="rounded-full p-1 text-slate-500 transition-colors hover:bg-slate-100 hover:text-slate-900"
            onClick={() => props.onClose(viewerId)}
            aria-label={`Close ${props.document.title}`}
          >
            <X className="size-4" />
          </button>
        )}
      </div>

      <div className="mt-4 flex items-center gap-2">
        {!props.isOpen ? (
          <Button
            size="sm"
            className="bg-[#2F6868] text-white hover:bg-[#2F6868]/90"
            disabled={!props.isReady}
            onClick={() => props.onOpen(props.document)}
          >
            <ExternalLink className="size-4" />
            Open
          </Button>
        ) : props.isActive ? (
          <Button size="sm" variant="secondary" disabled>
            Active
          </Button>
        ) : (
          <Button
            size="sm"
            variant="outline"
            onClick={() => props.onActivate(viewerId)}
          >
            Activate
          </Button>
        )}

        {props.isOpen && (
          <p className="text-xs text-slate-500">Open tabs define chat scope.</p>
        )}

        {isDocumentRetryableFailure(props.document) &&
          (props.document.status === "statement_failed" ? (
            <>
              <Button
                size="sm"
                variant="outline"
                disabled={props.retrying}
                onClick={() => props.onRetryProcessing(props.document)}
              >
                {props.retrying ? (
                  <Loader2 className="size-4 animate-spin" />
                ) : (
                  <RefreshCw className="size-4" />
                )}
                Resume extraction
              </Button>
              <Button
                size="sm"
                variant="outline"
                disabled={props.retrying}
                onClick={() =>
                  props.onRetryProcessing(props.document, {
                    forceRefresh: true,
                  })
                }
              >
                {props.retrying ? (
                  <Loader2 className="size-4 animate-spin" />
                ) : (
                  <RefreshCw className="size-4" />
                )}
                Restart extraction
              </Button>
            </>
          ) : (
            <Button
              size="sm"
              variant="outline"
              disabled={props.retrying}
              onClick={() => props.onRetryProcessing(props.document)}
            >
              {props.retrying ? (
                <Loader2 className="size-4 animate-spin" />
              ) : (
                <RefreshCw className="size-4" />
              )}
              {props.document.status === "failed"
                ? "Retry OCR"
                : "Retry processing"}
            </Button>
          ))}
      </div>
    </div>
  );
}

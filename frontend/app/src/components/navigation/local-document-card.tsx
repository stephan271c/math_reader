"use client";

import { CheckCircle2, Loader2, RefreshCw, X } from "lucide-react";

import { Button } from "@/components/ui/button";
import type { ViewerDocumentSnapshot } from "@/lib/pdf-viewer-state";
import { cn } from "@/lib/utils";

interface LocalDocumentCardProps {
  document: ViewerDocumentSnapshot;
  isActive: boolean;
  onActivate: (documentId: string) => void;
  onClose: (documentId: string) => void;
  onRetryUpload: (documentId: string) => void;
}

export function LocalDocumentCard(props: LocalDocumentCardProps) {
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
          <div className="flex items-center gap-2">
            <p className="truncate text-sm font-semibold text-slate-900">
              {props.document.name}
            </p>
            {props.document.uploadStatus === "uploading" && (
              <Loader2 className="size-3.5 animate-spin text-slate-400" />
            )}
            {props.document.uploadStatus === "synced" && (
              <CheckCircle2 className="size-3.5 text-emerald-500" />
            )}
            {props.document.uploadStatus === "error" && (
              <button
                type="button"
                className="rounded p-0.5 text-amber-500 transition-colors hover:bg-amber-50 hover:text-amber-600"
                onClick={() => props.onRetryUpload(props.document.id)}
                title="Retry upload"
              >
                <RefreshCw className="size-3.5" />
              </button>
            )}
          </div>
          <p className="mt-1 text-xs uppercase tracking-[0.16em] text-slate-500">
            {props.document.status === "loading"
              ? "loading"
              : props.document.uploadStatus === "uploading"
                ? "uploading…"
                : props.document.uploadStatus === "error"
                  ? "local only"
                  : props.document.uploadStatus === "synced"
                    ? "synced"
                    : props.document.status}
          </p>
        </div>
        <button
          type="button"
          className="rounded-full p-1 text-slate-500 transition-colors hover:bg-slate-100 hover:text-slate-900"
          onClick={() => props.onClose(props.document.id)}
          aria-label={`Close ${props.document.name}`}
        >
          <X className="size-4" />
        </button>
      </div>

      <div className="mt-4 flex items-center gap-2">
        {props.isActive ? (
          <Button size="sm" variant="secondary" disabled>
            Active
          </Button>
        ) : (
          <Button
            size="sm"
            variant="outline"
            onClick={() => props.onActivate(props.document.id)}
          >
            Activate
          </Button>
        )}
      </div>
    </div>
  );
}

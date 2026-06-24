"use client";

import { CheckCircle2, Loader2, RefreshCw, X } from "lucide-react";

import { cn } from "@/lib/utils";
import { DocumentListActionButton } from "./document-list-action-button";
import type { LocalDocumentListItem } from "./project-document-list-contracts";

interface LocalDocumentCardProps {
  item: LocalDocumentListItem;
}

export function LocalDocumentCard(props: LocalDocumentCardProps) {
  return (
    <div
      className={cn(
        "rounded-2xl border bg-white p-4 shadow-sm transition-colors",
        props.item.active
          ? "border-[#2F6868]/50 bg-[#2F6868]/6"
          : "border-slate-200",
      )}
    >
      <div className="flex items-start justify-between gap-3">
        <div className="min-w-0">
          <div className="flex items-center gap-2">
            <p className="truncate text-sm font-semibold text-slate-900">
              {props.item.title}
            </p>
            {props.item.statusIcon === "uploading" && (
              <Loader2 className="size-3.5 animate-spin text-slate-400" />
            )}
            {props.item.statusIcon === "synced" && (
              <CheckCircle2 className="size-3.5 text-emerald-500" />
            )}
            {props.item.retryUploadAction && (
              <button
                type="button"
                className="rounded p-0.5 text-amber-500 transition-colors hover:bg-amber-50 hover:text-amber-600"
                onClick={props.item.retryUploadAction.onClick}
                title={props.item.retryUploadAction.label}
              >
                <RefreshCw className="size-3.5" />
              </button>
            )}
          </div>
          <p className="mt-1 text-xs uppercase tracking-[0.16em] text-slate-500">
            {props.item.statusLabel}
          </p>
        </div>
        <button
          type="button"
          className="rounded-full p-1 text-slate-500 transition-colors hover:bg-slate-100 hover:text-slate-900"
          onClick={props.item.closeAction.onClick}
          aria-label={props.item.closeAction.label}
        >
          <X className="size-4" />
        </button>
      </div>

      <div className="mt-4 flex items-center gap-2">
        <DocumentListActionButton action={props.item.primaryAction} />
      </div>
    </div>
  );
}

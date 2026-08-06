"use client";

import { CheckCircle2, Loader2, RefreshCw } from "lucide-react";

import { cn } from "@/lib/utils";
import { DocumentActionMenu } from "./document-action-menu";
import type { LocalDocumentListItem } from "./project-document-list-contracts";

interface LocalDocumentCardProps {
  item: LocalDocumentListItem;
}

export function LocalDocumentCard(props: LocalDocumentCardProps) {
  return (
    <div
      className={cn(
        "relative cursor-pointer rounded-2xl border bg-card p-4 shadow-sm transition-colors hover:border-brand/50 hover:bg-brand/10 dark:hover:bg-muted",
        props.item.active ? "border-brand/50 bg-brand/6" : "border-border",
      )}
      role="group"
      aria-label={`Document: ${props.item.title}`}
    >
      <button
        aria-current={props.item.active ? "true" : undefined}
        aria-label={props.item.cardAction.label}
        className="absolute inset-0 rounded-2xl focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-brand"
        onClick={props.item.cardAction.onClick}
        type="button"
      />

      <div className="pointer-events-none relative z-10 flex items-start justify-between gap-3">
        <div className="min-w-0">
          <div className="flex items-center gap-2">
            <p className="truncate text-sm font-semibold text-foreground">
              {props.item.title}
            </p>
            {props.item.statusIcon === "uploading" && (
              <Loader2 className="size-3.5 animate-spin text-muted-foreground" />
            )}
            {props.item.statusIcon === "synced" && (
              <CheckCircle2 className="size-3.5 text-brand" />
            )}
            {props.item.retryUploadAction && (
              <button
                type="button"
                className="pointer-events-auto rounded p-0.5 text-amber-500 transition-colors hover:bg-amber-50 hover:text-amber-600 dark:text-amber-400 dark:hover:bg-amber-950/40 dark:hover:text-amber-300"
                onClick={props.item.retryUploadAction.onClick}
                title={props.item.retryUploadAction.label}
              >
                <RefreshCw className="size-3.5" />
              </button>
            )}
          </div>
          <p className="mt-1 text-xs uppercase tracking-[0.16em] text-muted-foreground">
            {props.item.statusLabel}
          </p>
        </div>
        <DocumentActionMenu
          closeAction={props.item.closeAction}
          documentTitle={props.item.title ?? "Local document"}
        />
      </div>
    </div>
  );
}

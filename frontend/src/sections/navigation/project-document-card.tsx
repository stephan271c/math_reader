"use client";

import { X } from "lucide-react";

import { cn } from "@/lib/utils";
import { DocumentListActionButton } from "./document-list-action-button";
import type { ProjectDocumentListItem } from "./project-document-list-contracts";

interface ProjectDocumentCardProps {
  item: ProjectDocumentListItem;
}

export function ProjectDocumentCard(props: ProjectDocumentCardProps) {
  return (
    <div
      aria-label={`Document: ${props.item.title}`}
      className={cn(
        "rounded-2xl border bg-white p-4 shadow-sm transition-colors",
        props.item.active
          ? "border-[#2F6868]/50 bg-[#2F6868]/6"
          : "border-slate-200",
      )}
      role="group"
    >
      <div className="flex items-start justify-between gap-3">
        <div className="min-w-0">
          <p className="truncate text-sm font-semibold text-slate-900">
            {props.item.title}
          </p>
          <p className="mt-1 text-xs uppercase tracking-[0.16em] text-slate-500">
            {props.item.statusLabel}
          </p>
          {props.item.error && (
            <p className="mt-2 text-xs text-rose-600">{props.item.error}</p>
          )}
        </div>

        {props.item.closeAction && (
          <button
            type="button"
            className="rounded-full p-1 text-slate-500 transition-colors hover:bg-slate-100 hover:text-slate-900"
            onClick={props.item.closeAction.onClick}
            aria-label={props.item.closeAction.label}
          >
            <X className="size-4" />
          </button>
        )}
      </div>

      <div className="mt-4 flex items-center gap-2">
        <DocumentListActionButton action={props.item.primaryAction} />

        {props.item.open && (
          <p className="text-xs text-slate-500">Open tabs define chat scope.</p>
        )}

        {props.item.retryActions.map((action) => (
          <DocumentListActionButton key={action.id} action={action} />
        ))}
      </div>
    </div>
  );
}

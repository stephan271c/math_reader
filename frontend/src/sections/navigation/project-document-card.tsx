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
        "relative rounded-2xl border bg-white p-4 shadow-sm transition-colors",
        props.item.active
          ? "border-[#2F6868]/50 bg-[#2F6868]/6"
          : "border-slate-200",
        "cursor-pointer hover:border-[#2F6868]/50 hover:bg-slate-50",
      )}
      role="group"
    >
      <button
        aria-current={props.item.active ? "true" : undefined}
        aria-label={props.item.cardAction.label}
        className="absolute inset-0 rounded-2xl focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#2F6868]"
        onClick={props.item.cardAction.onClick}
        type="button"
      />

      <div className="pointer-events-none relative z-10">
        <div className="flex items-start justify-between gap-3">
          <div className="min-w-0">
            <p className="truncate text-sm font-semibold text-slate-900">
              {props.item.title}
            </p>
            {props.item.statusLabel && (
              <p className="mt-1 text-xs uppercase tracking-[0.16em] text-slate-500">
                {props.item.statusLabel}
              </p>
            )}
            {props.item.error && (
              <p className="mt-2 text-xs text-rose-600">{props.item.error}</p>
            )}
          </div>

          {props.item.closeAction && (
            <button
              type="button"
              className="pointer-events-auto rounded-full p-1 text-slate-500 transition-colors hover:bg-slate-100 hover:text-slate-900"
              onClick={props.item.closeAction.onClick}
              aria-label={props.item.closeAction.label}
            >
              <X className="size-4" />
            </button>
          )}
        </div>

        {props.item.retryActions.length > 0 && (
          <div className="mt-4 flex items-center gap-2">
            {props.item.retryActions.map((action) => (
              <DocumentListActionButton key={action.id} action={action} />
            ))}
          </div>
        )}
      </div>
    </div>
  );
}

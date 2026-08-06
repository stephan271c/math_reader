"use client";

import { cn } from "@/lib/utils";
import { DocumentActionMenu } from "./document-action-menu";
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
        "relative rounded-2xl border bg-card p-4 shadow-sm transition-colors",
        props.item.active ? "border-brand/50 bg-brand/6" : "border-border",
        "cursor-pointer hover:border-brand/50 hover:bg-brand/10 dark:hover:bg-muted",
      )}
      role="group"
    >
      <button
        aria-current={props.item.active ? "true" : undefined}
        aria-label={props.item.cardAction.label}
        className="absolute inset-0 rounded-2xl focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-brand"
        onClick={props.item.cardAction.onClick}
        type="button"
      />

      <div className="pointer-events-none relative z-10">
        <div className="flex items-start justify-between gap-3">
          <div className="min-w-0">
            <p className="truncate text-sm font-semibold text-foreground">
              {props.item.title}
            </p>
            {props.item.statusLabel && (
              <p className="mt-1 text-xs uppercase tracking-[0.16em] text-muted-foreground">
                {props.item.statusLabel}
              </p>
            )}
            {props.item.error && (
              <p className="mt-2 text-xs text-rose-600 dark:text-rose-400">
                {props.item.error}
              </p>
            )}
          </div>

          <DocumentActionMenu
            closeAction={props.item.closeAction}
            disabled={props.item.actionsDisabled}
            documentTitle={props.item.title}
            removeAction={props.item.removeAction}
          />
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

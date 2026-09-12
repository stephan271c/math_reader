"use client";

import { Button } from "@/components/ui/button";
import { DocumentRow } from "./document-row";
import type { LocalDocumentListItem } from "./project-document-list-contracts";

export function LocalDocumentCard({ item }: { item: LocalDocumentListItem }) {
  return (
    <DocumentRow
      active={item.active}
      closeAction={item.closeAction}
      openAction={item.cardAction}
      status={item.status}
      title={item.title ?? "Local document"}
    >
      <p className="text-sm" role="status">
        {item.statusLabel}
      </p>
      {item.error ? (
        <p className="mt-3 whitespace-pre-wrap break-words text-sm text-rose-600 dark:text-rose-400">
          {item.error}
        </p>
      ) : null}
      {item.retryUploadAction ? (
        <Button
          type="button"
          className="mt-4"
          size="sm"
          variant="outline"
          onClick={item.retryUploadAction.onClick}
        >
          {item.retryUploadAction.label}
        </Button>
      ) : null}
    </DocumentRow>
  );
}

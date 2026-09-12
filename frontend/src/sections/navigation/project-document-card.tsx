"use client";

import { DocumentRow } from "./document-row";
import { DocumentListActionButton } from "./document-list-action-button";
import type { ProjectDocumentListItem } from "./project-document-list-contracts";

export function ProjectDocumentCard({
  item,
}: {
  item: ProjectDocumentListItem;
}) {
  return (
    <DocumentRow
      active={item.active}
      actionsDisabled={item.actionsDisabled}
      closeAction={item.closeAction}
      openAction={item.cardAction}
      removeAction={item.removeAction}
      status={item.status}
      title={item.title}
    >
      <dl className="text-sm">
        <dt className="text-xs text-muted-foreground">Processing</dt>
        <dd className="mt-1 break-words" role="status">
          {item.processingLabel}
        </dd>
      </dl>
      {item.error ? (
        <p className="mt-3 whitespace-pre-wrap break-words text-sm text-rose-600 dark:text-rose-400">
          {item.error}
        </p>
      ) : null}
      {item.retryActions.length > 0 ? (
        <div className="mt-4 flex flex-wrap gap-2">
          {item.retryActions.map((action) => (
            <DocumentListActionButton key={action.id} action={action} />
          ))}
        </div>
      ) : null}
    </DocumentRow>
  );
}

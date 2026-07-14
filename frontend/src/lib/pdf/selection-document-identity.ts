import type { PendingSelection } from "@/lib/chat/scope";

export interface SelectionDocumentIdentity {
  viewerDocumentId: string;
  backendDocumentId: string | null;
}

export interface SelectionDocumentIdentityLookup {
  backendDocumentIdForViewerId: (viewerDocumentId: string) => string | null;
}

export function normalizedSelectionDocumentId(value: unknown): string | null {
  return typeof value === "string" && value.trim().length > 0
    ? value.trim()
    : null;
}

export function selectionDocumentIdentityForViewerId(
  viewerDocumentId: string,
  lookup: SelectionDocumentIdentityLookup,
): SelectionDocumentIdentity {
  const normalizedViewerDocumentId =
    normalizedSelectionDocumentId(viewerDocumentId) ?? viewerDocumentId;

  return {
    viewerDocumentId: normalizedViewerDocumentId,
    backendDocumentId: normalizedSelectionDocumentId(
      lookup.backendDocumentIdForViewerId(normalizedViewerDocumentId),
    ),
  };
}

export function selectionDocumentIdentitiesMatch(
  left: SelectionDocumentIdentity,
  right: SelectionDocumentIdentity,
): boolean {
  const leftViewerDocumentId = normalizedSelectionDocumentId(
    left.viewerDocumentId,
  );
  const rightViewerDocumentId = normalizedSelectionDocumentId(
    right.viewerDocumentId,
  );

  if (
    leftViewerDocumentId !== null &&
    rightViewerDocumentId !== null &&
    leftViewerDocumentId === rightViewerDocumentId
  ) {
    return true;
  }

  const leftBackendDocumentId = normalizedSelectionDocumentId(
    left.backendDocumentId,
  );
  const rightBackendDocumentId = normalizedSelectionDocumentId(
    right.backendDocumentId,
  );

  return (
    leftBackendDocumentId !== null &&
    rightBackendDocumentId !== null &&
    leftBackendDocumentId === rightBackendDocumentId
  );
}

export function pendingSelectionMatchesDocument(
  pendingSelection: PendingSelection | null,
  identity: SelectionDocumentIdentity,
): boolean {
  if (!pendingSelection) {
    return false;
  }

  const pendingIdentity =
    pendingSelection.identity.type === "backend"
      ? {
          viewerDocumentId: pendingSelection.identity.viewerDocumentId,
          backendDocumentId: pendingSelection.identity.backendDocumentId,
        }
      : {
          viewerDocumentId: pendingSelection.identity.viewerDocumentId,
          backendDocumentId: null,
        };

  return selectionDocumentIdentitiesMatch(pendingIdentity, identity);
}

import {
  selectionDocumentIdentitiesMatch,
  type SelectionDocumentIdentity,
} from "@/lib/selection-document-identity";

export interface SelectionResolutionRequestOwner {
  apiUrl: string;
  controller: AbortController;
  identity: SelectionDocumentIdentity;
  requestId: number;
}

export type SelectionResolutionLifecycle = {
  activeRequest: SelectionResolutionRequestOwner | null;
  nextRequestId: number;
};

export function createSelectionResolutionLifecycle(): SelectionResolutionLifecycle {
  return {
    activeRequest: null,
    nextRequestId: 0,
  };
}

export function startSelectionResolutionRequest(
  lifecycle: SelectionResolutionLifecycle,
  {
    apiUrl,
    controller,
    identity,
  }: {
    apiUrl: string;
    controller: AbortController;
    identity: SelectionDocumentIdentity;
  },
): {
  lifecycle: SelectionResolutionLifecycle;
  request: SelectionResolutionRequestOwner;
} {
  const request: SelectionResolutionRequestOwner = {
    apiUrl,
    controller,
    identity,
    requestId: lifecycle.nextRequestId + 1,
  };
  return {
    lifecycle: {
      activeRequest: request,
      nextRequestId: request.requestId,
    },
    request,
  };
}

export function activeSelectionResolutionRequest(
  lifecycle: SelectionResolutionLifecycle,
): SelectionResolutionRequestOwner | null {
  return lifecycle.activeRequest;
}

export function activeSelectionResolutionIdentity(
  lifecycle: SelectionResolutionLifecycle,
): SelectionDocumentIdentity | null {
  return lifecycle.activeRequest?.identity ?? null;
}

export function cancelSelectionResolutionRequest(
  lifecycle: SelectionResolutionLifecycle,
  request: SelectionResolutionRequestOwner,
): SelectionResolutionLifecycle {
  if (!selectionResolutionRequestsMatch(lifecycle, request)) {
    return lifecycle;
  }
  return {
    activeRequest: null,
    nextRequestId: lifecycle.nextRequestId,
  };
}

export function releaseSelectionResolutionRequest(
  lifecycle: SelectionResolutionLifecycle,
  request: SelectionResolutionRequestOwner,
): SelectionResolutionLifecycle {
  if (!selectionResolutionRequestsMatch(lifecycle, request)) {
    return lifecycle;
  }
  return {
    activeRequest: null,
    nextRequestId: lifecycle.nextRequestId,
  };
}

export function activeSelectionResolutionMatchesIdentity(
  lifecycle: SelectionResolutionLifecycle,
  identity: SelectionDocumentIdentity,
): boolean {
  return (
    lifecycle.activeRequest !== null &&
    selectionDocumentIdentitiesMatch(lifecycle.activeRequest.identity, identity)
  );
}

export function selectionResolutionRequestIsCurrent(
  lifecycle: SelectionResolutionLifecycle,
  request: SelectionResolutionRequestOwner,
  {
    isSelectionDocumentOpen,
    latestApiUrl,
  }: {
    isSelectionDocumentOpen: (identity: SelectionDocumentIdentity) => boolean;
    latestApiUrl: string;
  },
): boolean {
  return (
    selectionResolutionRequestsMatch(lifecycle, request) &&
    latestApiUrl === request.apiUrl &&
    isSelectionDocumentOpen(request.identity)
  );
}

function selectionResolutionRequestsMatch(
  lifecycle: SelectionResolutionLifecycle,
  request: SelectionResolutionRequestOwner,
): boolean {
  const activeRequest = lifecycle.activeRequest;
  return (
    activeRequest !== null &&
    activeRequest.requestId === request.requestId &&
    activeRequest.controller === request.controller
  );
}

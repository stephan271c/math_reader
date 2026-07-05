import {
  selectionDocumentIdentitiesMatch,
  type SelectionDocumentIdentity,
} from "@/lib/selection-document-identity";

export type ActiveSelectionResolutionPhase =
  | "formatting-selection"
  | "resolving-backend"
  | "publishing-fallback"
  | "publishing-resolved"
  | "failed-highlight";

export interface SelectionResolutionRequestOwner {
  apiUrl: string;
  controller: AbortController;
  identity: SelectionDocumentIdentity;
  requestId: number;
}

interface IdleSelectionResolutionLifecycle {
  nextRequestId: number;
  phase: "idle";
}

interface ActiveSelectionResolutionLifecycle {
  nextRequestId: number;
  phase: ActiveSelectionResolutionPhase;
  request: SelectionResolutionRequestOwner;
}

interface CancelledSelectionResolutionLifecycle {
  nextRequestId: number;
  phase: "cancelled";
  request: SelectionResolutionRequestOwner;
}

export type SelectionResolutionLifecycle =
  | IdleSelectionResolutionLifecycle
  | ActiveSelectionResolutionLifecycle
  | CancelledSelectionResolutionLifecycle;

export function createSelectionResolutionLifecycle(): SelectionResolutionLifecycle {
  return {
    nextRequestId: 0,
    phase: "idle",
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
      nextRequestId: request.requestId,
      phase: "formatting-selection",
      request,
    },
    request,
  };
}

export function activeSelectionResolutionRequest(
  lifecycle: SelectionResolutionLifecycle,
): SelectionResolutionRequestOwner | null {
  return isActiveSelectionResolutionLifecycle(lifecycle)
    ? lifecycle.request
    : null;
}

export function activeSelectionResolutionIdentity(
  lifecycle: SelectionResolutionLifecycle,
): SelectionDocumentIdentity | null {
  return activeSelectionResolutionRequest(lifecycle)?.identity ?? null;
}

export function cancelSelectionResolutionRequest(
  lifecycle: SelectionResolutionLifecycle,
  request: SelectionResolutionRequestOwner,
): SelectionResolutionLifecycle {
  if (!selectionResolutionRequestsMatch(lifecycle, request)) {
    return lifecycle;
  }
  return {
    nextRequestId: lifecycle.nextRequestId,
    phase: "cancelled",
    request,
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
    nextRequestId: lifecycle.nextRequestId,
    phase: "idle",
  };
}

export function transitionSelectionResolutionPhase(
  lifecycle: SelectionResolutionLifecycle,
  request: SelectionResolutionRequestOwner,
  phase: ActiveSelectionResolutionPhase,
): SelectionResolutionLifecycle {
  if (!selectionResolutionRequestsMatch(lifecycle, request)) {
    return lifecycle;
  }
  return {
    ...lifecycle,
    phase,
  };
}

export function activeSelectionResolutionMatchesIdentity(
  lifecycle: SelectionResolutionLifecycle,
  identity: SelectionDocumentIdentity,
): boolean {
  const request = activeSelectionResolutionRequest(lifecycle);
  return (
    request !== null &&
    selectionDocumentIdentitiesMatch(request.identity, identity)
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
    selectionDocumentIdentitiesMatch(
      lifecycle.request.identity,
      request.identity,
    ) &&
    latestApiUrl === request.apiUrl &&
    isSelectionDocumentOpen(request.identity)
  );
}

function isActiveSelectionResolutionLifecycle(
  lifecycle: SelectionResolutionLifecycle,
): lifecycle is ActiveSelectionResolutionLifecycle {
  return lifecycle.phase !== "idle" && lifecycle.phase !== "cancelled";
}

function selectionResolutionRequestsMatch(
  lifecycle: SelectionResolutionLifecycle,
  request: SelectionResolutionRequestOwner,
): lifecycle is ActiveSelectionResolutionLifecycle {
  return (
    isActiveSelectionResolutionLifecycle(lifecycle) &&
    lifecycle.request.requestId === request.requestId &&
    lifecycle.request.controller === request.controller
  );
}

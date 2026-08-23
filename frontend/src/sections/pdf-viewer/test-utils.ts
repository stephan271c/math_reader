import type { RefObject } from "react";

import type { ProjectDocumentSummaryRead } from "@/lib/api/backend";
import {
  backendDocumentIdForViewerId,
  isBackendDocumentOpen,
  openViewerDocumentIdForBackendId,
  viewerDocumentIdsForBackendId,
  viewerDocumentMatchesBackendDocumentId,
  type ViewerState,
} from "@/lib/pdf/viewer-state";
import type { ViewerDocumentIdentityResolver } from "./pdf-viewer-document-identity";

export function createRef<T>(current: T): RefObject<T> {
  return { current };
}

export function documentFixture(id: string): ProjectDocumentSummaryRead {
  return {
    id,
    processing_status: {
      completed: 0,
      failure: null,
      phase: "ready",
      total: null,
    },
    title: `${id}.pdf`,
  };
}

export function createViewerIdentityTestResolver({
  getLocalUploadBackendDocumentIds = () => ({}),
  getViewerState,
}: {
  getLocalUploadBackendDocumentIds?: () => Record<string, string>;
  getViewerState: () => ViewerState;
}): ViewerDocumentIdentityResolver {
  const lookup = () => ({
    localUploadBackendDocumentIds: getLocalUploadBackendDocumentIds(),
  });

  return {
    backendDocumentIdForViewerId: (viewerDocumentId) =>
      backendDocumentIdForViewerId(
        getViewerState(),
        viewerDocumentId,
        lookup(),
      ),
    viewerDocumentIdsForBackendId: (backendDocumentId) =>
      viewerDocumentIdsForBackendId(
        getViewerState(),
        backendDocumentId,
        lookup(),
      ),
    openViewerDocumentIdForBackendId: (backendDocumentId) =>
      openViewerDocumentIdForBackendId(
        getViewerState(),
        backendDocumentId,
        lookup(),
      ),
    isBackendDocumentOpen: (backendDocumentId) =>
      isBackendDocumentOpen(getViewerState(), backendDocumentId, lookup()),
    viewerDocumentMatchesBackendDocumentId: (
      viewerDocumentId,
      backendDocumentId,
    ) =>
      viewerDocumentMatchesBackendDocumentId(
        getViewerState(),
        viewerDocumentId,
        backendDocumentId,
        lookup(),
      ),
  };
}

export function createDeferred<T>(): {
  promise: Promise<T>;
  resolve: (value: T | PromiseLike<T>) => void;
  reject: (reason?: unknown) => void;
} {
  let resolve!: (value: T | PromiseLike<T>) => void;
  let reject!: (reason?: unknown) => void;
  const promise = new Promise<T>((resolvePromise, rejectPromise) => {
    resolve = resolvePromise;
    reject = rejectPromise;
  });
  return { promise, resolve, reject };
}

export async function waitFor(
  assertion: () => void,
  timeoutMs = 1_000,
): Promise<void> {
  const startedAt = Date.now();
  let lastError: unknown;
  while (Date.now() - startedAt < timeoutMs) {
    try {
      assertion();
      return;
    } catch (error) {
      lastError = error;
      await new Promise((resolve) => setTimeout(resolve, 0));
    }
  }
  throw lastError;
}

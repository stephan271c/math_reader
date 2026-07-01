import type { RefObject } from "react";

import type { DocumentRead } from "@/lib/backend-api";
import {
  backendDocumentIdForViewerId,
  isBackendDocumentOpen,
  openViewerDocumentIdForBackendId,
  projectSelectionBackendOrLocalViewerDocumentIdForViewerId,
  viewerDocumentIdsForBackendId,
  viewerDocumentMatchesBackendDocumentId,
  type ViewerState,
} from "@/lib/pdf-viewer-state";
import type { ViewerDocumentIdentityResolver } from "./pdf-viewer-document-identity";

export function createRef<T>(current: T): RefObject<T> {
  return { current };
}

export function documentFixture(id: string): DocumentRead {
  return {
    checksum_sha256: `${id}-checksum`,
    created_at: "2026-01-01T00:00:00.000Z",
    file_size: 1,
    id,
    original_filename: `${id}.pdf`,
    project_ids: ["project-1"],
    status: "indexed",
    title: `${id}.pdf`,
    updated_at: "2026-01-01T00:00:00.000Z",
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
    projectSelectionDocumentIdForViewerId: (viewerDocumentId) =>
      projectSelectionBackendOrLocalViewerDocumentIdForViewerId(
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

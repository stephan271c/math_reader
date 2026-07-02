import { useCallback, useEffect, useRef } from "react";

import type { DrawableHighlightRegion } from "@/lib/pdf-highlights";
import { logApiError } from "@/lib/frontend-logger";
import type { ViewerState } from "@/lib/pdf-viewer-state";
import type { TransientAnnotationAdapterPort } from "@/sections/pdf-viewer/adapter/types";
import type { ViewerDocumentIdentityResolver } from "@/sections/pdf-viewer/pdf-viewer-document-identity";
import {
  buildRestoredTransientHighlight,
  buildTransientHighlightsFromRegions,
  TRANSIENT_HIGHLIGHT_CONTENTS,
} from "./transient-highlights";
import type {
  ClearDocumentHighlightsTarget,
  ViewerHighlightAnnotationRef,
} from "@/sections/pdf-viewer/pdf-viewer-facade-types";

interface UseTransientHighlightsOptions {
  annotationPort: TransientAnnotationAdapterPort;
  viewerIdentity: ViewerDocumentIdentityResolver;
  viewerState: ViewerState;
}

export type WithTransientHighlightsSuspended = <T>({
  assertCanSuspend,
  run,
  shouldRestore,
  viewerDocumentId,
}: {
  assertCanSuspend?: () => void;
  run: () => Promise<T>;
  shouldRestore: () => boolean;
  viewerDocumentId: string;
}) => Promise<T>;

export type ReplaceDocumentHighlights = (
  viewerDocumentId: string,
  regions: DrawableHighlightRegion[],
  options: { contents: string },
) => boolean;

function isTrackedHighlightRef(
  refsByDocument: Record<string, ViewerHighlightAnnotationRef[]>,
  documentId: string,
  annotationId: string,
): boolean {
  return Boolean(
    refsByDocument[documentId]?.some((ref) => ref.id === annotationId),
  );
}

function removeTrackedHighlightRef(
  refsByDocument: Record<string, ViewerHighlightAnnotationRef[]>,
  documentId: string,
  annotationId: string,
): void {
  const refs = refsByDocument[documentId];
  if (!refs?.length) {
    delete refsByDocument[documentId];
    return;
  }

  const remainingRefs = refs.filter((ref) => ref.id !== annotationId);
  if (remainingRefs.length) {
    refsByDocument[documentId] = remainingRefs;
  } else {
    delete refsByDocument[documentId];
  }
}

function addTrackedHighlightRef(
  refsByDocument: Record<string, ViewerHighlightAnnotationRef[]>,
  documentId: string,
  ref: ViewerHighlightAnnotationRef,
): void {
  refsByDocument[documentId] = [...(refsByDocument[documentId] ?? []), ref];
}

export function useTransientHighlights({
  annotationPort,
  viewerIdentity,
  viewerState,
}: UseTransientHighlightsOptions) {
  const highlightRefs = useRef<Record<string, ViewerHighlightAnnotationRef[]>>(
    {},
  );

  const createTrackedTransientHighlight = useCallback(
    (
      viewerDocumentId: string,
      pageIndex: number,
      annotation: unknown,
      ref: ViewerHighlightAnnotationRef,
    ) => {
      const created = annotationPort.createAnnotation(
        viewerDocumentId,
        pageIndex,
        annotation,
      );
      if (!created) {
        return false;
      }
      addTrackedHighlightRef(highlightRefs.current, viewerDocumentId, ref);
      return true;
    },
    [annotationPort],
  );

  const purgeAndUntrackHighlightRef = useCallback(
    (viewerDocumentId: string, ref: ViewerHighlightAnnotationRef) => {
      const purged = annotationPort.purgeAnnotation(
        viewerDocumentId,
        ref.pageIndex,
        ref.id,
      );
      if (!purged) {
        return false;
      }
      removeTrackedHighlightRef(
        highlightRefs.current,
        viewerDocumentId,
        ref.id,
      );
      return true;
    },
    [annotationPort],
  );

  const clearDocumentHighlights = useCallback(
    (target: ClearDocumentHighlightsTarget) => {
      const documentIds =
        target.type === "all"
          ? Object.keys(highlightRefs.current)
          : target.type === "viewer"
            ? [target.viewerDocumentId]
            : viewerIdentity.viewerDocumentIdsForBackendId(
                target.backendDocumentId,
              );
      let firstPurgeError: unknown = null;
      let hasPurgeError = false;
      let hasRejectedPurge = false;

      for (const id of documentIds) {
        const refs = [...(highlightRefs.current[id] ?? [])];
        if (!refs.length) {
          delete highlightRefs.current[id];
          continue;
        }

        for (const ref of refs) {
          try {
            const purged = purgeAndUntrackHighlightRef(id, ref);
            if (!purged) {
              hasRejectedPurge = true;
            }
          } catch (error) {
            if (!hasPurgeError) {
              firstPurgeError = error;
              hasPurgeError = true;
            }
          }
        }
      }

      if (hasPurgeError) {
        throw firstPurgeError;
      }
      return !hasRejectedPurge;
    },
    [purgeAndUntrackHighlightRef, viewerIdentity],
  );

  const restoreDocumentHighlights = useCallback(
    (documentId: string, refs: ViewerHighlightAnnotationRef[]) => {
      if (!refs.length) return;

      for (const ref of refs) {
        if (isTrackedHighlightRef(highlightRefs.current, documentId, ref.id)) {
          continue;
        }

        const highlight = buildRestoredTransientHighlight(ref);
        const created = createTrackedTransientHighlight(
          documentId,
          highlight.pageIndex,
          highlight.annotation,
          highlight.ref,
        );
        if (!created) {
          throw new Error("PDF annotations are still initializing.");
        }
      }
    },
    [createTrackedTransientHighlight],
  );

  const withTransientHighlightsSuspended =
    useCallback<WithTransientHighlightsSuspended>(
      async ({ assertCanSuspend, run, shouldRestore, viewerDocumentId }) => {
        const transientRefs = [
          ...(highlightRefs.current[viewerDocumentId] ?? []),
        ];
        if (!transientRefs.length) {
          return await run();
        }

        let hasPrimaryError = false;
        assertCanSuspend?.();
        try {
          const purged = clearDocumentHighlights({
            type: "viewer",
            viewerDocumentId,
          });
          if (!purged) {
            throw new Error("PDF annotations are still initializing.");
          }
          return await run();
        } catch (error) {
          hasPrimaryError = true;
          throw error;
        } finally {
          if (shouldRestore()) {
            try {
              restoreDocumentHighlights(viewerDocumentId, transientRefs);
            } catch (error) {
              if (!hasPrimaryError) {
                throw error;
              }
              logApiError("Failed to restore transient highlights", error);
            }
          }
        }
      },
      [clearDocumentHighlights, restoreDocumentHighlights],
    );

  const replaceDocumentHighlights = useCallback<ReplaceDocumentHighlights>(
    (documentId, regions, options) => {
      const cleared = clearDocumentHighlights({
        type: "viewer",
        viewerDocumentId: documentId,
      });
      if (!cleared) {
        return false;
      }

      if (!regions.length) {
        return true;
      }

      const highlights = buildTransientHighlightsFromRegions(regions, {
        contents: options.contents,
      });
      if (!highlights.length) {
        return true;
      }

      for (const { pageIndex, annotation, ref } of highlights) {
        const created = createTrackedTransientHighlight(
          documentId,
          pageIndex,
          annotation,
          ref,
        );
        if (!created) {
          return false;
        }
      }
      return true;
    },
    [clearDocumentHighlights, createTrackedTransientHighlight],
  );

  const highlightOpenDocumentRegions = useCallback(
    (documentId: string, regions: DrawableHighlightRegion[]) =>
      replaceDocumentHighlights(documentId, regions, {
        contents: TRANSIENT_HIGHLIGHT_CONTENTS.expandedSelection,
      }),
    [replaceDocumentHighlights],
  );

  const clearHighlightState = useCallback(() => {
    highlightRefs.current = {};
  }, []);

  useEffect(() => {
    const openDocumentIds = new Set(viewerState.openDocumentIds);
    for (const viewerDocumentId of Object.keys(highlightRefs.current)) {
      if (!openDocumentIds.has(viewerDocumentId)) {
        clearDocumentHighlights({
          type: "viewer",
          viewerDocumentId,
        });
      }
    }
  }, [clearDocumentHighlights, viewerState.openDocumentIds]);

  useEffect(() => () => clearHighlightState(), [clearHighlightState]);

  return {
    clearDocumentHighlights,
    clearHighlightState,
    highlightOpenDocumentRegions,
    highlightRefs,
    replaceDocumentHighlights,
    withTransientHighlightsSuspended,
  };
}

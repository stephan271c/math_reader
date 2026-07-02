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
  type TransientHighlightBuildResult,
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
  isCurrent,
  run,
  viewerDocumentId,
}: {
  isCurrent: () => boolean;
  run: () => Promise<T>;
  viewerDocumentId: string;
}) => Promise<T>;

export type ReplaceDocumentHighlights = (
  viewerDocumentId: string,
  regions: DrawableHighlightRegion[],
  options: { contents: string },
) => boolean;

type DocumentTransientHighlightState = {
  desired: TransientHighlightBuildResult[];
  appliedRefs: ViewerHighlightAnnotationRef[];
};

function pdfAnnotationsInitializingError(): Error {
  return new Error("PDF annotations are still initializing.");
}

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

export function useTransientHighlights({
  annotationPort,
  viewerIdentity,
  viewerState,
}: UseTransientHighlightsOptions) {
  const documentHighlightStates = useRef<
    Record<string, DocumentTransientHighlightState>
  >({});
  const highlightRefs = useRef<Record<string, ViewerHighlightAnnotationRef[]>>(
    {},
  );

  const commitDocumentHighlightState = useCallback(
    (
      documentId: string,
      state: DocumentTransientHighlightState | null,
    ) => {
      if (!state || (!state.desired.length && !state.appliedRefs.length)) {
        delete documentHighlightStates.current[documentId];
        delete highlightRefs.current[documentId];
        return;
      }

      const appliedRefs = [...state.appliedRefs];
      documentHighlightStates.current[documentId] = {
        desired: [...state.desired],
        appliedRefs,
      };

      if (appliedRefs.length) {
        highlightRefs.current[documentId] = appliedRefs;
      } else {
        delete highlightRefs.current[documentId];
      }
    },
    [],
  );

  const documentHighlightStateFor = useCallback(
    (documentId: string): DocumentTransientHighlightState => {
      const existingState = documentHighlightStates.current[documentId];
      const appliedRefs =
        highlightRefs.current[documentId] ?? existingState?.appliedRefs ?? [];
      return {
        desired: [...(existingState?.desired ?? [])],
        appliedRefs: [...appliedRefs],
      };
    },
    [],
  );

  const addAppliedHighlightRef = useCallback(
    (documentId: string, ref: ViewerHighlightAnnotationRef) => {
      const currentState = documentHighlightStateFor(documentId);
      commitDocumentHighlightState(documentId, {
        desired: currentState.desired,
        appliedRefs: [...currentState.appliedRefs, ref],
      });
    },
    [commitDocumentHighlightState, documentHighlightStateFor],
  );

  const removeAppliedHighlightRef = useCallback(
    (documentId: string, annotationId: string) => {
      const currentState = documentHighlightStateFor(documentId);
      removeTrackedHighlightRef(highlightRefs.current, documentId, annotationId);

      commitDocumentHighlightState(documentId, {
        desired: currentState.desired,
        appliedRefs: currentState.appliedRefs.filter(
          (ref) => ref.id !== annotationId,
        ),
      });
    },
    [commitDocumentHighlightState, documentHighlightStateFor],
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
      addAppliedHighlightRef(viewerDocumentId, ref);
      return true;
    },
    [addAppliedHighlightRef, annotationPort],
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
      removeAppliedHighlightRef(viewerDocumentId, ref.id);
      return true;
    },
    [annotationPort, removeAppliedHighlightRef],
  );

  const clearDocumentHighlights = useCallback(
    (target: ClearDocumentHighlightsTarget) => {
      const allDocumentIds = new Set([
        ...Object.keys(documentHighlightStates.current),
        ...Object.keys(highlightRefs.current),
      ]);
      const documentIds =
        target.type === "all"
          ? [...allDocumentIds]
          : target.type === "viewer"
            ? [target.viewerDocumentId]
            : viewerIdentity.viewerDocumentIdsForBackendId(
                target.backendDocumentId,
              );
      let firstPurgeError: unknown = null;
      let hasPurgeError = false;
      let hasRejectedPurge = false;

      for (const id of documentIds) {
        const refs = documentHighlightStateFor(id).appliedRefs;
        if (!refs.length) {
          commitDocumentHighlightState(id, null);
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

        if (!documentHighlightStateFor(id).appliedRefs.length) {
          commitDocumentHighlightState(id, null);
        }
      }

      if (hasPurgeError) {
        throw firstPurgeError;
      }
      return !hasRejectedPurge;
    },
    [
      commitDocumentHighlightState,
      documentHighlightStateFor,
      purgeAndUntrackHighlightRef,
      viewerIdentity,
    ],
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
          throw pdfAnnotationsInitializingError();
        }
      }
    },
    [createTrackedTransientHighlight],
  );

  const withTransientHighlightsSuspended =
    useCallback<WithTransientHighlightsSuspended>(
      async ({ isCurrent, run, viewerDocumentId }) => {
        const suspendedState = documentHighlightStateFor(viewerDocumentId);
        const transientRefs = suspendedState.appliedRefs;
        if (!transientRefs.length) {
          return await run();
        }

        let hasPrimaryError = false;
        try {
          const purged = clearDocumentHighlights({
            type: "viewer",
            viewerDocumentId,
          });
          if (!purged) {
            throw pdfAnnotationsInitializingError();
          }
          return await run();
        } catch (error) {
          hasPrimaryError = true;
          throw error;
        } finally {
          if (isCurrent()) {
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
      [
        clearDocumentHighlights,
        documentHighlightStateFor,
        restoreDocumentHighlights,
      ],
    );

  const rollbackCreatedReplacementHighlights = useCallback(
    (documentId: string, refs: ViewerHighlightAnnotationRef[]) => {
      let firstPurgeError: unknown = null;
      let hasPurgeError = false;
      let hasRejectedPurge = false;

      for (const ref of refs) {
        try {
          const purged = purgeAndUntrackHighlightRef(documentId, ref);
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

      if (hasPurgeError) {
        throw firstPurgeError;
      }
      return !hasRejectedPurge;
    },
    [purgeAndUntrackHighlightRef],
  );

  const applyDesiredDocumentHighlights = useCallback(
    (documentId: string, desired: TransientHighlightBuildResult[]) => {
      const createdRefs: ViewerHighlightAnnotationRef[] = [];
      for (const { pageIndex, annotation, ref } of desired) {
        let created: boolean;
        try {
          created = createTrackedTransientHighlight(
            documentId,
            pageIndex,
            annotation,
            ref,
          );
        } catch (error) {
          try {
            const rolledBack = rollbackCreatedReplacementHighlights(
              documentId,
              createdRefs,
            );
            if (!rolledBack) {
              logApiError(
                "Failed to roll back transient highlights",
                pdfAnnotationsInitializingError(),
              );
            }
          } catch (rollbackError) {
            logApiError(
              "Failed to roll back transient highlights",
              rollbackError,
            );
          }
          throw error;
        }

        if (!created) {
          const rolledBack = rollbackCreatedReplacementHighlights(
            documentId,
            createdRefs,
          );
          if (!rolledBack) {
            throw pdfAnnotationsInitializingError();
          }
          commitDocumentHighlightState(documentId, null);
          return false;
        }
        createdRefs.push(ref);
      }

      commitDocumentHighlightState(documentId, {
        desired,
        appliedRefs: desired.map((highlight) => highlight.ref),
      });
      return true;
    },
    [
      commitDocumentHighlightState,
      createTrackedTransientHighlight,
      rollbackCreatedReplacementHighlights,
    ],
  );

  const replaceDocumentHighlights = useCallback<ReplaceDocumentHighlights>(
    (documentId, regions, options) => {
      const desired = buildTransientHighlightsFromRegions(regions, {
        contents: options.contents,
      });
      const cleared = clearDocumentHighlights({
        type: "viewer",
        viewerDocumentId: documentId,
      });
      if (!cleared) {
        return false;
      }

      if (!desired.length) {
        commitDocumentHighlightState(documentId, null);
        return true;
      }

      return applyDesiredDocumentHighlights(documentId, desired);
    },
    [
      applyDesiredDocumentHighlights,
      clearDocumentHighlights,
      commitDocumentHighlightState,
    ],
  );

  const highlightOpenDocumentRegions = useCallback(
    (documentId: string, regions: DrawableHighlightRegion[]) =>
      replaceDocumentHighlights(documentId, regions, {
        contents: TRANSIENT_HIGHLIGHT_CONTENTS.expandedSelection,
      }),
    [replaceDocumentHighlights],
  );

  const clearHighlightState = useCallback(() => {
    documentHighlightStates.current = {};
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

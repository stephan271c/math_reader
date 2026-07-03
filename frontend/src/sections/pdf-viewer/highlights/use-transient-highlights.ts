import { useCallback, useEffect, useRef } from "react";

import type { DrawableHighlightRegion } from "@/lib/pdf-highlights";
import { logApiError } from "@/lib/frontend-logger";
import type { ViewerState } from "@/lib/pdf-viewer-state";
import type { TransientAnnotationAdapterPort } from "@/sections/pdf-viewer/adapter/types";
import type { ViewerDocumentIdentityResolver } from "@/sections/pdf-viewer/pdf-viewer-document-identity";
import {
  buildTransientHighlightsFromRegions,
  TRANSIENT_HIGHLIGHT_CONTENTS,
  transientHighlightRefFor,
  type DesiredTransientHighlight,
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
  desired: DesiredTransientHighlight[];
  appliedRefs: ViewerHighlightAnnotationRef[];
};

function pdfAnnotationsInitializingError(): Error {
  return new Error("PDF annotations are still initializing.");
}

function desiredHighlightsForRefs(
  desired: DesiredTransientHighlight[],
  refs: ViewerHighlightAnnotationRef[],
): DesiredTransientHighlight[] {
  const refIds = new Set(refs.map((ref) => ref.id));
  return desired.filter((highlight) => refIds.has(highlight.annotation.id));
}

function cloneHighlightRef(
  ref: ViewerHighlightAnnotationRef,
): ViewerHighlightAnnotationRef {
  return {
    ...ref,
    rect: {
      origin: { ...ref.rect.origin },
      size: { ...ref.rect.size },
    },
    segmentRects: ref.segmentRects.map((rect) => ({
      origin: { ...rect.origin },
      size: { ...rect.size },
    })),
  };
}

export function useTransientHighlights({
  annotationPort,
  viewerIdentity,
  viewerState,
}: UseTransientHighlightsOptions) {
  const documentHighlightStates = useRef<
    Record<string, DocumentTransientHighlightState>
  >({});

  const commitDocumentHighlightState = useCallback(
    (documentId: string, state: DocumentTransientHighlightState | null) => {
      if (!state || (!state.desired.length && !state.appliedRefs.length)) {
        delete documentHighlightStates.current[documentId];
        return;
      }

      documentHighlightStates.current[documentId] = {
        desired: [...state.desired],
        appliedRefs: state.appliedRefs.map(cloneHighlightRef),
      };
    },
    [],
  );

  const documentHighlightStateFor = useCallback(
    (documentId: string): DocumentTransientHighlightState => {
      const existingState = documentHighlightStates.current[documentId];
      return {
        desired: [...(existingState?.desired ?? [])],
        appliedRefs: existingState?.appliedRefs.map(cloneHighlightRef) ?? [],
      };
    },
    [],
  );

  const getTransientHighlightRefs = useCallback(
    (viewerDocumentId: string): ViewerHighlightAnnotationRef[] =>
      documentHighlightStateFor(viewerDocumentId).appliedRefs.map(
        cloneHighlightRef,
      ),
    [documentHighlightStateFor],
  );

  const createTransientHighlight = useCallback(
    (viewerDocumentId: string, highlight: DesiredTransientHighlight) => {
      const created = annotationPort.createAnnotation(
        viewerDocumentId,
        highlight.pageIndex,
        highlight.annotation,
      );
      if (!created) {
        return null;
      }
      return transientHighlightRefFor(highlight);
    },
    [annotationPort],
  );

  const purgeHighlightRef = useCallback(
    (viewerDocumentId: string, ref: ViewerHighlightAnnotationRef) => {
      const purged = annotationPort.purgeAnnotation(
        viewerDocumentId,
        ref.pageIndex,
        ref.id,
      );
      if (!purged) {
        return false;
      }
      return true;
    },
    [annotationPort],
  );

  const clearDocumentHighlights = useCallback(
    (target: ClearDocumentHighlightsTarget) => {
      const allDocumentIds = new Set([
        ...Object.keys(documentHighlightStates.current),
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
        const currentState = documentHighlightStateFor(id);
        let remainingRefs = currentState.appliedRefs;
        const refs = currentState.appliedRefs;
        if (!refs.length) {
          commitDocumentHighlightState(id, null);
          continue;
        }

        for (const ref of refs) {
          try {
            const purged = purgeHighlightRef(id, ref);
            if (!purged) {
              hasRejectedPurge = true;
              continue;
            }
            remainingRefs = remainingRefs.filter(
              (remainingRef) => remainingRef.id !== ref.id,
            );
          } catch (error) {
            if (!hasPurgeError) {
              firstPurgeError = error;
              hasPurgeError = true;
            }
          }
        }

        if (!remainingRefs.length) {
          commitDocumentHighlightState(id, null);
        } else {
          commitDocumentHighlightState(id, {
            desired: desiredHighlightsForRefs(
              currentState.desired,
              remainingRefs,
            ),
            appliedRefs: remainingRefs,
          });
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
      purgeHighlightRef,
      viewerIdentity,
    ],
  );

  const restoreDocumentHighlights = useCallback(
    (documentId: string, suspendedState: DocumentTransientHighlightState) => {
      if (!suspendedState.desired.length) return;

      const currentState = documentHighlightStateFor(documentId);
      const suspendedDesiredIds = new Set(
        suspendedState.desired.map((highlight) => highlight.annotation.id),
      );
      const restoredRefsById = new Map<string, ViewerHighlightAnnotationRef>(
        currentState.appliedRefs
          .filter((ref) => suspendedDesiredIds.has(ref.id))
          .map((ref): [string, ViewerHighlightAnnotationRef] => [ref.id, ref]),
      );
      const restoredRefs = () =>
        suspendedState.desired.flatMap((highlight) => {
          const ref = restoredRefsById.get(highlight.annotation.id);
          return ref ? [ref] : [];
        });
      const commitRestoredRefs = () => {
        const refs = restoredRefs();
        commitDocumentHighlightState(documentId, {
          desired: desiredHighlightsForRefs(suspendedState.desired, refs),
          appliedRefs: refs,
        });
      };

      for (const highlight of suspendedState.desired) {
        const existingRef = restoredRefsById.get(highlight.annotation.id);
        if (existingRef) {
          continue;
        }

        let created: ViewerHighlightAnnotationRef | null;
        try {
          created = createTransientHighlight(documentId, highlight);
        } catch (error) {
          commitRestoredRefs();
          throw error;
        }
        if (!created) {
          commitRestoredRefs();
          throw pdfAnnotationsInitializingError();
        }
        restoredRefsById.set(created.id, created);
      }

      commitDocumentHighlightState(documentId, {
        desired: suspendedState.desired,
        appliedRefs: restoredRefs(),
      });
    },
    [
      commitDocumentHighlightState,
      createTransientHighlight,
      documentHighlightStateFor,
    ],
  );

  const withTransientHighlightsSuspended =
    useCallback<WithTransientHighlightsSuspended>(
      async ({ isCurrent, run, viewerDocumentId }) => {
        const suspendedState = documentHighlightStateFor(viewerDocumentId);
        if (!suspendedState.appliedRefs.length) {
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
              restoreDocumentHighlights(viewerDocumentId, suspendedState);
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
      let remainingRefs = refs;

      for (const ref of refs) {
        try {
          const purged = purgeHighlightRef(documentId, ref);
          if (!purged) {
            hasRejectedPurge = true;
            continue;
          }
          remainingRefs = remainingRefs.filter(
            (remainingRef) => remainingRef.id !== ref.id,
          );
        } catch (error) {
          if (!hasPurgeError) {
            firstPurgeError = error;
            hasPurgeError = true;
          }
        }
      }

      if (hasPurgeError) {
        return {
          error: firstPurgeError,
          remainingRefs,
          rolledBack: false,
        };
      }
      return {
        error: null,
        remainingRefs,
        rolledBack: !hasRejectedPurge,
      };
    },
    [purgeHighlightRef],
  );

  const applyDesiredDocumentHighlights = useCallback(
    (documentId: string, desired: DesiredTransientHighlight[]) => {
      const createdRefs: ViewerHighlightAnnotationRef[] = [];
      const commitRemainingCreatedRefs = (
        remainingRefs: ViewerHighlightAnnotationRef[],
      ) => {
        commitDocumentHighlightState(documentId, {
          desired: desiredHighlightsForRefs(desired, remainingRefs),
          appliedRefs: remainingRefs,
        });
      };

      for (const highlight of desired) {
        let created: ViewerHighlightAnnotationRef | null;
        try {
          created = createTransientHighlight(documentId, highlight);
        } catch (error) {
          const rollback = rollbackCreatedReplacementHighlights(
            documentId,
            createdRefs,
          );
          if (!rollback.rolledBack) {
            commitRemainingCreatedRefs(rollback.remainingRefs);
            logApiError(
              "Failed to roll back transient highlights",
              rollback.error ?? pdfAnnotationsInitializingError(),
            );
          } else {
            commitDocumentHighlightState(documentId, null);
          }
          throw error;
        }

        if (!created) {
          const rollback = rollbackCreatedReplacementHighlights(
            documentId,
            createdRefs,
          );
          if (!rollback.rolledBack) {
            commitRemainingCreatedRefs(rollback.remainingRefs);
            if (rollback.error) {
              logApiError(
                "Failed to roll back transient highlights",
                rollback.error,
              );
            }
            throw pdfAnnotationsInitializingError();
          }
          commitDocumentHighlightState(documentId, null);
          return false;
        }
        createdRefs.push(created);
      }

      commitDocumentHighlightState(documentId, {
        desired,
        appliedRefs: createdRefs,
      });
      return true;
    },
    [
      commitDocumentHighlightState,
      createTransientHighlight,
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
  }, []);

  useEffect(() => {
    const openDocumentIds = new Set(viewerState.openDocumentIds);
    for (const viewerDocumentId of Object.keys(
      documentHighlightStates.current,
    )) {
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
    getTransientHighlightRefs,
    highlightOpenDocumentRegions,
    replaceDocumentHighlights,
    withTransientHighlightsSuspended,
  };
}

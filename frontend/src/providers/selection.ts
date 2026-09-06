"use client";

import {
  createContext,
  createElement,
  use,
  useCallback,
  useMemo,
  useRef,
  useState,
  type ReactNode,
} from "react";

import {
  createPendingSelection,
  reidentifyPendingSelection,
  type PendingSelection,
} from "@/lib/chat/scope";
import type { DrawableHighlightRegion } from "@/lib/pdf/highlights";
import {
  selectionDocumentIdentitiesMatch,
  type SelectionDocumentIdentity,
} from "@/lib/pdf/selection-document-identity";
import {
  pendingSelectionHighlightOwnerKey,
  type TransientHighlightOwnerKey,
} from "@/sections/pdf-viewer/highlights/transient-highlights";
import {
  CommentEditorProvider,
  MAX_ATTACHMENT_COMMENT_CODE_POINTS,
} from "@/sections/chat/attachments/comment-editor";

export const MAX_PENDING_SELECTION_COUNT = 32;
export const MAX_PENDING_SELECTION_TEXT_CODE_POINTS = 50_000;

export type PendingSelectionStatus = "resolving" | "ready";

export interface PendingSelectionEntry {
  id: string;
  status: PendingSelectionStatus;
  rawSelection: PendingSelection;
  selection: PendingSelection;
  viewerDocumentId: string;
  backendDocumentId: string;
  highlightOwner: TransientHighlightOwnerKey;
  highlightRegions: DrawableHighlightRegion[];
  comment?: string | null;
  /** Defined until the user checks or dismisses an empty editor. */
  commentBuffer?: string;
  submissionId?: string;
  /** Restored entries wait for the backend identity to bind to a live viewer. */
  needsDocumentRebind?: boolean;
}

export interface PendingSelectionScope {
  projectId: string;
}

export type PendingSelectionAdmissionFailure = "count-limit" | "raw-text-limit";

export type PendingSelectionAdmissionResult =
  | { ok: true; entry: PendingSelectionEntry }
  | { ok: false; reason: PendingSelectionAdmissionFailure };

export type PendingSelectionResolutionResult =
  "resolved" | "limit-fallback" | "missing";

interface ReservePendingSelectionInput {
  backendDocumentId: string;
  rawSelection: PendingSelection;
  highlightRegions: DrawableHighlightRegion[];
}

interface ResolvePendingSelectionInput {
  highlightRegions: DrawableHighlightRegion[];
  selection: PendingSelection;
}

interface SelectionState {
  pendingSelections: PendingSelectionEntry[];
  scope: PendingSelectionScope;
  reservePendingSelection: (
    input: ReservePendingSelectionInput,
  ) => PendingSelectionAdmissionResult;
  resolvePendingSelection: (
    id: string,
    input: ResolvePendingSelectionInput,
  ) => PendingSelectionResolutionResult;
  completePendingSelectionWithRawFallback: (id: string) => boolean;
  removePendingSelection: (id: string) => void;
  removeCapturedPendingSelections: (
    ids: readonly string[],
  ) => PendingSelectionEntry[];
  removePendingSelectionsForDocument: (
    identity: SelectionDocumentIdentity,
  ) => void;
  clearPendingSelectionScope: () => void;
  getPendingSelection: (id: string) => PendingSelectionEntry | undefined;
  beginPendingSelectionComment: (id: string) => void;
  setPendingSelectionCommentBuffer: (id: string, text: string) => void;
  savePendingSelectionComment: (id: string) => void;
  dismissPendingSelectionComment: (id: string) => void;
  capturePendingSelections: (
    ids: readonly string[],
    submissionId: string,
  ) => void;
  releasePendingSelections: (submissionId: string) => void;
  rebindPendingSelectionDocument: (
    backendDocumentId: string,
    viewerDocumentId: string,
  ) => void;
}

const SelectionContext = createContext<SelectionState | undefined>(undefined);

export function selectionTextCodePoints(text: string): number {
  let count = 0;
  for (const _character of text) count += 1;
  return count;
}

function selectionTextIsWithinLimit(text: string): boolean {
  let count = 0;
  for (const _character of text) {
    count += 1;
    if (count > MAX_PENDING_SELECTION_TEXT_CODE_POINTS) return false;
  }
  return true;
}

function entryMatchesDocument(
  entry: PendingSelectionEntry,
  identity: SelectionDocumentIdentity,
): boolean {
  return selectionDocumentIdentitiesMatch(
    {
      backendDocumentId: entry.backendDocumentId,
      viewerDocumentId: entry.viewerDocumentId,
    },
    identity,
  );
}

function defaultIdFactory(): string {
  return crypto.randomUUID();
}

export function pendingSelectionStorageKey(projectId: string): string {
  return `math-reader.pdf-selection-draft.v1:${encodeURIComponent(projectId)}`;
}

export function clearStoredProjectSelections(projectId: string): void {
  try {
    localStorage.removeItem(pendingSelectionStorageKey(projectId));
  } catch {
    /* Storage can be unavailable in restricted browser contexts. */
  }
}

/** Receipts can arrive while a different project owns the mounted provider. */
export function settleStoredProjectSelections(
  projectId: string,
  submissionId: string,
  admitted: boolean,
): void {
  const entries = restorePendingSelections(projectId);
  if (!entries.some((entry) => entry.submissionId === submissionId)) return;
  const next = entries.flatMap((entry) => {
    if (entry.submissionId !== submissionId) return [entry];
    if (admitted) return [];
    const { submissionId: _submissionId, ...rest } = entry;
    return [rest];
  });
  try {
    if (next.length)
      localStorage.setItem(
        pendingSelectionStorageKey(projectId),
        JSON.stringify(next),
      );
    else clearStoredProjectSelections(projectId);
  } catch {
    /* The mounted provider still settles its in-memory entries. */
  }
}

function restorePendingSelections(projectId: string): PendingSelectionEntry[] {
  if (typeof localStorage === "undefined") return [];
  try {
    const value: unknown = JSON.parse(
      localStorage.getItem(pendingSelectionStorageKey(projectId)) ?? "[]",
    );
    if (!Array.isArray(value)) return [];
    const seen = new Set<string>();
    return value.slice(0, MAX_PENDING_SELECTION_COUNT).flatMap((item) => {
      if (
        !item ||
        typeof item !== "object" ||
        typeof item.id !== "string" ||
        !item.id ||
        seen.has(item.id) ||
        typeof item.backendDocumentId !== "string" ||
        typeof item.viewerDocumentId !== "string"
      )
        return [];
      try {
        const rawSelection = createPendingSelection(item.rawSelection);
        const selection =
          item.status === "ready"
            ? createPendingSelection(item.selection)
            : reidentifyPendingSelection(rawSelection, {
                type: "backend",
                backendDocumentId: item.backendDocumentId,
                viewerDocumentId: item.viewerDocumentId,
              });
        if (
          !selectionTextIsWithinLimit(rawSelection.text) ||
          !selectionTextIsWithinLimit(selection.text)
        )
          return [];
        if (
          item.comment != null &&
          (typeof item.comment !== "string" ||
            selectionTextCodePoints(item.comment) >
              MAX_ATTACHMENT_COMMENT_CODE_POINTS)
        )
          return [];
        if (
          item.commentBuffer !== undefined &&
          (typeof item.commentBuffer !== "string" ||
            selectionTextCodePoints(item.commentBuffer) >
              MAX_ATTACHMENT_COMMENT_CODE_POINTS)
        )
          return [];
        seen.add(item.id);
        return [
          {
            id: item.id,
            status: "ready" as const,
            rawSelection,
            selection,
            backendDocumentId: item.backendDocumentId,
            viewerDocumentId: item.viewerDocumentId,
            highlightOwner: pendingSelectionHighlightOwnerKey(item.id),
            highlightRegions: selection.pages.flatMap((page) =>
              page.rects.map((rect) => ({
                page_index: page.page_index,
                bbox_2d: [rect.x0, rect.y0, rect.x1, rect.y1] as [
                  number,
                  number,
                  number,
                  number,
                ],
              })),
            ),
            comment: item.comment,
            ...(item.commentBuffer !== undefined
              ? { commentBuffer: item.commentBuffer }
              : {}),
            ...(typeof item.submissionId === "string"
              ? { submissionId: item.submissionId }
              : {}),
            needsDocumentRebind: true,
          },
        ];
      } catch {
        return [];
      }
    });
  } catch {
    return [];
  }
}

export function SelectionProvider({
  children,
  idFactory = defaultIdFactory,
  scope,
}: {
  children?: ReactNode;
  idFactory?: () => string;
  scope: PendingSelectionScope;
}) {
  const [pendingSelections, setPendingSelections] = useState<
    PendingSelectionEntry[]
  >(() => restorePendingSelections(scope.projectId));
  const pendingSelectionsRef = useRef(pendingSelections);
  const issuedIdsRef = useRef(
    new Set(pendingSelections.map((entry) => entry.id)),
  );

  const publish = useCallback(
    (next: PendingSelectionEntry[]) => {
      pendingSelectionsRef.current = next;
      setPendingSelections(next);
      try {
        const key = pendingSelectionStorageKey(scope.projectId);
        if (next.length) localStorage.setItem(key, JSON.stringify(next));
        else localStorage.removeItem(key);
      } catch {
        /* The in-memory draft remains usable when browser storage is unavailable. */
      }
    },
    [scope.projectId],
  );

  const getPendingSelection = useCallback(
    (id: string) =>
      pendingSelectionsRef.current.find((entry) => entry.id === id),
    [],
  );

  const updateComment = useCallback(
    (
      id: string,
      update: (entry: PendingSelectionEntry) => PendingSelectionEntry,
    ) => {
      const current = pendingSelectionsRef.current;
      const index = current.findIndex((entry) => entry.id === id);
      const entry = current[index];
      if (!entry || entry.submissionId) return;
      const next = [...current];
      next[index] = update(entry);
      publish(next);
    },
    [publish],
  );

  const beginPendingSelectionComment = useCallback(
    (id: string) =>
      updateComment(id, (entry) => ({
        ...entry,
        commentBuffer: entry.commentBuffer ?? entry.comment ?? "",
      })),
    [updateComment],
  );
  const setPendingSelectionCommentBuffer = useCallback(
    (id: string, text: string) => {
      if (selectionTextCodePoints(text) > MAX_ATTACHMENT_COMMENT_CODE_POINTS)
        return;
      updateComment(id, (entry) => ({
        ...entry,
        commentBuffer: text,
        ...(text === "" ? { comment: null } : {}),
      }));
    },
    [updateComment],
  );
  const savePendingSelectionComment = useCallback(
    (id: string) =>
      updateComment(id, (entry) => {
        if (entry.commentBuffer === undefined) return entry;
        const { commentBuffer, ...rest } = entry;
        return { ...rest, comment: commentBuffer || null };
      }),
    [updateComment],
  );
  const dismissPendingSelectionComment = useCallback(
    (id: string) =>
      updateComment(id, (entry) => {
        if (entry.commentBuffer !== "") return entry;
        const { commentBuffer: _buffer, ...rest } = entry;
        return { ...rest, comment: null };
      }),
    [updateComment],
  );
  const capturePendingSelections = useCallback(
    (ids: readonly string[], submissionId: string) => {
      const captured = new Set(ids);
      publish(
        pendingSelectionsRef.current.map((entry) =>
          captured.has(entry.id) && !entry.submissionId
            ? { ...entry, submissionId }
            : entry,
        ),
      );
    },
    [publish],
  );
  const releasePendingSelections = useCallback(
    (submissionId: string) => {
      publish(
        pendingSelectionsRef.current.map((entry) => {
          if (entry.submissionId !== submissionId) return entry;
          const { submissionId: _submissionId, ...rest } = entry;
          return rest;
        }),
      );
    },
    [publish],
  );
  const rebindPendingSelectionDocument = useCallback(
    (backendDocumentId: string, viewerDocumentId: string) => {
      const current = pendingSelectionsRef.current;
      if (
        !current.some(
          (entry) =>
            entry.backendDocumentId === backendDocumentId &&
            (entry.needsDocumentRebind ||
              entry.viewerDocumentId !== viewerDocumentId),
        )
      )
        return;
      publish(
        current.map((entry) => {
          if (entry.backendDocumentId !== backendDocumentId) return entry;
          return {
            ...entry,
            viewerDocumentId,
            needsDocumentRebind: false,
            rawSelection: reidentifyPendingSelection(entry.rawSelection, {
              type: "viewer",
              viewerDocumentId,
            }),
            selection: reidentifyPendingSelection(entry.selection, {
              type: "backend",
              backendDocumentId,
              viewerDocumentId,
            }),
          };
        }),
      );
    },
    [publish],
  );

  const reservePendingSelection = useCallback(
    (input: ReservePendingSelectionInput): PendingSelectionAdmissionResult => {
      const current = pendingSelectionsRef.current;
      if (current.length >= MAX_PENDING_SELECTION_COUNT) {
        return { ok: false, reason: "count-limit" };
      }

      const identifiedSelection = reidentifyPendingSelection(
        input.rawSelection,
        {
          type: "backend",
          backendDocumentId: input.backendDocumentId,
          viewerDocumentId: input.rawSelection.identity.viewerDocumentId,
        },
      );
      if (!selectionTextIsWithinLimit(identifiedSelection.text)) {
        return { ok: false, reason: "raw-text-limit" };
      }

      let id = idFactory();
      while (!id || issuedIdsRef.current.has(id)) {
        id = idFactory();
      }
      issuedIdsRef.current.add(id);
      const entry: PendingSelectionEntry = {
        id,
        status: "resolving",
        rawSelection: input.rawSelection,
        selection: identifiedSelection,
        viewerDocumentId: input.rawSelection.identity.viewerDocumentId,
        backendDocumentId: input.backendDocumentId,
        highlightOwner: pendingSelectionHighlightOwnerKey(id),
        highlightRegions: [...input.highlightRegions],
      };
      publish([...current, entry]);
      return { ok: true, entry };
    },
    [idFactory, publish],
  );

  const resolvePendingSelection = useCallback(
    (
      id: string,
      input: ResolvePendingSelectionInput,
    ): PendingSelectionResolutionResult => {
      const current = pendingSelectionsRef.current;
      const index = current.findIndex((entry) => entry.id === id);
      if (index < 0) {
        return "missing";
      }
      const entry = current[index];
      if (
        !entry ||
        input.selection.identity.type !== "backend" ||
        input.selection.identity.backendDocumentId !==
          entry.backendDocumentId ||
        input.selection.identity.viewerDocumentId !== entry.viewerDocumentId
      ) {
        return "missing";
      }

      const withinLimit = selectionTextIsWithinLimit(input.selection.text);
      const nextEntry: PendingSelectionEntry = withinLimit
        ? {
            ...entry,
            status: "ready",
            selection: input.selection,
            highlightRegions: [...input.highlightRegions],
          }
        : { ...entry, status: "ready" };
      const next = [...current];
      next[index] = nextEntry;
      publish(next);
      return withinLimit ? "resolved" : "limit-fallback";
    },
    [publish],
  );

  const completePendingSelectionWithRawFallback = useCallback(
    (id: string): boolean => {
      const current = pendingSelectionsRef.current;
      const index = current.findIndex((entry) => entry.id === id);
      const entry = current[index];
      if (!entry) {
        return false;
      }
      const next = [...current];
      next[index] = { ...entry, status: "ready" };
      publish(next);
      return true;
    },
    [publish],
  );

  const removePendingSelection = useCallback(
    (id: string) => {
      const current = pendingSelectionsRef.current;
      const next = current.filter(
        (entry) => entry.id !== id || entry.submissionId,
      );
      if (next.length !== current.length) {
        publish(next);
      }
    },
    [publish],
  );

  const removeCapturedPendingSelections = useCallback(
    (ids: readonly string[]): PendingSelectionEntry[] => {
      if (ids.length === 0) return [];
      const captured = new Set(ids);
      const current = pendingSelectionsRef.current;
      const removed = current.filter((entry) => captured.has(entry.id));
      if (removed.length === 0) return [];
      const next = current.filter((entry) => !captured.has(entry.id));
      publish(next);
      return removed;
    },
    [publish],
  );

  const removePendingSelectionsForDocument = useCallback(
    (identity: SelectionDocumentIdentity) => {
      const current = pendingSelectionsRef.current;
      const next = current.filter(
        (entry) => !entryMatchesDocument(entry, identity),
      );
      if (next.length !== current.length) {
        publish(next);
      }
    },
    [publish],
  );

  const clearPendingSelectionScope = useCallback(() => {
    if (pendingSelectionsRef.current.length > 0) {
      publish([]);
    }
  }, [publish]);

  const value = useMemo<SelectionState>(
    () => ({
      pendingSelections,
      scope,
      reservePendingSelection,
      resolvePendingSelection,
      completePendingSelectionWithRawFallback,
      removePendingSelection,
      removeCapturedPendingSelections,
      removePendingSelectionsForDocument,
      clearPendingSelectionScope,
      getPendingSelection,
      beginPendingSelectionComment,
      setPendingSelectionCommentBuffer,
      savePendingSelectionComment,
      dismissPendingSelectionComment,
      capturePendingSelections,
      releasePendingSelections,
      rebindPendingSelectionDocument,
    }),
    [
      clearPendingSelectionScope,
      completePendingSelectionWithRawFallback,
      pendingSelections,
      removeCapturedPendingSelections,
      removePendingSelection,
      removePendingSelectionsForDocument,
      reservePendingSelection,
      resolvePendingSelection,
      scope,
      getPendingSelection,
      beginPendingSelectionComment,
      setPendingSelectionCommentBuffer,
      savePendingSelectionComment,
      dismissPendingSelectionComment,
      capturePendingSelections,
      releasePendingSelections,
      rebindPendingSelectionDocument,
    ],
  );

  // The callbacks inside value read pendingSelectionsRef only when invoked;
  // rendering the provider does not dereference it.
  return createElement(
    SelectionContext.Provider,
    // eslint-disable-next-line react-hooks/refs
    { value },
    createElement(CommentEditorProvider, null, children),
  );
}

export function useSelection(): SelectionState {
  const context = use(SelectionContext);
  if (!context) {
    throw new Error("useSelection must be used within a SelectionProvider");
  }
  return context;
}

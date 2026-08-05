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
}

export interface PendingSelectionScope {
  apiUrl: string;
  projectId: string;
}

export type PendingSelectionAdmissionFailure = "count-limit" | "raw-text-limit";

export type PendingSelectionAdmissionResult =
  | { ok: true; entry: PendingSelectionEntry }
  | { ok: false; reason: PendingSelectionAdmissionFailure };

export type PendingSelectionResolutionResult =
  "resolved" | "limit-fallback" | "missing";

export type PendingSelectionRestoreResult = Readonly<{
  omittedCount: number;
  restoredCount: number;
}>;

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
  restoreCapturedPendingSelections: (
    entries: readonly PendingSelectionEntry[],
  ) => PendingSelectionRestoreResult;
  removePendingSelectionsForDocument: (
    identity: SelectionDocumentIdentity,
  ) => void;
  clearPendingSelectionScope: () => void;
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
  >([]);
  const pendingSelectionsRef = useRef(pendingSelections);
  const issuedIdsRef = useRef(new Set<string>());

  const publish = useCallback((next: PendingSelectionEntry[]) => {
    pendingSelectionsRef.current = next;
    setPendingSelections(next);
  }, []);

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
      const next = current.filter((entry) => entry.id !== id);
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

  const restoreCapturedPendingSelections = useCallback(
    (
      entries: readonly PendingSelectionEntry[],
    ): PendingSelectionRestoreResult => {
      const current = pendingSelectionsRef.current;
      const presentIds = new Set(current.map((entry) => entry.id));
      const restored: PendingSelectionEntry[] = [];
      let omittedCount = 0;
      for (const entry of entries) {
        if (presentIds.has(entry.id)) continue;
        if (
          current.length + restored.length >= MAX_PENDING_SELECTION_COUNT ||
          entry.status !== "ready" ||
          !selectionTextIsWithinLimit(entry.selection.text)
        ) {
          omittedCount += 1;
          continue;
        }
        presentIds.add(entry.id);
        issuedIdsRef.current.add(entry.id);
        restored.push({
          ...entry,
          highlightRegions: [...entry.highlightRegions],
        });
      }
      if (restored.length > 0) publish([...restored, ...current]);
      return { omittedCount, restoredCount: restored.length };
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
      restoreCapturedPendingSelections,
      removePendingSelectionsForDocument,
      clearPendingSelectionScope,
    }),
    [
      clearPendingSelectionScope,
      completePendingSelectionWithRawFallback,
      pendingSelections,
      removeCapturedPendingSelections,
      removePendingSelection,
      removePendingSelectionsForDocument,
      reservePendingSelection,
      restoreCapturedPendingSelections,
      resolvePendingSelection,
      scope,
    ],
  );

  // The callbacks inside value read pendingSelectionsRef only when invoked;
  // rendering the provider does not dereference it.
  // eslint-disable-next-line react-hooks/refs
  return createElement(SelectionContext.Provider, { value }, children);
}

export function useSelection(): SelectionState {
  const context = use(SelectionContext);
  if (!context) {
    throw new Error("useSelection must be used within a SelectionProvider");
  }
  return context;
}

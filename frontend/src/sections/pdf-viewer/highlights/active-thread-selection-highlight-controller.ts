import type { DrawableHighlightRegion } from "@/lib/pdf/highlights";
import type {
  ActiveThreadSelectionHandoff,
  ActiveThreadSelectionHandoffAcknowledgement,
} from "@/sections/pdf-viewer/selection/pdf-viewer-selection-context";
import type {
  ClearTransientHighlightOwner,
  ReplaceTransientHighlightOwner,
} from "./transient-highlight-controller";
import {
  ACTIVE_THREAD_SELECTION_HIGHLIGHT_OWNER,
  TRANSIENT_HIGHLIGHT_CONTENTS,
} from "./transient-highlights";

export type ActiveThreadHighlightScope = Readonly<{
  apiUrl: string;
  backendDocumentId: string;
  pageEnd: number;
  pageStart: number;
  projectId: string;
  threadId: string;
  viewerDocumentId: string;
}>;

export type ActiveThreadHighlightReservation = Readonly<{
  generation: number;
  scope: ActiveThreadHighlightScope;
}>;

export type ActiveThreadSelectionHandoffProjection = Readonly<{
  entries: readonly Readonly<{
    entryId: string;
    regions: readonly DrawableHighlightRegion[];
  }>[];
  regions: readonly DrawableHighlightRegion[];
  revision: number;
}>;

type ActiveThreadHighlightPorts = Readonly<{
  clear: ClearTransientHighlightOwner;
  replace: ReplaceTransientHighlightOwner;
  reportFailure: (error: unknown) => void;
}>;

/** Keeps optimistic submitted geometry visible until the durable query includes it. */
export function mergeActiveThreadHighlightRegions(
  durable: readonly DrawableHighlightRegion[],
  optimistic: readonly DrawableHighlightRegion[],
): DrawableHighlightRegion[] {
  const unique = new Map<string, DrawableHighlightRegion>();
  for (const region of [...durable, ...optimistic]) {
    unique.set(`${region.page_index}:${region.bbox_2d.join(":")}`, region);
  }
  return [...unique.values()];
}

/** Projects one complete submitted handoff only at the display boundary. */
export function projectActiveThreadSelectionHandoff(
  scope: ActiveThreadHighlightScope | null,
  handoff: ActiveThreadSelectionHandoff | null,
): ActiveThreadSelectionHandoffProjection | null {
  if (
    !scope ||
    !handoff ||
    handoff.apiUrl !== scope.apiUrl ||
    handoff.projectId !== scope.projectId ||
    handoff.threadId !== scope.threadId
  ) {
    return null;
  }
  const entries = handoff.entries
    .filter(
      (entry) =>
        entry.backendDocumentId === scope.backendDocumentId &&
        entry.viewerDocumentId === scope.viewerDocumentId,
    )
    .map((entry) => ({
      entryId: entry.id,
      regions: entry.highlightRegions.filter(
        (region) =>
          scope.pageStart <= region.page_index &&
          region.page_index <= scope.pageEnd,
      ),
    }))
    .filter((entry) => entry.regions.length > 0);
  return {
    entries,
    regions: entries.flatMap((entry) => entry.regions),
    revision: handoff.revision,
  };
}

/** Proves only the currently queried regions that exact durable geometry owns. */
export function durableHandoffAcknowledgements(
  projection: ActiveThreadSelectionHandoffProjection,
  durableRegions: readonly DrawableHighlightRegion[],
): ActiveThreadSelectionHandoffAcknowledgement[] {
  const durableKeys = new Set(
    durableRegions.map(
      (region) => `${region.page_index}:${region.bbox_2d.join(":")}`,
    ),
  );
  return projection.entries.flatMap((entry) => {
    const regions = entry.regions.filter((region) =>
      durableKeys.has(`${region.page_index}:${region.bbox_2d.join(":")}`),
    );
    return regions.length ? [{ entryId: entry.entryId, regions }] : [];
  });
}

export class ActiveThreadApplyFailureReporter {
  private reportedEpisode: object | null = null;

  report(
    episode: object,
    error: unknown,
    publish: (error: unknown) => void,
  ): void {
    if (this.reportedEpisode === episode) return;
    this.reportedEpisode = episode;
    publish(error);
  }

  acceptSuccess(): void {
    this.reportedEpisode = null;
  }
}

/** Fences async geometry so an obsolete thread/range can never repaint. */
export class ActiveThreadSelectionHighlightController {
  private generation = 0;
  private current: ActiveThreadHighlightReservation | null = null;

  reconcileScope(
    scope: ActiveThreadHighlightScope | null,
    clear: ClearTransientHighlightOwner,
  ): ActiveThreadHighlightReservation | null {
    this.generation += 1;
    this.current = scope ? { generation: this.generation, scope } : null;
    clear({ type: "all" }, ACTIVE_THREAD_SELECTION_HIGHLIGHT_OWNER);
    return this.current;
  }

  apply(
    reservation: ActiveThreadHighlightReservation,
    regions: DrawableHighlightRegion[],
    ports: ActiveThreadHighlightPorts,
  ): boolean {
    if (!this.isCurrent(reservation)) return false;
    const outcome = ports.replace(
      reservation.scope.viewerDocumentId,
      ACTIVE_THREAD_SELECTION_HIGHLIGHT_OWNER,
      regions,
      { contents: TRANSIENT_HIGHLIGHT_CONTENTS.activeThreadSelection },
    );
    if (outcome.status === "applied") return true;
    ports.clear({ type: "all" }, ACTIVE_THREAD_SELECTION_HIGHLIGHT_OWNER);
    ports.reportFailure(
      outcome.cause ?? new Error("PDF annotations are unavailable."),
    );
    return false;
  }

  clearIfCurrent(
    reservation: ActiveThreadHighlightReservation,
    clear: ClearTransientHighlightOwner,
  ): boolean {
    if (!this.isCurrent(reservation)) return false;
    clear({ type: "all" }, ACTIVE_THREAD_SELECTION_HIGHLIGHT_OWNER);
    return true;
  }

  fail(
    reservation: ActiveThreadHighlightReservation,
    error: unknown,
    ports: Pick<ActiveThreadHighlightPorts, "clear" | "reportFailure">,
  ): boolean {
    if (!this.isCurrent(reservation)) return false;
    ports.clear({ type: "all" }, ACTIVE_THREAD_SELECTION_HIGHLIGHT_OWNER);
    ports.reportFailure(error);
    return true;
  }

  dispose(clear: ClearTransientHighlightOwner): void {
    this.generation += 1;
    this.current = null;
    clear({ type: "all" }, ACTIVE_THREAD_SELECTION_HIGHLIGHT_OWNER);
  }

  private isCurrent(reservation: ActiveThreadHighlightReservation): boolean {
    return this.current === reservation;
  }
}

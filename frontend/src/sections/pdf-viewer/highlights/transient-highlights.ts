import { PdfAnnotationSubtype } from "@embedpdf/models";
import type { PdfAnnotationFlagName } from "@embedpdf/models";

import {
  regionToHighlightRect,
  unionHighlightRects,
  type DrawableHighlightRegion,
  type HighlightRect,
} from "@/lib/pdf/highlights";
import type { ViewerHighlightAnnotationRef } from "@/sections/pdf-viewer/pdf-viewer-facade-types";

const TRANSIENT_HIGHLIGHT_ID_PREFIX = "math-reader-highlight-";
const TRANSIENT_HIGHLIGHT_SOURCE = "math-reader-highlight";
const TRANSIENT_HIGHLIGHT_OWNER_PREFIX = "math-reader-highlight-owner:";
// `locked` prevents structural edits while `readOnly` prevents all interaction.
// EmbedPDF 2.14.1 aligned these flags with their distinct PDF semantics.
const TRANSIENT_HIGHLIGHT_INERT_FLAGS: PdfAnnotationFlagName[] = [
  "locked",
  "readOnly",
];

declare const transientHighlightOwnerKeyBrand: unique symbol;

export type TransientHighlightOwnerKey = string & {
  readonly [transientHighlightOwnerKeyBrand]: true;
};

function transientHighlightOwnerKey(
  category: string,
  identity: string,
): TransientHighlightOwnerKey {
  if (!identity) {
    throw new Error("Transient highlight owner identity must not be empty.");
  }
  return `${TRANSIENT_HIGHLIGHT_OWNER_PREFIX}${category}:${identity}` as TransientHighlightOwnerKey;
}

export const CITATION_FOCUS_HIGHLIGHT_OWNER = transientHighlightOwnerKey(
  "citation-focus",
  "global",
);

export const SELECTION_PREVIEW_HIGHLIGHT_OWNER = transientHighlightOwnerKey(
  "selection-preview",
  "current",
);

export const ACTIVE_THREAD_SELECTION_HIGHLIGHT_OWNER =
  transientHighlightOwnerKey("active-thread-selection", "current");

export function pendingSelectionHighlightOwnerKey(
  pendingEntryId: string,
): TransientHighlightOwnerKey {
  return transientHighlightOwnerKey("pending-selection", pendingEntryId);
}

export const TRANSIENT_HIGHLIGHT_CONTENTS = {
  activeThreadSelection: "Submitted chat selection",
  citation: "Math Reader highlight",
  expandedSelection: "Math Reader expanded selection",
} as const;

export interface TransientHighlightAnnotation {
  id: string;
  type: PdfAnnotationSubtype.HIGHLIGHT;
  pageIndex: number;
  rect: HighlightRect;
  segmentRects: HighlightRect[];
  opacity: 0.32;
  strokeColor: "#f59e0b";
  contents: string;
  author: "Math Reader";
  flags: PdfAnnotationFlagName[];
  custom: {
    source: "math-reader-highlight";
    transient: true;
  };
}

export interface DesiredTransientHighlight {
  pageIndex: number;
  annotation: TransientHighlightAnnotation;
}

interface BuildTransientHighlightOptions {
  contents: string;
  idFactory?: () => string;
}

interface TransientHighlightAnnotationInput {
  contents: string;
  idFactory?: () => string;
  pageIndex: number;
  rect: HighlightRect;
  segmentRects: HighlightRect[];
}

function defaultIdFactory(): string {
  return crypto.randomUUID();
}

function createTransientHighlightId(idFactory = defaultIdFactory): string {
  return `${TRANSIENT_HIGHLIGHT_ID_PREFIX}${idFactory()}`;
}

function buildTransientHighlightAnnotation({
  contents,
  idFactory,
  pageIndex,
  rect,
  segmentRects,
}: TransientHighlightAnnotationInput): DesiredTransientHighlight {
  const id = createTransientHighlightId(idFactory);
  const annotation: TransientHighlightAnnotation = {
    id,
    type: PdfAnnotationSubtype.HIGHLIGHT,
    pageIndex,
    rect,
    segmentRects,
    opacity: 0.32,
    strokeColor: "#f59e0b",
    contents,
    author: "Math Reader",
    flags: [...TRANSIENT_HIGHLIGHT_INERT_FLAGS],
    custom: {
      source: TRANSIENT_HIGHLIGHT_SOURCE,
      transient: true,
    },
  };

  return {
    pageIndex,
    annotation,
  };
}

export function buildTransientHighlightsFromRegions(
  regions: readonly DrawableHighlightRegion[],
  options: BuildTransientHighlightOptions,
): DesiredTransientHighlight[] {
  const grouped = new Map<number, HighlightRect[]>();
  regions.forEach((region) => {
    const existing = grouped.get(region.page_index) ?? [];
    existing.push(regionToHighlightRect(region));
    grouped.set(region.page_index, existing);
  });

  const highlights: DesiredTransientHighlight[] = [];
  grouped.forEach((segmentRects, pageIndex) => {
    const rect = unionHighlightRects(segmentRects);
    if (!rect) {
      return;
    }
    highlights.push(
      buildTransientHighlightAnnotation({
        contents: options.contents,
        idFactory: options.idFactory,
        pageIndex,
        rect,
        segmentRects,
      }),
    );
  });
  return highlights;
}

export function transientHighlightRefFor(
  highlight: DesiredTransientHighlight,
): ViewerHighlightAnnotationRef {
  return {
    id: highlight.annotation.id,
    pageIndex: highlight.pageIndex,
    rect: highlight.annotation.rect,
    segmentRects: highlight.annotation.segmentRects,
    contents: highlight.annotation.contents,
  };
}

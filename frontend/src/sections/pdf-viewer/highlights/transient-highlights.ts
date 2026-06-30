import { PdfAnnotationSubtype } from "@embedpdf/models";

import {
  regionToHighlightRect,
  unionHighlightRects,
  type DrawableHighlightRegion,
  type HighlightRect,
} from "@/lib/pdf-highlights";
import type { ViewerHighlightAnnotationRef } from "@/sections/pdf-viewer/pdf-viewer-facade-types";

const TRANSIENT_HIGHLIGHT_ID_PREFIX = "math-reader-highlight-";
const TRANSIENT_HIGHLIGHT_SOURCE = "math-reader-highlight";

export const TRANSIENT_HIGHLIGHT_CONTENTS = {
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
  custom: {
    source: "math-reader-highlight";
    transient: true;
  };
}

export interface TransientHighlightBuildResult {
  pageIndex: number;
  annotation: TransientHighlightAnnotation;
  ref: ViewerHighlightAnnotationRef;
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
}: TransientHighlightAnnotationInput): TransientHighlightBuildResult {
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
    custom: {
      source: TRANSIENT_HIGHLIGHT_SOURCE,
      transient: true,
    },
  };

  return {
    pageIndex,
    annotation,
    ref: {
      id,
      pageIndex,
      rect,
      segmentRects,
      contents,
    },
  };
}

export function buildTransientHighlightsFromRegions(
  regions: readonly DrawableHighlightRegion[],
  options: BuildTransientHighlightOptions,
): TransientHighlightBuildResult[] {
  const grouped = new Map<number, HighlightRect[]>();
  regions.forEach((region) => {
    const existing = grouped.get(region.page_index) ?? [];
    existing.push(regionToHighlightRect(region));
    grouped.set(region.page_index, existing);
  });

  const highlights: TransientHighlightBuildResult[] = [];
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

export function buildRestoredTransientHighlight(
  ref: ViewerHighlightAnnotationRef,
  options: { idFactory?: () => string } = {},
): TransientHighlightBuildResult {
  return buildTransientHighlightAnnotation({
    contents: ref.contents,
    idFactory: options.idFactory,
    pageIndex: ref.pageIndex,
    rect: ref.rect,
    segmentRects: ref.segmentRects,
  });
}

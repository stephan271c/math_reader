export type HighlightBBox = [number, number, number, number];

export interface DrawableHighlightRegion {
  page_index: number;
  bbox_2d: HighlightBBox;
}

export interface HighlightRect {
  origin: {
    x: number;
    y: number;
  };
  size: {
    width: number;
    height: number;
  };
}

export interface HighlightScrollTarget {
  pageIndex: number;
  pageCoordinates: {
    x: number;
    y: number;
  };
}

export function regionToHighlightRect(
  region: DrawableHighlightRegion,
): HighlightRect {
  const [x0, y0, x1, y1] = region.bbox_2d;
  return {
    origin: { x: x0, y: y0 },
    size: { width: x1 - x0, height: y1 - y0 },
  };
}

export function unionHighlightRects(
  rects: [HighlightRect, ...HighlightRect[]],
): HighlightRect;
export function unionHighlightRects(
  rects: HighlightRect[],
): HighlightRect | null;
export function unionHighlightRects(
  rects: HighlightRect[],
): HighlightRect | null {
  if (!rects.length) {
    return null;
  }
  const left = Math.min(...rects.map((rect) => rect.origin.x));
  const top = Math.min(...rects.map((rect) => rect.origin.y));
  const right = Math.max(
    ...rects.map((rect) => rect.origin.x + rect.size.width),
  );
  const bottom = Math.max(
    ...rects.map((rect) => rect.origin.y + rect.size.height),
  );
  return {
    origin: { x: left, y: top },
    size: { width: right - left, height: bottom - top },
  };
}

export function highlightScrollTargetFromRegions(
  regions: DrawableHighlightRegion[],
): HighlightScrollTarget | null {
  const firstRegion = regions[0];
  if (!firstRegion) {
    return null;
  }

  const rects: [HighlightRect, ...HighlightRect[]] = [
    regionToHighlightRect(firstRegion),
    ...regions
      .slice(1)
      .filter((region) => region.page_index === firstRegion.page_index)
      .map(regionToHighlightRect),
  ];
  const rect = unionHighlightRects(rects);

  return {
    pageIndex: firstRegion.page_index,
    pageCoordinates: {
      x: rect.origin.x + rect.size.width / 2,
      y: rect.origin.y,
    },
  };
}

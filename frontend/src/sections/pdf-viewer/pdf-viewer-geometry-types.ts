export interface PdfViewportRect {
  origin: {
    x: number;
    y: number;
  };
  size: {
    width: number;
    height: number;
  };
}

export interface PdfViewerLayoutElements {
  viewportElement: HTMLElement;
  scrollerElement: HTMLElement;
}

export interface PdfViewerLayoutElementOptions {
  cachedElements?: PdfViewerLayoutElements | null;
  forceRescan?: boolean;
}

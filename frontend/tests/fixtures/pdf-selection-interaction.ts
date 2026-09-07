import { expect, type Page } from "@playwright/test";
import type { PluginRegistry } from "@embedpdf/core";
import {
  PdfAnnotationSubtype,
  type PdfHighlightAnnoObject,
} from "@embedpdf/models";
import type {
  AnnotationPlugin,
  TrackedAnnotation,
} from "@embedpdf/plugin-annotation";
import type { DocumentManagerPlugin } from "@embedpdf/plugin-document-manager";
import type { ScrollPlugin } from "@embedpdf/plugin-scroll";
import type { SelectionPlugin } from "@embedpdf/plugin-selection";

type PdfPoint = { x: number; y: number };
type BoundingBox = { height: number; width: number; x: number; y: number };

type EmbedPdfViewerElement = HTMLElement & {
  registry: Promise<PluginRegistry>;
};

export type PdfSelectionProbe = {
  activeViewerDocumentId: string;
  box: BoundingBox;
  pageIndex: number;
  text: string;
  transientHighlightCount: number;
};

export type TransientHighlightLocation = {
  pageIndex: number;
  rects: Array<{
    height: number;
    width: number;
    x: number;
    y: number;
  }>;
};

type ActivePageProbe = {
  activeViewerDocumentId: string;
  pageBounds: BoundingBox;
  pageIndex: number;
  pageSize: { height: number; width: number };
};

async function readActivePageProbe(page: Page): Promise<ActivePageProbe> {
  // The document/plugin state can be ready before Firefox paints the page.
  // Keep ordinary rendering latency out of the strict geometry assertions.
  await expect
    .poll(
      () =>
        page
          .locator(
            'embedpdf-container #document-content img[src^="blob:"]:visible',
          )
          .evaluateAll((images) =>
            images.some((image) => {
              const bounds = image.getBoundingClientRect();
              return (
                image instanceof HTMLImageElement &&
                image.complete &&
                image.naturalWidth > 0 &&
                bounds.width > 100 &&
                bounds.height > 100 &&
                bounds.right > 0 &&
                bounds.bottom > 0 &&
                bounds.left < window.innerWidth &&
                bounds.top < window.innerHeight
              );
            }),
          ),
      { timeout: 10_000 },
    )
    .toBe(true);

  return page.locator("embedpdf-container").evaluate(async (container) => {
    const viewer = container as EmbedPdfViewerElement;
    const registry = await viewer.registry;
    const documentManager = registry
      .getPlugin<DocumentManagerPlugin>("document-manager")
      ?.provides();
    const scroll = registry.getPlugin<ScrollPlugin>("scroll")?.provides();
    const activeViewerDocumentId = documentManager?.getActiveDocumentId();
    const activeDocument = documentManager?.getActiveDocument();
    const root = container.shadowRoot;
    if (!activeViewerDocumentId || !activeDocument || !scroll || !root) {
      throw new Error("Required EmbedPDF document geometry is unavailable.");
    }

    const pages = scroll
      .forDocument(activeViewerDocumentId)
      .getSpreadPagesWithRotatedSize()
      .flat();
    const pageWithSize = pages[0];
    if (
      pages.length !== 1 ||
      !pageWithSize ||
      activeDocument.pages.length !== 1 ||
      activeDocument.pages[0]?.index !== pageWithSize.index
    ) {
      throw new Error("The selection fixture must expose one PDF page.");
    }

    const documentContent = root.getElementById("document-content");
    if (!documentContent) {
      throw new Error("EmbedPDF document content is unavailable.");
    }
    const expectedRatio =
      pageWithSize.rotatedSize.width / pageWithSize.rotatedSize.height;
    const visiblePageElements = [
      ...documentContent.querySelectorAll<HTMLElement>("*"),
    ].filter((candidate) => {
      const bounds = candidate.getBoundingClientRect();
      return (
        bounds.width > 100 &&
        bounds.height > 100 &&
        bounds.right > 0 &&
        bounds.bottom > 0 &&
        bounds.left < window.innerWidth &&
        bounds.top < window.innerHeight &&
        Math.abs(bounds.width / bounds.height - expectedRatio) < 0.02
      );
    });
    const pageElement = visiblePageElements[0];
    const pageBounds = pageElement?.getBoundingClientRect();
    const hasSameBounds = (candidate: HTMLElement) => {
      const bounds = candidate.getBoundingClientRect();
      return (
        !!pageBounds &&
        Math.abs(bounds.x - pageBounds.x) <= 1 &&
        Math.abs(bounds.y - pageBounds.y) <= 1 &&
        Math.abs(bounds.width - pageBounds.width) <= 1 &&
        Math.abs(bounds.height - pageBounds.height) <= 1
      );
    };
    if (!pageBounds || !visiblePageElements.every(hasSameBounds)) {
      throw new Error(
        `Expected one unambiguous visible EmbedPDF page: ${JSON.stringify(
          visiblePageElements.map((candidate) => {
            const bounds = candidate.getBoundingClientRect();
            return {
              bounds: [bounds.x, bounds.y, bounds.width, bounds.height],
              id: candidate.id,
              tag: candidate.tagName,
            };
          }),
        )}`,
      );
    }

    return {
      activeViewerDocumentId,
      pageBounds: {
        height: pageBounds.height,
        width: pageBounds.width,
        x: pageBounds.x,
        y: pageBounds.y,
      },
      pageIndex: pageWithSize.index,
      pageSize: {
        height: pageWithSize.rotatedSize.height,
        width: pageWithSize.rotatedSize.width,
      },
    };
  });
}

export async function isPdfPageReady(page: Page): Promise<boolean> {
  try {
    await readActivePageProbe(page);
    return true;
  } catch {
    return false;
  }
}

export async function isPdfDocumentReady(
  page: Page,
  expectedViewerDocumentId: string,
): Promise<boolean> {
  try {
    return await page
      .locator("embedpdf-container")
      .evaluate(async (container, expectedDocumentId) => {
        const viewer = container as EmbedPdfViewerElement;
        const registry = await viewer.registry;
        const documentManager = registry
          .getPlugin<DocumentManagerPlugin>("document-manager")
          ?.provides();
        if (!documentManager) return false;
        return (
          documentManager.getActiveDocumentId() === expectedDocumentId &&
          Boolean(documentManager.getActiveDocument())
        );
      }, expectedViewerDocumentId);
  } catch {
    return false;
  }
}

function browserPointFor(probe: ActivePageProbe, point: PdfPoint): PdfPoint {
  const scale = probe.pageBounds.width / probe.pageSize.width;
  return {
    x: probe.pageBounds.x + point.x * scale,
    y: probe.pageBounds.y + point.y * scale,
  };
}

export async function dragPdfTextSelection(
  page: Page,
  { end, start }: { end: PdfPoint; start: PdfPoint },
): Promise<void> {
  const probe = await readActivePageProbe(page);
  const dragStart = browserPointFor(probe, start);
  const dragEnd = browserPointFor(probe, end);
  await page.mouse.move(dragStart.x, dragStart.y);
  await page.mouse.down();
  try {
    await page.mouse.move(dragEnd.x, dragEnd.y, { steps: 16 });
  } finally {
    await page.mouse.up();
  }
}

export async function readPdfSelectionProbe(
  page: Page,
): Promise<PdfSelectionProbe | null> {
  const pageProbe = await readActivePageProbe(page);
  const selection = await page
    .locator("embedpdf-container")
    .evaluate(async (container) => {
      const viewer = container as EmbedPdfViewerElement;
      const registry = await viewer.registry;
      const documentManager = registry
        .getPlugin<DocumentManagerPlugin>("document-manager")
        ?.provides();
      const selectionCapability = registry
        .getPlugin<SelectionPlugin>("selection")
        ?.provides();
      const annotationCapability = registry
        .getPlugin<AnnotationPlugin>("annotation")
        ?.provides();
      const activeViewerDocumentId = documentManager?.getActiveDocumentId();
      if (
        !activeViewerDocumentId ||
        !selectionCapability ||
        !annotationCapability
      ) {
        throw new Error("Required EmbedPDF selection probes are unavailable.");
      }
      const selectionScope = selectionCapability.forDocument(
        activeViewerDocumentId,
      );
      if (selectionScope.getState().selection === null) return null;

      const formatted = selectionScope.getFormattedSelection();
      const selectedText = await selectionScope.getSelectedText().toPromise();
      const rects = formatted.flatMap(({ pageIndex, segmentRects }) =>
        segmentRects.map((rect) => ({
          height: rect.size.height,
          pageIndex,
          width: rect.size.width,
          x: rect.origin.x,
          y: rect.origin.y,
        })),
      );
      const annotationScope = annotationCapability.forDocument(
        activeViewerDocumentId,
      );
      const transientHighlightCount = annotationScope
        .getAnnotations()
        .filter(
          ({ object }) =>
            object.custom?.source === "math-reader-highlight" &&
            object.custom?.transient === true,
        ).length;
      return {
        activeViewerDocumentId,
        rects,
        text: selectedText.join(" "),
        transientHighlightCount,
      };
    });
  if (!selection || selection.rects.length === 0) return null;
  if (
    selection.activeViewerDocumentId !== pageProbe.activeViewerDocumentId ||
    selection.rects.some((rect) => rect.pageIndex !== pageProbe.pageIndex)
  ) {
    throw new Error("Selection geometry does not belong to the active page.");
  }

  const scale = pageProbe.pageBounds.width / pageProbe.pageSize.width;
  const left = Math.min(...selection.rects.map((rect) => rect.x));
  const top = Math.min(...selection.rects.map((rect) => rect.y));
  const right = Math.max(...selection.rects.map((rect) => rect.x + rect.width));
  const bottom = Math.max(
    ...selection.rects.map((rect) => rect.y + rect.height),
  );
  return {
    activeViewerDocumentId: selection.activeViewerDocumentId,
    box: {
      height: (bottom - top) * scale,
      width: (right - left) * scale,
      x: pageProbe.pageBounds.x + left * scale,
      y: pageProbe.pageBounds.y + top * scale,
    },
    pageIndex: pageProbe.pageIndex,
    text: selection.text,
    transientHighlightCount: selection.transientHighlightCount,
  };
}

export async function readTransientHighlightLocations(
  page: Page,
): Promise<TransientHighlightLocation[]> {
  return page
    .locator("embedpdf-container")
    .evaluate(async (container, highlightSubtype) => {
      const viewer = container as EmbedPdfViewerElement;
      const registry = await viewer.registry;
      const documentManager = registry
        .getPlugin<DocumentManagerPlugin>("document-manager")
        ?.provides();
      const annotations = registry
        .getPlugin<AnnotationPlugin>("annotation")
        ?.provides();
      const activeViewerDocumentId = documentManager?.getActiveDocumentId();
      if (!activeViewerDocumentId || !annotations) {
        throw new Error("Required EmbedPDF annotation probe is unavailable.");
      }
      const isHighlight = (
        annotation: TrackedAnnotation,
      ): annotation is TrackedAnnotation<PdfHighlightAnnoObject> =>
        annotation.object.type === highlightSubtype;
      const locations = annotations
        .forDocument(activeViewerDocumentId)
        .getAnnotations()
        .filter(
          (
            annotation,
          ): annotation is TrackedAnnotation<PdfHighlightAnnoObject> =>
            isHighlight(annotation) &&
            annotation.object.segmentRects.length > 0 &&
            annotation.object.custom?.source === "math-reader-highlight" &&
            annotation.object.custom?.transient === true,
        )
        .map(({ object }) => ({
          pageIndex: object.pageIndex,
          rects: object.segmentRects
            .map((rect) => ({
              height: rect.size.height,
              width: rect.size.width,
              x: rect.origin.x,
              y: rect.origin.y,
            }))
            .sort(
              (left, right) =>
                left.y - right.y ||
                left.x - right.x ||
                left.height - right.height ||
                left.width - right.width,
            ),
        }));
      return locations.sort(
        (left, right) =>
          left.pageIndex - right.pageIndex ||
          (left.rects[0]?.y ?? 0) - (right.rects[0]?.y ?? 0) ||
          (left.rects[0]?.x ?? 0) - (right.rects[0]?.x ?? 0),
      );
    }, PdfAnnotationSubtype.HIGHLIGHT);
}

export async function readTransientHighlightCount(page: Page): Promise<number> {
  return (await readTransientHighlightLocations(page)).length;
}

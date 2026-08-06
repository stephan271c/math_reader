import type { PluginRegistry } from "@embedpdf/core";
import type { AnnotationPlugin } from "@embedpdf/plugin-annotation";
import type { DocumentManagerPlugin } from "@embedpdf/plugin-document-manager";
import type { ScrollPlugin } from "@embedpdf/plugin-scroll";
import type { Request } from "@playwright/test";

import { expect, test, type Page } from "./fixtures/test";
import { selectionPdfBuffer, twoPagePdfBuffer } from "./fixtures/api-factories";
import { clickEmbedPdfShadowButton } from "./fixtures/browser-support";
import {
  dragPdfTextSelection,
  readPdfSelectionProbe,
} from "./fixtures/pdf-selection-interaction";
import { openOrActivateProjectDocument } from "./fixtures/project-document-navigation";
import { API_ORIGIN, corsHeaders } from "./fixtures/api-core";
import {
  DOC_INDEXED_ID,
  DOC_SECOND_ID,
  setupSidebarWorkflowMocks,
} from "./fixtures/sidebar-workflow";
import { readProbeState } from "./fixtures/workspace-persistence";
import type {
  DocumentAnnotationsRead,
  SaveDocumentAnnotationsRequest,
} from "../src/lib/api-client/types.gen";
import {
  EMBEDPDF_PAGE_BASE_RENDER_SELECTOR,
  EMBEDPDF_PAGE_COLOR_STYLE_ID,
  EMBEDPDF_PAGE_DARK_FILTER,
  EMBEDPDF_PAGE_SURFACE_SELECTOR,
  EMBEDPDF_PAGE_TILE_RENDER_SELECTOR,
} from "../src/sections/pdf-viewer/adapter/embedpdf-page-color-mode";

type EmbedPdfViewerElement = HTMLElement & {
  registry: Promise<PluginRegistry>;
};

type ViewerLifecycleSnapshot = {
  activeDocumentId: string | null;
  annotationIdsByDocument: Record<string, string[]>;
  currentPageByDocument: Record<string, number>;
  documentOrder: string[];
  openDocumentIds: string[];
};

type ViewerMountReference = {
  container: HTMLElement;
  host: HTMLElement | null;
  registry: PluginRegistry;
};

type ViewerMountReferenceGlobal = typeof globalThis & {
  __mathReaderPdfThemeMountReference?: ViewerMountReference;
};

async function readPagePresentation(page: Page) {
  return page.locator("embedpdf-container").evaluate(
    (container, selectors) => {
      const root = container.shadowRoot;
      if (!root) throw new Error("EmbedPDF Shadow DOM is unavailable.");
      const surfaces = [...root.querySelectorAll<HTMLElement>(selectors.page)];
      const baseRenders = [
        ...root.querySelectorAll<HTMLElement>(selectors.base),
      ];
      const tileRenders = [
        ...root.querySelectorAll<HTMLElement>(selectors.tiles),
      ];
      const filtered = new Set([...baseRenders, ...tileRenders]);
      const unrelatedImages = [...root.querySelectorAll<HTMLElement>("img")]
        .filter((image) => !filtered.has(image))
        .map((image) => getComputedStyle(image).filter);

      return {
        baseFilters: baseRenders.map(
          (render) => getComputedStyle(render).filter,
        ),
        colorScheme: container.getAttribute("data-color-scheme"),
        candidateStyles: [
          ...root.querySelectorAll<HTMLElement>("#document-content div"),
        ]
          .map((element) => element.getAttribute("style") ?? "")
          .filter(
            (style) =>
              style.includes("background") || style.includes("transform"),
          ),
        pageBackgrounds: surfaces.map(
          (surface) => getComputedStyle(surface).backgroundColor,
        ),
        styleCount: root.querySelectorAll(`style#${selectors.styleId}`).length,
        tileFilters: tileRenders.map(
          (render) => getComputedStyle(render).filter,
        ),
        unrelatedImageFilters: unrelatedImages,
      };
    },
    {
      base: EMBEDPDF_PAGE_BASE_RENDER_SELECTOR,
      page: EMBEDPDF_PAGE_SURFACE_SELECTOR,
      styleId: EMBEDPDF_PAGE_COLOR_STYLE_ID,
      tiles: EMBEDPDF_PAGE_TILE_RENDER_SELECTOR,
    },
  );
}

async function readViewerTheme(page: Page) {
  return page.locator("embedpdf-container").evaluate((container) => {
    const styles = getComputedStyle(container);
    const read = (name: string) => styles.getPropertyValue(name).trim();
    return {
      accent: read("--ep-accent-primary"),
      app: read("--ep-background-app"),
      colorScheme: container.getAttribute("data-color-scheme"),
    };
  });
}

async function expectDarkPagePresentation(page: Page) {
  await expect
    .poll(
      async () => {
        const presentation = await readPagePresentation(page);
        return (
          presentation.colorScheme === "dark" &&
          presentation.styleCount === 1 &&
          presentation.baseFilters.length > 0 &&
          presentation.tileFilters.length > 0
        );
      },
      { timeout: 15_000 },
    )
    .toBe(true);
  const presentation = await readPagePresentation(page);
  expect(
    presentation.baseFilters.length,
    JSON.stringify(presentation.candidateStyles),
  ).toBeGreaterThan(0);
  expect(presentation.tileFilters.length).toBeGreaterThan(0);
  expect(presentation.baseFilters).toEqual(
    presentation.baseFilters.map(() => EMBEDPDF_PAGE_DARK_FILTER),
  );
  expect(presentation.tileFilters).toEqual(
    presentation.tileFilters.map(() => EMBEDPDF_PAGE_DARK_FILTER),
  );
  expect(presentation.pageBackgrounds).not.toContain("rgb(255, 255, 255)");
  expect(
    presentation.unrelatedImageFilters.every((value) => value === "none"),
  ).toBe(true);
}

async function expectLightPagePresentation(page: Page) {
  await expect
    .poll(
      async () => {
        const presentation = await readPagePresentation(page);
        return (
          presentation.colorScheme === "light" &&
          presentation.styleCount === 0 &&
          presentation.baseFilters.length > 0 &&
          presentation.tileFilters.length > 0
        );
      },
      { timeout: 15_000 },
    )
    .toBe(true);
  const presentation = await readPagePresentation(page);
  expect(presentation.baseFilters.every((value) => value === "none")).toBe(
    true,
  );
  expect(presentation.tileFilters.every((value) => value === "none")).toBe(
    true,
  );
  expect(
    presentation.unrelatedImageFilters.every((value) => value === "none"),
  ).toBe(true);
}

async function readViewerLifecycle(
  page: Page,
): Promise<ViewerLifecycleSnapshot> {
  return page.locator("embedpdf-container").evaluate(async (container) => {
    const viewer = container as EmbedPdfViewerElement;
    const registry = await viewer.registry;
    const documentManager = registry
      .getPlugin<DocumentManagerPlugin>("document-manager")
      ?.provides();
    const annotations = registry
      .getPlugin<AnnotationPlugin>("annotation")
      ?.provides();
    const scroll = registry.getPlugin<ScrollPlugin>("scroll")?.provides();
    if (!documentManager || !annotations || !scroll) {
      throw new Error("Required EmbedPDF lifecycle capabilities are missing.");
    }
    const openDocumentIds = documentManager
      .getOpenDocuments()
      .map((document) => document.id);
    return {
      activeDocumentId: documentManager.getActiveDocumentId(),
      annotationIdsByDocument: Object.fromEntries(
        openDocumentIds.map((documentId) => [
          documentId,
          annotations
            .forDocument(documentId)
            .getAnnotations()
            .map(({ object }) => object.id)
            .sort(),
        ]),
      ),
      currentPageByDocument: Object.fromEntries(
        openDocumentIds.map((documentId) => [
          documentId,
          scroll.forDocument(documentId).getCurrentPage(),
        ]),
      ),
      documentOrder: documentManager.getDocumentOrder(),
      openDocumentIds,
    };
  });
}

function viewerDocumentState(snapshot: ViewerLifecycleSnapshot) {
  return {
    activeDocumentId: snapshot.activeDocumentId,
    currentPageByDocument: snapshot.currentPageByDocument,
    documentOrder: snapshot.documentOrder,
    openDocumentIds: snapshot.openDocumentIds,
  };
}

async function scrollViewerDocumentToPage(
  page: Page,
  documentId: string,
  pageNumber: number,
): Promise<void> {
  await page.locator("embedpdf-container").evaluate(
    async (container, input) => {
      const registry = await (container as EmbedPdfViewerElement).registry;
      const scroll = registry.getPlugin<ScrollPlugin>("scroll")?.provides();
      if (!scroll) throw new Error("EmbedPDF scroll capability is missing.");
      scroll
        .forDocument(input.documentId)
        .scrollToPage({
          alignY: 0,
          behavior: "instant",
          pageNumber: input.pageNumber,
        });
    },
    { documentId, pageNumber },
  );
  await expect
    .poll(
      () =>
        page.locator("embedpdf-container").evaluate(
          async (container, input) => {
            const registry = await (container as EmbedPdfViewerElement).registry;
            const scroll = registry
              .getPlugin<ScrollPlugin>("scroll")
              ?.provides();
            if (!scroll) {
              throw new Error("EmbedPDF scroll capability is missing.");
            }
            const documentScroll = scroll.forDocument(input.documentId);
            return {
              currentPage: documentScroll.getCurrentPage(),
              isChanging: documentScroll.getPageChangeState().isChanging,
            };
          },
          { documentId, pageNumber },
        ),
      { timeout: 10_000 },
    )
    .toEqual({ currentPage: pageNumber, isChanging: false });
}

async function captureViewerMountReference(page: Page): Promise<void> {
  await page.locator("embedpdf-container").evaluate(async (container) => {
    const viewer = container as EmbedPdfViewerElement;
    const runtime = globalThis as ViewerMountReferenceGlobal;
    runtime.__mathReaderPdfThemeMountReference = {
      container: viewer,
      host: viewer.closest<HTMLElement>('[data-testid="embedpdf-viewer-host"]'),
      registry: await viewer.registry,
    };
  });
}

async function readViewerMountIdentity(page: Page) {
  return page.locator("embedpdf-container").evaluate(async (container) => {
    const viewer = container as EmbedPdfViewerElement;
    const reference = (globalThis as ViewerMountReferenceGlobal)
      .__mathReaderPdfThemeMountReference;
    if (!reference) throw new Error("Viewer mount reference was not captured.");
    return {
      containerCount: document.querySelectorAll("embedpdf-container").length,
      sameContainer: reference.container === viewer,
      sameHost:
        reference.host ===
        viewer.closest<HTMLElement>('[data-testid="embedpdf-viewer-host"]'),
      sameRegistry: reference.registry === (await viewer.registry),
    };
  });
}

async function expectOriginalViewerMount(page: Page): Promise<void> {
  // A changed PDFViewer key replaces its custom element and plugin registry,
  // which are the real observable boundaries of that mount.
  await expect
    .poll(() => readViewerMountIdentity(page))
    .toEqual({
      containerCount: 1,
      sameContainer: true,
      sameHost: true,
      sameRegistry: true,
    });
}

test("dark mode keeps real PDF base, tiles, selection, and annotations coherent", async ({
  page,
}) => {
  test.setTimeout(60_000);
  await setupSidebarWorkflowMocks(page);
  await page.route(
    `${API_ORIGIN}/api/v1/documents/${DOC_INDEXED_ID}/pdf`,
    async (route) => {
      await route.fulfill({
        body: selectionPdfBuffer([
          { text: "DARK MODE PDF SELECTION", x: 72, y: 640 },
        ]),
        headers: { ...corsHeaders, "content-type": "application/pdf" },
        status: 200,
      });
    },
  );
  await page.route(
    `${API_ORIGIN}/api/v1/documents/${DOC_SECOND_ID}/pdf`,
    async (route) => {
      await route.fulfill({
        body: twoPagePdfBuffer(),
        headers: { ...corsHeaders, "content-type": "application/pdf" },
        status: 200,
      });
    },
  );

  await page.goto("/");
  await page
    .getByRole("button", { exact: true, name: "Alpha Project" })
    .click();
  await page.getByText("First thread", { exact: true }).click();
  await page.getByRole("button", { name: "Documents" }).click();
  await openOrActivateProjectDocument(page, DOC_INDEXED_ID, "Indexed Paper");
  await openOrActivateProjectDocument(
    page,
    DOC_SECOND_ID,
    "Second Indexed Paper",
  );
  await clickEmbedPdfShadowButton(page, "Zoom Menu");
  await clickEmbedPdfShadowButton(page, "Zoom In");
  await scrollViewerDocumentToPage(page, DOC_SECOND_ID, 2);
  await expect
    .poll(() => readViewerTheme(page))
    .toEqual({
      accent: "#1e3a5f",
      app: "#d8e8f7",
      colorScheme: "light",
    });
  const beforeDark = await readViewerLifecycle(page);
  expect(beforeDark.openDocumentIds).toEqual([DOC_INDEXED_ID, DOC_SECOND_ID]);
  expect(beforeDark.documentOrder).toEqual([DOC_INDEXED_ID, DOC_SECOND_ID]);
  expect(beforeDark.activeDocumentId).toBe(DOC_SECOND_ID);
  expect(beforeDark.currentPageByDocument[DOC_SECOND_ID]).toBe(2);
  const beforeDarkRuntime = await readProbeState(page);
  expect(beforeDarkRuntime.openDocumentIds).toEqual(beforeDark.openDocumentIds);
  expect(beforeDarkRuntime.activeDocumentId).toBe(beforeDark.activeDocumentId);
  expect(beforeDarkRuntime.currentPages[DOC_SECOND_ID]).toBe(2);
  await captureViewerMountReference(page);

  await page.getByRole("button", { name: "Switch to dark mode" }).click();
  await expect(page.locator("html")).toHaveClass(/dark/);
  expect(await page.evaluate(() => localStorage.getItem("theme"))).toBe("dark");
  await expectDarkPagePresentation(page);
  expect(await readViewerTheme(page)).toEqual({
    accent: "#5f8fbe",
    app: "#07121f",
    colorScheme: "dark",
  });
  await expectOriginalViewerMount(page);
  await expect
    .poll(async () => viewerDocumentState(await readViewerLifecycle(page)))
    .toEqual(viewerDocumentState(beforeDark));
  expect(await readProbeState(page)).toEqual(beforeDarkRuntime);

  await clickEmbedPdfShadowButton(page, "Zoom Menu");
  await clickEmbedPdfShadowButton(page, "Zoom In");
  await expectDarkPagePresentation(page);

  await openOrActivateProjectDocument(page, DOC_INDEXED_ID, "Indexed Paper");
  await expectOriginalViewerMount(page);
  const annotationIdsBeforeHighlight = (await readViewerLifecycle(page))
    .annotationIdsByDocument[DOC_INDEXED_ID];

  await expect(async () => {
    await dragPdfTextSelection(page, {
      end: { x: 420, y: 158 },
      start: { x: 68, y: 132 },
    });
    expect((await readPdfSelectionProbe(page))?.text ?? "").toContain(
      "DARK MODE PDF SELECTION",
    );
  }).toPass({ timeout: 10_000 });

  const annotationUrl = `${API_ORIGIN}/api/v1/documents/${DOC_INDEXED_ID}/annotations`;
  let releaseAnnotationSave!: () => void;
  const annotationSaveGate = new Promise<void>((resolve) => {
    releaseAnnotationSave = resolve;
  });
  let markAnnotationSaveStarted!: () => void;
  const annotationSaveStarted = new Promise<void>((resolve) => {
    markAnnotationSaveStarted = resolve;
  });
  let heldAnnotationRequest: Request | undefined;
  let heldFirstAnnotationPut = false;
  await page.route(annotationUrl, async (route) => {
    if (route.request().method() !== "PUT" || heldFirstAnnotationPut) {
      await route.fallback();
      return;
    }
    heldFirstAnnotationPut = true;
    heldAnnotationRequest = route.request();
    markAnnotationSaveStarted();
    await annotationSaveGate;
    await route.fallback();
  });

  await page.getByRole("button", { exact: true, name: "Highlight" }).click();
  await expect
    .poll(
      async () =>
        (await readViewerLifecycle(page)).annotationIdsByDocument[
          DOC_INDEXED_ID
        ].length,
    )
    .toBeGreaterThan(annotationIdsBeforeHighlight.length);
  const annotationIdsAfterHighlight = (await readViewerLifecycle(page))
    .annotationIdsByDocument[DOC_INDEXED_ID];
  const createdAnnotationIds = annotationIdsAfterHighlight.filter(
    (id) => !annotationIdsBeforeHighlight.includes(id),
  );
  expect(createdAnnotationIds).toHaveLength(1);
  await annotationSaveStarted;
  const saveRequest = heldAnnotationRequest;
  if (!saveRequest) throw new Error("Held annotation PUT was not captured.");
  const savedAnnotations = (
    saveRequest.postDataJSON() as SaveDocumentAnnotationsRequest
  ).snapshot.annotations.map(({ annotation }) => annotation.id);
  expect(savedAnnotations).toContain(createdAnnotationIds[0]);
  await expectDarkPagePresentation(page);

  await openOrActivateProjectDocument(
    page,
    DOC_SECOND_ID,
    "Second Indexed Paper",
  );
  await expect
    .poll(
      async () =>
        (await readViewerLifecycle(page)).currentPageByDocument[DOC_SECOND_ID],
    )
    .toBe(2);
  const beforeLight = await readViewerLifecycle(page);
  const beforeLightRuntime = await readProbeState(page);
  expect(beforeLight.activeDocumentId).toBe(DOC_SECOND_ID);
  expect(beforeLight.currentPageByDocument[DOC_SECOND_ID]).toBe(2);
  expect(beforeLight.annotationIdsByDocument[DOC_INDEXED_ID]).toEqual(
    annotationIdsAfterHighlight,
  );

  await page.getByRole("button", { name: "Switch to light mode" }).click();
  await expect(page.locator("html")).not.toHaveClass(/dark/);
  await expectLightPagePresentation(page);
  await expectOriginalViewerMount(page);
  const afterLight = await readViewerLifecycle(page);
  expect(viewerDocumentState(afterLight)).toEqual(
    viewerDocumentState(beforeLight),
  );
  expect(afterLight.annotationIdsByDocument[DOC_INDEXED_ID]).toEqual(
    annotationIdsAfterHighlight,
  );
  expect(await readProbeState(page)).toEqual(beforeLightRuntime);
  expect(await page.evaluate(() => localStorage.getItem("theme"))).toBe(
    "light",
  );

  const annotationSaveResponse = page.waitForResponse(
    (response) => response.request() === saveRequest,
    { timeout: 10_000 },
  );
  releaseAnnotationSave();
  expect((await annotationSaveResponse).status()).toBe(204);
  const persistedAnnotations = await page.evaluate(async (url) => {
    const response = await fetch(url);
    if (!response.ok) {
      throw new Error(`Annotation read failed with ${response.status}.`);
    }
    return (await response.json()) as DocumentAnnotationsRead;
  }, annotationUrl);
  expect(
    persistedAnnotations.snapshot.annotations.map(
      ({ annotation }) => annotation.id,
    ),
  ).toContain(createdAnnotationIds[0]);

  await page.reload();
  await expect(
    page.getByRole("button", { name: "Switch to dark mode" }),
  ).toBeVisible();
  await expect(page.locator("html")).not.toHaveClass(/dark/);
  expect(await page.evaluate(() => localStorage.getItem("theme"))).toBe(
    "light",
  );
});

import type { PluginRegistry } from "@embedpdf/core";
import type { AnnotationPlugin } from "@embedpdf/plugin-annotation";
import type { DocumentManagerPlugin } from "@embedpdf/plugin-document-manager";

import { expect, test, type Page } from "./fixtures/test";
import { selectionPdfBuffer } from "./fixtures/api-factories";
import { clickEmbedPdfShadowButton } from "./fixtures/browser-support";
import {
  dragPdfTextSelection,
  readPdfSelectionProbe,
} from "./fixtures/pdf-selection-interaction";
import { openOrActivateProjectDocument } from "./fixtures/project-document-navigation";
import { API_ORIGIN, corsHeaders } from "./fixtures/api-core";
import {
  DOC_INDEXED_ID,
  setupSidebarWorkflowMocks,
} from "./fixtures/sidebar-workflow";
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
      border: read("--ep-border-default"),
      colorScheme: container.getAttribute("data-color-scheme"),
      hover: read("--ep-interactive-hover"),
      selected: read("--ep-interactive-selected"),
      surface: read("--ep-background-surface"),
      surfaceAlt: read("--ep-background-surface-alt"),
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

async function readAnnotationCount(page: Page): Promise<number> {
  return page.locator("embedpdf-container").evaluate(async (container) => {
    const viewer = container as EmbedPdfViewerElement;
    const registry = await viewer.registry;
    const documentManager = registry
      .getPlugin<DocumentManagerPlugin>("document-manager")
      ?.provides();
    const annotations = registry
      .getPlugin<AnnotationPlugin>("annotation")
      ?.provides();
    const documentId = documentManager?.getActiveDocumentId();
    if (!annotations || !documentId) return 0;
    return annotations.forDocument(documentId).getAnnotations().length;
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

  await page.goto("/");
  await page
    .getByRole("button", { exact: true, name: "Alpha Project" })
    .click();
  await page.getByText("First thread", { exact: true }).click();
  await page.getByRole("button", { name: "Documents" }).click();
  await openOrActivateProjectDocument(page, DOC_INDEXED_ID, "Indexed Paper");
  await expect
    .poll(() => readViewerTheme(page))
    .toEqual({
      accent: "#1e3a5f",
      app: "#d8e8f7",
      border: "#adc2d7",
      colorScheme: "light",
      hover: "#dceaf7",
      selected: "#b9d4eb",
      surface: "#f1f7fd",
      surfaceAlt: "#e3eef9",
    });

  await page.getByRole("button", { name: "Switch to dark mode" }).click();
  await expect(page.locator("html")).toHaveClass(/dark/);
  expect(await page.evaluate(() => localStorage.getItem("theme"))).toBe("dark");
  await expectDarkPagePresentation(page);
  expect(await readViewerTheme(page)).toEqual({
    accent: "#5f8fbe",
    app: "#07121f",
    border: "#28435f",
    colorScheme: "dark",
    hover: "#122942",
    selected: "#204663",
    surface: "#0b1a2a",
    surfaceAlt: "#10243a",
  });

  await clickEmbedPdfShadowButton(page, "Zoom Menu");
  await clickEmbedPdfShadowButton(page, "Zoom In");
  await expectDarkPagePresentation(page);

  await expect(async () => {
    await dragPdfTextSelection(page, {
      end: { x: 420, y: 158 },
      start: { x: 68, y: 132 },
    });
    expect((await readPdfSelectionProbe(page))?.text ?? "").toContain(
      "DARK MODE PDF SELECTION",
    );
  }).toPass({ timeout: 10_000 });
  await page.getByRole("button", { exact: true, name: "Highlight" }).click();
  await expect.poll(() => readAnnotationCount(page)).toBeGreaterThan(0);
  await expectDarkPagePresentation(page);

  await page.getByRole("button", { name: "Switch to light mode" }).click();
  await expect(page.locator("html")).not.toHaveClass(/dark/);
  await expect
    .poll(() => readPagePresentation(page))
    .toMatchObject({ colorScheme: "light", styleCount: 0 });
  expect(await page.evaluate(() => localStorage.getItem("theme"))).toBe(
    "light",
  );

  await page.reload();
  await expect(
    page.getByRole("button", { name: "Switch to dark mode" }),
  ).toBeVisible();
  await expect(page.locator("html")).not.toHaveClass(/dark/);
  expect(await page.evaluate(() => localStorage.getItem("theme"))).toBe(
    "light",
  );
});

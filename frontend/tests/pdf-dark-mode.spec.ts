import { expect, test, type Page } from "./fixtures/test";
import { selectionPdfBuffer } from "./fixtures/api-factories";
import {
  dragPdfTextSelection,
  readPdfSelectionProbe,
} from "./fixtures/pdf-selection-interaction";
import { openOrActivateProjectDocument } from "./fixtures/project-document-navigation";
import { API_ORIGIN, corsHeaders } from "./fixtures/api-core";
import {
  DOC_INDEXED_ID,
  PROJECT_ALPHA_ID,
  setupSidebarWorkflowMocks,
  THREAD_FIRST_ID,
} from "./fixtures/sidebar-workflow";
import {
  EMBEDPDF_PAGE_BASE_RENDER_SELECTOR,
  EMBEDPDF_PAGE_COLOR_STYLE_ID,
  EMBEDPDF_PAGE_DARK_FILTER,
  EMBEDPDF_PAGE_SURFACE_SELECTOR,
  EMBEDPDF_PAGE_TILE_RENDER_SELECTOR,
} from "../src/sections/pdf-viewer/adapter/embedpdf-page-color-mode";

test.use({
  expectedBrowserErrors: {
    entries: [
      {
        browserName: "webkit",
        message:
          "ResizeObserver loop completed with undelivered notifications.",
        optional: true,
      },
    ],
  },
});

async function readPagePresentation(page: Page) {
  return page.locator("embedpdf-container").evaluate(
    (container, selectors) => {
      const root = container.shadowRoot;
      if (!root) throw new Error("EmbedPDF Shadow DOM is unavailable.");
      const baseRenders = [
        ...root.querySelectorAll<HTMLElement>(selectors.base),
      ];
      const tileRenders = [
        ...root.querySelectorAll<HTMLElement>(selectors.tiles),
      ];
      const filtered = new Set([...baseRenders, ...tileRenders]);
      return {
        baseFilters: baseRenders.map(
          (render) => getComputedStyle(render).filter,
        ),
        colorScheme: container.getAttribute("data-color-scheme"),
        pageBackgrounds: [
          ...root.querySelectorAll<HTMLElement>(selectors.page),
        ].map((surface) => getComputedStyle(surface).backgroundColor),
        stylePresent: Boolean(root.getElementById(selectors.styleId)),
        tileFilters: tileRenders.map(
          (render) => getComputedStyle(render).filter,
        ),
        unrelatedImageFilters: [...root.querySelectorAll<HTMLElement>("img")]
          .filter((image) => !filtered.has(image))
          .map((image) => getComputedStyle(image).filter),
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

async function expectDarkPagePresentation(page: Page) {
  await expect
    .poll(async () => {
      const presentation = await readPagePresentation(page);
      return {
        baseReady: presentation.baseFilters.length > 0,
        colorScheme: presentation.colorScheme,
        stylePresent: presentation.stylePresent,
        tilesReady: presentation.tileFilters.length > 0,
      };
    })
    .toEqual({
      baseReady: true,
      colorScheme: "dark",
      stylePresent: true,
      tilesReady: true,
    });
  const presentation = await readPagePresentation(page);
  expect(presentation.baseFilters).toEqual(
    presentation.baseFilters.map(() => EMBEDPDF_PAGE_DARK_FILTER),
  );
  expect(presentation.tileFilters).toEqual(
    presentation.tileFilters.map(() => EMBEDPDF_PAGE_DARK_FILTER),
  );
  expect(presentation.pageBackgrounds).not.toContain("rgb(255, 255, 255)");
  expect(
    presentation.unrelatedImageFilters.every((filter) => filter === "none"),
  ).toBe(true);
}

async function expectLightPagePresentation(page: Page) {
  await expect
    .poll(async () => {
      const presentation = await readPagePresentation(page);
      return {
        colorScheme: presentation.colorScheme,
        filtersCleared:
          presentation.baseFilters.length > 0 &&
          presentation.tileFilters.length > 0 &&
          [...presentation.baseFilters, ...presentation.tileFilters].every(
            (filter) => filter === "none",
          ),
        stylePresent: presentation.stylePresent,
      };
    })
    .toEqual({
      colorScheme: "light",
      filtersCleared: true,
      stylePresent: false,
    });
}

test("theme propagates through the real PDF surface and restores @compat @real-pdf", async ({
  page,
}) => {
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

  await page.goto(
    `/?projectId=${PROJECT_ALPHA_ID}&threadId=${THREAD_FIRST_ID}`,
  );
  await page
    .getByRole("button", { exact: true, name: "Alpha Project" })
    .click();
  await page.getByText("First thread", { exact: true }).click();
  await page.getByRole("button", { name: "Documents" }).click();
  await openOrActivateProjectDocument(page, DOC_INDEXED_ID, "Indexed Paper");

  await page.getByRole("button", { name: "Switch to dark mode" }).click();
  await expect(page.locator("html")).toHaveClass(/dark/);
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

  await page.getByRole("button", { name: "Switch to light mode" }).click();
  await expect(page.locator("html")).not.toHaveClass(/dark/);
  await expectLightPagePresentation(page);

  await page.reload();
  await expect(
    page.getByRole("button", { name: "Switch to dark mode" }),
  ).toBeVisible();
  await expect(page.locator("html")).not.toHaveClass(/dark/);
});

import { expect, test, type Page } from "./fixtures/test";
import type { PluginRegistry } from "@embedpdf/core";
import {
  PdfAnnotationSubtype,
  type PdfHighlightAnnoObject,
} from "@embedpdf/models";
import type {
  AnnotationEvent,
  AnnotationPlugin,
  TrackedAnnotation,
} from "@embedpdf/plugin-annotation";
import type { DocumentManagerPlugin } from "@embedpdf/plugin-document-manager";
import type { ScrollPlugin } from "@embedpdf/plugin-scroll";
import type { SelectionPlugin } from "@embedpdf/plugin-selection";

import type {
  DocumentStatementDetailRead,
  ResolvedSelectionResponse,
} from "../src/lib/api-client/types.gen";
import { API_ORIGIN, corsHeaders, fulfillJson } from "./fixtures/api-core";
import { selectionPdfBuffer } from "./fixtures/api-factories";
import {
  DOC_INDEXED_ID,
  PROJECT_ALPHA_ID,
  setupSidebarWorkflowMocks,
  THREAD_FIRST_ID,
} from "./fixtures/sidebar-workflow";

const SELECTABLE_TEXT = "Sample PDF text for pending selection";
const SELECTABLE_TEXT_REGION = [72, 50, 480, 82] as const;

type BrowserPoint = { x: number; y: number };

type AnnotationMutationType = Extract<
  AnnotationEvent,
  { type: "create" | "delete" | "update" }
>["type"];

type HighlightProbe = {
  browserPoint: BrowserPoint;
  dragEnd: BrowserPoint;
  dragStart: BrowserPoint;
  flags: string[];
  id: string;
  pageIndex: number;
};

type SinglePageProbe = {
  index: number;
  scale: number;
};

type AnnotationLifecycleSnapshot = {
  annotationMutationTypes: AnnotationMutationType[];
  hasPendingAnnotationChanges: boolean;
  hasTextSelection: boolean;
  selectedAnnotationCount: number;
  selectedAnnotationIdHistory: string[][];
  selectedAnnotationIds: string[];
  textSelectionRectCount: number;
};

type InstalledViewerInteractionProbe = AnnotationLifecycleSnapshot & {
  computedCursor: string | null;
  singlePage: SinglePageProbe;
  transient: HighlightProbe | null;
};

type ViewerInteractionProbeRecord = {
  dispose: () => void;
  readAnnotationLifecycle: () => AnnotationLifecycleSnapshot;
  readOrdinaryHighlights: () => HighlightProbe[];
  readSelectedText: () => Promise<string[]>;
};

type EmbedPdfViewerElement = HTMLElement & {
  __mathReaderTransientInteractionProbe?: ViewerInteractionProbeRecord;
  registry: Promise<PluginRegistry>;
};

async function installViewerInteractionProbe(
  page: Page,
): Promise<InstalledViewerInteractionProbe> {
  return page
    .locator("embedpdf-container")
    .evaluate(async (container, highlightSubtype) => {
      const viewer = container as EmbedPdfViewerElement;
      viewer.__mathReaderTransientInteractionProbe?.dispose();
      delete viewer.__mathReaderTransientInteractionProbe;

      const registry = await viewer.registry;
      const documentManager = registry
        .getPlugin<DocumentManagerPlugin>("document-manager")
        ?.provides();
      const annotationCapability = registry
        .getPlugin<AnnotationPlugin>("annotation")
        ?.provides();
      const scrollCapability = registry
        .getPlugin<ScrollPlugin>("scroll")
        ?.provides();
      const selectionCapability = registry
        .getPlugin<SelectionPlugin>("selection")
        ?.provides();
      const documentId = documentManager?.getActiveDocumentId();
      const root = container.shadowRoot;
      if (
        !documentId ||
        !documentManager ||
        !annotationCapability ||
        !scrollCapability ||
        !selectionCapability ||
        !root
      ) {
        throw new Error("Required EmbedPDF capabilities are unavailable.");
      }

      const annotationScope = annotationCapability.forDocument(documentId);
      const scrollScope = scrollCapability.forDocument(documentId);
      const selectionScope = selectionCapability.forDocument(documentId);

      const activeDocument = documentManager.getActiveDocument();
      if (
        !activeDocument ||
        activeDocument.id !== documentId ||
        activeDocument.pages.length !== 1 ||
        activeDocument.pages[0]?.index !== 0
      ) {
        throw new Error(
          "Transient interaction fixture must expose exactly page index 0.",
        );
      }

      const annotations = annotationScope.getAnnotations();
      const isHighlight = (
        annotation: TrackedAnnotation,
      ): annotation is TrackedAnnotation<PdfHighlightAnnoObject> =>
        annotation.object.type === highlightSubtype;
      const transient = annotations.find(
        ({ object }) =>
          (object.custom?.source === "math-reader-highlight" &&
            object.custom?.transient === true) ||
          object.id.startsWith("math-reader-highlight-"),
      );
      if (transient && !isHighlight(transient)) {
        throw new Error("Math Reader transient annotation is not a highlight.");
      }
      const resolvedPages = scrollScope.getSpreadPagesWithRotatedSize().flat();
      const resolvedPage = resolvedPages[0];
      if (resolvedPages.length !== 1 || resolvedPage?.index !== 0) {
        throw new Error(
          "Transient interaction fixture must resolve only page index 0.",
        );
      }

      const pageSize = resolvedPage.rotatedSize;
      const expectedRatio = pageSize.width / pageSize.height;
      const documentContent = root.getElementById("document-content");
      if (!documentContent) {
        throw new Error("EmbedPDF document content is unavailable.");
      }

      const visiblePageElements = [
        ...documentContent.querySelectorAll<HTMLElement>("*"),
      ].filter((candidate) => {
        const rect = candidate.getBoundingClientRect();
        return (
          rect.width > 100 &&
          rect.height > 100 &&
          rect.right > 0 &&
          rect.bottom > 0 &&
          rect.left < window.innerWidth &&
          rect.top < window.innerHeight &&
          Math.abs(rect.width / rect.height - expectedRatio) < 0.02
        );
      });

      const pageElement = visiblePageElements[0];
      const pageBounds = pageElement?.getBoundingClientRect();
      const sameBounds = (candidate: HTMLElement) => {
        const bounds = candidate.getBoundingClientRect();
        return (
          !!pageBounds &&
          Math.abs(bounds.x - pageBounds.x) <= 1 &&
          Math.abs(bounds.y - pageBounds.y) <= 1 &&
          Math.abs(bounds.width - pageBounds.width) <= 1 &&
          Math.abs(bounds.height - pageBounds.height) <= 1
        );
      };
      if (
        !pageElement ||
        !pageBounds ||
        !visiblePageElements.every(sameBounds)
      ) {
        throw new Error(
          "Expected one unambiguous visible EmbedPDF page bound.",
        );
      }
      const scale = pageBounds.width / pageSize.width;
      const verticalScale = pageBounds.height / pageSize.height;
      if (
        !Number.isFinite(scale) ||
        scale <= 0 ||
        Math.abs(scale - verticalScale) > 0.01
      ) {
        throw new Error("Single visible EmbedPDF page scale is inconsistent.");
      }
      const browserPointFor = (point: { x: number; y: number }) => {
        const currentBounds = pageElement.getBoundingClientRect();
        const currentScale = currentBounds.width / pageSize.width;
        return {
          x: currentBounds.x + point.x * currentScale,
          y: currentBounds.y + point.y * currentScale,
        };
      };
      const probeFor = ({
        object,
      }: TrackedAnnotation<PdfHighlightAnnoObject>) => {
        if (object.pageIndex !== 0) {
          throw new Error(
            `Expected highlight ${object.id} on page index 0, found ${object.pageIndex}.`,
          );
        }
        const segmentRect = object.segmentRects[0];
        if (!segmentRect) {
          throw new Error("Expected a highlight with segment geometry.");
        }
        const horizontalInset = Math.min(
          segmentRect.size.width / 4,
          Math.max(2, segmentRect.size.width * 0.08),
        );
        const y = segmentRect.origin.y + segmentRect.size.height / 2;
        return {
          browserPoint: browserPointFor({
            x: segmentRect.origin.x + segmentRect.size.width / 2,
            y,
          }),
          dragEnd: browserPointFor({
            x: segmentRect.origin.x + segmentRect.size.width - horizontalInset,
            y,
          }),
          dragStart: browserPointFor({
            x: segmentRect.origin.x + horizontalInset,
            y,
          }),
          flags: [...(object.flags ?? [])],
          id: object.id,
          pageIndex: object.pageIndex,
        };
      };
      const transientProbe = transient ? probeFor(transient) : null;
      const cursorTarget = transientProbe
        ? root.elementFromPoint(
            transientProbe.browserPoint.x,
            transientProbe.browserPoint.y,
          )
        : null;

      const mutationTypes: AnnotationMutationType[] = [];
      const selectedAnnotationIdHistory = [
        [...annotationScope.getState().selectedUids],
      ];
      const unsubscribeFromAnnotationEvents = annotationScope.onAnnotationEvent(
        (event) => {
          if (
            event.type === "create" ||
            event.type === "update" ||
            event.type === "delete"
          ) {
            mutationTypes.push(event.type);
          }
        },
      );
      const unsubscribeFromState = annotationScope.onStateChange((state) => {
        selectedAnnotationIdHistory.push([...state.selectedUids]);
      });
      const assertActiveDocument = () => {
        if (documentManager.getActiveDocumentId() !== documentId) {
          throw new Error(
            "Transient interaction probe document is no longer active.",
          );
        }
      };
      const readAnnotationLifecycle = (): AnnotationLifecycleSnapshot => {
        assertActiveDocument();
        const selectionState = selectionScope.getState();

        return {
          annotationMutationTypes: [...mutationTypes],
          hasPendingAnnotationChanges:
            annotationScope.getState().hasPendingChanges,
          hasTextSelection: selectionState.selection !== null,
          selectedAnnotationCount:
            annotationScope.getSelectedAnnotations().length,
          selectedAnnotationIdHistory: selectedAnnotationIdHistory.map(
            (selectedAnnotationIds) => [...selectedAnnotationIds],
          ),
          selectedAnnotationIds: [
            ...annotationScope.getSelectedAnnotationIds(),
          ],
          textSelectionRectCount: Object.values(selectionState.rects).reduce(
            (count, rects) => count + rects.length,
            0,
          ),
        };
      };
      const readOrdinaryHighlights = () => {
        assertActiveDocument();
        return annotationScope
          .getAnnotations()
          .filter(
            (
              annotation,
            ): annotation is TrackedAnnotation<PdfHighlightAnnoObject> =>
              isHighlight(annotation) &&
              !(
                (annotation.object.custom?.source === "math-reader-highlight" &&
                  annotation.object.custom?.transient === true) ||
                annotation.object.id.startsWith("math-reader-highlight-")
              ),
          )
          .map(probeFor);
      };
      const readSelectedText = async () => {
        assertActiveDocument();
        if (selectionScope.getState().selection === null) {
          throw new Error(
            "Selected text was requested before a selection existed.",
          );
        }
        return [...(await selectionScope.getSelectedText().toPromise())];
      };
      const dispose = () => {
        unsubscribeFromAnnotationEvents();
        unsubscribeFromState();
      };

      viewer.__mathReaderTransientInteractionProbe = {
        dispose,
        readAnnotationLifecycle,
        readOrdinaryHighlights,
        readSelectedText,
      };

      return {
        ...readAnnotationLifecycle(),
        computedCursor: cursorTarget
          ? getComputedStyle(cursorTarget).cursor
          : null,
        singlePage: {
          index: resolvedPage.index,
          scale,
        },
        transient: transientProbe,
      };
    }, PdfAnnotationSubtype.HIGHLIGHT);
}

async function readAnnotationLifecycleSnapshot(
  page: Page,
): Promise<AnnotationLifecycleSnapshot> {
  return page.locator("embedpdf-container").evaluate((container) => {
    const viewer = container as EmbedPdfViewerElement;
    const probe = viewer.__mathReaderTransientInteractionProbe;
    if (!probe) {
      throw new Error("Transient interaction probe is not installed.");
    }
    return probe.readAnnotationLifecycle();
  });
}

async function readOrdinaryHighlightProbes(
  page: Page,
): Promise<HighlightProbe[]> {
  return page.locator("embedpdf-container").evaluate((container) => {
    const viewer = container as EmbedPdfViewerElement;
    const probe = viewer.__mathReaderTransientInteractionProbe;
    if (!probe) {
      throw new Error("Transient interaction probe is not installed.");
    }
    return probe.readOrdinaryHighlights();
  });
}

async function readSelectedTextAfterDrag(page: Page): Promise<string[]> {
  return page.locator("embedpdf-container").evaluate((container) => {
    const viewer = container as EmbedPdfViewerElement;
    const probe = viewer.__mathReaderTransientInteractionProbe;
    if (!probe) {
      throw new Error("Transient interaction probe is not installed.");
    }
    return probe.readSelectedText();
  });
}

async function setupInteractionMocks(page: Page) {
  await setupSidebarWorkflowMocks(page);

  const pdfUrl = `${API_ORIGIN}/api/v1/documents/${DOC_INDEXED_ID}/pdf`;
  await page.route(pdfUrl, async (route) => {
    await route.fulfill({
      body: selectionPdfBuffer([{ text: SELECTABLE_TEXT, x: 72, y: 720 }]),
      headers: { ...corsHeaders, "content-type": "application/pdf" },
      status: 200,
    });
  });

  const statementUrl = `${API_ORIGIN}/api/v1/documents/${DOC_INDEXED_ID}/statements/0`;
  const statement: DocumentStatementDetailRead = {
    aliases: [],
    author_label: null,
    document_id: DOC_INDEXED_ID,
    document_title: "Indexed Paper",
    line_regions: [{ bbox_2d: [...SELECTABLE_TEXT_REGION], page_index: 0 }],
    markdown_end_line: 3,
    markdown_start_line: 1,
    name: "Lemma 1",
    page_indices: [0],
    pdf_regions: [],
    proof_text: null,
    references: [],
    statement_index: 0,
    statement_text: "Lemma 1 statement.",
    statement_type: "lemma",
    system_number: "1",
    used_by: [],
  };
  await page.route(statementUrl, async (route) => {
    await fulfillJson(route, statement);
  });

  const selectionUrl = `${API_ORIGIN}/api/v1/documents/${DOC_INDEXED_ID}/selection/resolve`;
  const resolvedSelection: ResolvedSelectionResponse = {
    document_id: DOC_INDEXED_ID,
    pages: [
      {
        page_index: 0,
        rects: [
          {
            x0: SELECTABLE_TEXT_REGION[0],
            y0: SELECTABLE_TEXT_REGION[1],
            x1: SELECTABLE_TEXT_REGION[2],
            y1: SELECTABLE_TEXT_REGION[3],
          },
        ],
      },
    ],
    sentence_indices: [],
    source_offsets: { end: SELECTABLE_TEXT.length, start: 0 },
    text: SELECTABLE_TEXT,
  };
  await page.route(selectionUrl, async (route) => {
    if (route.request().method() === "OPTIONS") {
      await route.fallback();
      return;
    }
    await fulfillJson(route, resolvedSelection);
  });

  let annotatedPdfUploads = 0;
  const annotatedPdfUrl = `${pdfUrl}/annotated`;
  await page.route(annotatedPdfUrl, async (route) => {
    if (route.request().method() === "OPTIONS") {
      await route.fulfill({
        body: "",
        headers: {
          ...corsHeaders,
          "access-control-allow-methods": "GET,POST,PATCH,PUT,DELETE,OPTIONS",
        },
        status: 204,
      });
      return;
    }
    if (route.request().method() === "PUT") annotatedPdfUploads += 1;
    await fulfillJson(route, {
      annotation_revision: annotatedPdfUploads,
      document_id: DOC_INDEXED_ID,
      has_annotated_pdf: true,
    });
  });

  return { annotatedPdfUploads: () => annotatedPdfUploads };
}

test.afterEach(async ({ page }) => {
  const viewerLocator = page.locator("embedpdf-container").first();
  if ((await viewerLocator.count()) === 0) return;

  await viewerLocator.evaluate((container) => {
    const viewer = container as EmbedPdfViewerElement;
    viewer.__mathReaderTransientInteractionProbe?.dispose();
    delete viewer.__mathReaderTransientInteractionProbe;
  });
});

test("Math Reader transient highlights defer pointer interaction to the PDF text layer", async ({
  page,
}) => {
  test.setTimeout(60_000);
  const mocks = await setupInteractionMocks(page);
  await page.goto(
    `/?projectId=${PROJECT_ALPHA_ID}&threadId=${THREAD_FIRST_ID}`,
  );

  await page
    .getByRole("button", { name: "Alpha Project", exact: true })
    .click();
  await page.getByText("First thread").click();
  await page.getByRole("button", { name: "Documents" }).click();
  const documentCard = page
    .getByText("Indexed Paper", { exact: true })
    .locator("xpath=ancestor::div[contains(@class, 'rounded-2xl')][1]");
  await documentCard.getByRole("button", { name: "Open" }).click();
  await expect(
    documentCard.getByRole("button", { name: "Active" }),
  ).toBeVisible({ timeout: 15_000 });

  let initial: InstalledViewerInteractionProbe | null = null;
  await expect
    .poll(
      async () => {
        try {
          initial = await installViewerInteractionProbe(page);
          return true;
        } catch {
          return false;
        }
      },
      { timeout: 15_000 },
    )
    .toBe(true);
  const citationButton = page
    .getByRole("button", { name: "Indexed Paper: Lemma 1" })
    .last();
  await citationButton.click();
  await expect
    .poll(
      async () => {
        initial = await installViewerInteractionProbe(page);
        return initial.transient !== null;
      },
      { timeout: 15_000 },
    )
    .toBe(true);
  const settledInitial = initial as InstalledViewerInteractionProbe | null;
  if (!settledInitial)
    throw new Error("EmbedPDF interaction probe did not settle.");
  expect(settledInitial.singlePage.index).toBe(0);
  expect(settledInitial.singlePage.scale).toBeGreaterThan(0);
  expect(settledInitial.transient).not.toBeNull();
  const transient = settledInitial.transient;
  if (!transient) throw new Error("Transient highlight was not created.");
  expect(transient.pageIndex).toBe(settledInitial.singlePage.index);
  expect(transient.flags).toContain("locked");
  expect(settledInitial.computedCursor).not.toBeNull();
  expect(settledInitial.computedCursor).not.toBe("pointer");
  expect(settledInitial.annotationMutationTypes).toEqual([]);
  expect(settledInitial.selectedAnnotationIdHistory[0]).toEqual([]);
  expect(
    settledInitial.selectedAnnotationIdHistory.every(
      (selectedAnnotationIds) => selectedAnnotationIds.length === 0,
    ),
  ).toBe(true);
  expect(settledInitial.selectedAnnotationCount).toBe(0);
  expect(settledInitial.selectedAnnotationIds).not.toContain(transient.id);

  await page.mouse.move(transient.browserPoint.x, transient.browserPoint.y);
  await page.mouse.down();
  try {
    const whilePointerDown = await readAnnotationLifecycleSnapshot(page);
    expect(whilePointerDown.selectedAnnotationIds).not.toContain(transient.id);
    // EmbedPDF derives its annotation outline, handles, and selection menu from
    // this public selected-annotation state.
    expect(whilePointerDown.selectedAnnotationCount).toBe(0);
    expect(whilePointerDown.hasTextSelection).toBe(false);
    expect(whilePointerDown.textSelectionRectCount).toBe(0);
    await expect(
      page.getByRole("button", { name: /delete (?:selected )?annotation/i }),
    ).toHaveCount(0);
  } finally {
    await page.mouse.up();
  }

  const afterCompletedClick = await readAnnotationLifecycleSnapshot(page);
  expect(afterCompletedClick.selectedAnnotationIds).not.toContain(transient.id);
  expect(afterCompletedClick.selectedAnnotationIds).toEqual([]);
  expect(afterCompletedClick.selectedAnnotationCount).toBe(0);
  expect(
    afterCompletedClick.selectedAnnotationIdHistory.every(
      (selectedAnnotationIds) => selectedAnnotationIds.length === 0,
    ),
  ).toBe(true);
  expect(afterCompletedClick.annotationMutationTypes).toEqual([]);
  expect(afterCompletedClick.hasPendingAnnotationChanges).toBe(
    settledInitial.hasPendingAnnotationChanges,
  );
  // Selection state is the public source for the annotation menu, outline,
  // and handles; the delete action also verifies that no menu was exposed.
  await expect(
    page.getByRole("button", { name: /delete (?:selected )?annotation/i }),
  ).toHaveCount(0);

  await page.mouse.move(transient.dragStart.x, transient.dragStart.y);
  await page.mouse.down();
  try {
    await page.mouse.move(transient.dragEnd.x, transient.dragEnd.y, {
      steps: 12,
    });
  } finally {
    await page.mouse.up();
  }
  await expect
    .poll(
      async () =>
        (await readAnnotationLifecycleSnapshot(page)).hasTextSelection,
    )
    .toBe(true);
  expect((await readSelectedTextAfterDrag(page)).join(" ")).toContain(
    "PDF text",
  );

  await page.waitForTimeout(1_100);
  expect(mocks.annotatedPdfUploads()).toBe(0);

  await page.getByRole("button", { name: "Highlight", exact: true }).click();
  await expect.poll(() => readOrdinaryHighlightProbes(page)).toHaveLength(1);
  await expect
    .poll(() => mocks.annotatedPdfUploads(), { timeout: 10_000 })
    .toBeGreaterThan(0);
  const uploadsAfterCreate = mocks.annotatedPdfUploads();

  const ordinary = (await readOrdinaryHighlightProbes(page))[0];
  if (!ordinary) throw new Error("Ordinary highlight was not created.");
  expect(ordinary.pageIndex).toBe(settledInitial.singlePage.index);
  await page.mouse.click(ordinary.browserPoint.x, ordinary.browserPoint.y);
  await expect
    .poll(
      async () =>
        (await readAnnotationLifecycleSnapshot(page)).selectedAnnotationIds,
    )
    .toContain(ordinary.id);

  const deleteAnnotation = page.getByRole("button", {
    name: /delete (?:selected )?annotation/i,
  });
  await expect(deleteAnnotation).toBeVisible();
  await deleteAnnotation.click();
  await expect.poll(() => readOrdinaryHighlightProbes(page)).toHaveLength(0);
  await expect
    .poll(() => mocks.annotatedPdfUploads(), { timeout: 10_000 })
    .toBeGreaterThan(uploadsAfterCreate);
});

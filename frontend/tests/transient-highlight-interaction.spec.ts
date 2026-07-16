import { expect, test, type Page } from "@playwright/test";
import {
  PdfAnnotationSubtype,
  type PdfHighlightAnnoObject,
  type Rect,
} from "@embedpdf/models";
import type {
  AnnotationCapability,
  AnnotationEvent,
} from "@embedpdf/plugin-annotation";
import type { ScrollCapability } from "@embedpdf/plugin-scroll";
import type { SelectionCapability } from "@embedpdf/plugin-selection";

import type {
  DocumentStatementDetailRead,
  ResolvedSelectionResponse,
} from "../src/lib/api-client/types.gen";
import { API_ORIGIN, corsHeaders, fulfillJson } from "./fixtures/api-core";
import { samplePdfBuffer } from "./fixtures/api-factories";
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
  segmentRect: Rect;
};

type ViewerInteractionProbe = {
  annotationMutationTypes: AnnotationMutationType[];
  computedCursor: string | null;
  hasPendingAnnotationChanges: boolean;
  hasTextSelection: boolean;
  ordinaryHighlights: HighlightProbe[];
  pageScale: number;
  selectedAnnotationCount: number;
  selectedAnnotationIdHistory: string[][];
  selectedAnnotationIds: string[];
  textSelectionRectCount: number;
  transient: HighlightProbe | null;
};

type AnnotationLifecycleProbeRecord = {
  documentId: string;
  mutationTypes: AnnotationMutationType[];
  selectedAnnotationIdHistory: string[][];
  unsubscribe: () => void;
};

type EmbedPdfViewerElement = HTMLElement & {
  annotationLifecycleProbe?: AnnotationLifecycleProbeRecord;
  registry: Promise<{
    getPlugin: (
      name: string,
    ) => { provides?: () => unknown } | null | undefined;
  }>;
};

async function viewerInteractionProbe(
  page: Page,
  installLifecycleProbe = false,
): Promise<ViewerInteractionProbe> {
  return page.locator("embedpdf-container").evaluate(
    async (container, options) => {
      const { highlightSubtype, installLifecycleProbe } = options;
      const viewer = container as EmbedPdfViewerElement;
      const registry = await viewer.registry;
      const manager = registry.getPlugin("document-manager")?.provides?.() as
        | { getActiveDocumentId: () => string | null }
        | undefined;
      const documentId = manager?.getActiveDocumentId();
      const annotationCapability = registry
        .getPlugin("annotation")
        ?.provides?.() as AnnotationCapability | undefined;
      const scrollCapability = registry.getPlugin("scroll")?.provides?.() as
        | ScrollCapability
        | undefined;
      const selectionCapability = registry
        .getPlugin("selection")
        ?.provides?.() as SelectionCapability | undefined;
      const root = container.shadowRoot;
      if (
        !documentId ||
        !annotationCapability ||
        !scrollCapability ||
        !selectionCapability ||
        !root
      ) {
        throw new Error("Required EmbedPDF capabilities are unavailable.");
      }

      const annotationScope = annotationCapability.forDocument(documentId);
      if (installLifecycleProbe) {
        viewer.annotationLifecycleProbe?.unsubscribe();
        const record: AnnotationLifecycleProbeRecord = {
          documentId,
          mutationTypes: [],
          selectedAnnotationIdHistory: [
            [...annotationScope.getState().selectedUids],
          ],
          unsubscribe: () => undefined,
        };
        const unsubscribeFromAnnotationEvents =
          annotationScope.onAnnotationEvent((event) => {
            if (
              event.type === "create" ||
              event.type === "update" ||
              event.type === "delete"
            ) {
              record.mutationTypes.push(event.type);
            }
          });
        const unsubscribeFromState = annotationScope.onStateChange((state) => {
          record.selectedAnnotationIdHistory.push([...state.selectedUids]);
        });
        record.unsubscribe = () => {
          unsubscribeFromAnnotationEvents();
          unsubscribeFromState();
        };
        viewer.annotationLifecycleProbe = record;
      }

      const lifecycleRecord = viewer.annotationLifecycleProbe;
      if (!lifecycleRecord || lifecycleRecord.documentId !== documentId) {
        throw new Error(
          "Annotation lifecycle probe is not installed for this document.",
        );
      }

      const annotations = annotationScope.getAnnotations();
      const transient = annotations.find(
        ({ object }) =>
          object.custom?.source === "math-reader-highlight" &&
          object.custom?.transient === true,
      );
      const ordinaryHighlights = annotations.filter(
        ({ object }) =>
          object.type === highlightSubtype &&
          !(
            object.custom?.source === "math-reader-highlight" &&
            object.custom?.transient === true
          ),
      );
      const resolvedPages = scrollCapability
        .forDocument(documentId)
        .getSpreadPagesWithRotatedSize()
        .flat();
      const referencePageIndex =
        transient?.object.pageIndex ??
        ordinaryHighlights[0]?.object.pageIndex ??
        resolvedPages[0]?.index;
      const resolvedPage = resolvedPages.find(
        (candidate) => candidate.index === referencePageIndex,
      );
      if (!resolvedPage) {
        throw new Error("Resolved EmbedPDF page geometry is unavailable.");
      }

      const pageSize = resolvedPage.rotatedSize;
      const expectedRatio = pageSize.width / pageSize.height;
      const visibleArea = (element: Element) => {
        const rect = element.getBoundingClientRect();
        const visibleWidth = Math.max(
          0,
          Math.min(rect.right, window.innerWidth) - Math.max(rect.left, 0),
        );
        const visibleHeight = Math.max(
          0,
          Math.min(rect.bottom, window.innerHeight) - Math.max(rect.top, 0),
        );
        return visibleWidth * visibleHeight;
      };
      const pageElement = [...root.querySelectorAll("*")]
        .filter((candidate) => {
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
        })
        .sort((left, right) => visibleArea(right) - visibleArea(left))[0];
      if (!pageElement) {
        throw new Error("Visible EmbedPDF page bounds were not found.");
      }

      const pageBounds = pageElement.getBoundingClientRect();
      const scale = pageBounds.width / pageSize.width;
      const browserPointFor = (point: { x: number; y: number }) => ({
        x: pageBounds.x + point.x * scale,
        y: pageBounds.y + point.y * scale,
      });
      const probeFor = ({ object }: (typeof annotations)[number]) => {
        const highlight = object as PdfHighlightAnnoObject;
        if (
          object.type !== highlightSubtype ||
          !Array.isArray(highlight.segmentRects) ||
          !highlight.segmentRects[0]
        ) {
          throw new Error("Expected a highlight with segment geometry.");
        }
        const segmentRect = highlight.segmentRects[0];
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
          segmentRect,
        };
      };
      const transientProbe = transient ? probeFor(transient) : null;
      const cursorTarget = transientProbe
        ? root.elementFromPoint(
            transientProbe.browserPoint.x,
            transientProbe.browserPoint.y,
          )
        : null;
      const selectionScope = selectionCapability.forDocument(documentId);
      const selectionState = selectionScope.getState();
      const selectedAnnotationIds = annotationScope.getSelectedAnnotationIds();

      return {
        annotationMutationTypes: [...lifecycleRecord.mutationTypes],
        computedCursor: cursorTarget
          ? getComputedStyle(cursorTarget).cursor
          : null,
        hasPendingAnnotationChanges:
          annotationScope.getState().hasPendingChanges,
        hasTextSelection: selectionState.selection !== null,
        ordinaryHighlights: ordinaryHighlights.map(probeFor),
        pageScale: scale,
        selectedAnnotationCount:
          annotationScope.getSelectedAnnotations().length,
        selectedAnnotationIdHistory:
          lifecycleRecord.selectedAnnotationIdHistory.map(
            (selectedAnnotationIds) => [...selectedAnnotationIds],
          ),
        selectedAnnotationIds,
        textSelectionRectCount: Object.values(selectionState.rects).reduce(
          (count, rects) => count + rects.length,
          0,
        ),
        transient: transientProbe,
      };
    },
    {
      highlightSubtype: PdfAnnotationSubtype.HIGHLIGHT,
      installLifecycleProbe,
    },
  );
}

async function selectedTextAfterDrag(page: Page): Promise<string[]> {
  return page.locator("embedpdf-container").evaluate(async (container) => {
    const viewer = container as EmbedPdfViewerElement;
    const registry = await viewer.registry;
    const manager = registry.getPlugin("document-manager")?.provides?.() as
      | { getActiveDocumentId: () => string | null }
      | undefined;
    const documentId = manager?.getActiveDocumentId();
    const selectionCapability = registry
      .getPlugin("selection")
      ?.provides?.() as SelectionCapability | undefined;
    if (!documentId || !selectionCapability) {
      throw new Error("Required EmbedPDF selection capability is unavailable.");
    }

    const selectionScope = selectionCapability.forDocument(documentId);
    if (selectionScope.getState().selection === null) {
      throw new Error(
        "Selected text was requested before a selection existed.",
      );
    }
    return selectionScope.getSelectedText().toPromise();
  });
}

async function setupInteractionMocks(page: Page) {
  await setupSidebarWorkflowMocks(page);

  const pdfUrl = `${API_ORIGIN}/api/v1/documents/${DOC_INDEXED_ID}/pdf`;
  await page.route(pdfUrl, async (route) => {
    await route.fulfill({
      body: samplePdfBuffer(),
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
    system_number: null,
    used_by: [],
  };
  await page.route(statementUrl, async (route) => {
    await fulfillJson(route, statement);
  });

  const selectionUrl = `${API_ORIGIN}/api/v1/documents/${DOC_INDEXED_ID}/selection/resolve`;
  const resolvedSelection: ResolvedSelectionResponse = {
    document_id: DOC_INDEXED_ID,
    line_regions: [],
    matched_blocks_by_page: [],
    matched_page_indices: [0],
    raw_pdf_text: SELECTABLE_TEXT,
    resolution_method: "raw_pdf_text",
    selection_expansion: null,
    sentence_indices: [],
    source_offsets: { end: SELECTABLE_TEXT.length, start: 0 },
    text: SELECTABLE_TEXT,
    text_match_score: 1,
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
  await page.getByText("First thread preview").click();
  await page.getByRole("button", { name: "Documents" }).click();
  const documentCard = page
    .getByText("Indexed Paper", { exact: true })
    .locator("xpath=ancestor::div[contains(@class, 'rounded-2xl')][1]");
  await documentCard.getByRole("button", { name: "Open" }).click();
  await expect(
    documentCard.getByRole("button", { name: "Active" }),
  ).toBeVisible({ timeout: 15_000 });

  const citationButton = page
    .getByRole("button", { name: "Indexed Paper: Lemma 1" })
    .last();
  await citationButton.click();
  await page.waitForFunction(
    (documentId) =>
      window.__mathReaderLastHighlight?.documentId === documentId &&
      window.__mathReaderLastHighlight.refCount > 0,
    DOC_INDEXED_ID,
  );
  await expect(
    page.locator("embedpdf-container [data-no-interaction]").first(),
  ).toBeAttached({ timeout: 10_000 });

  const initial = await viewerInteractionProbe(page, true);
  expect(initial.pageScale).toBeGreaterThan(0);
  expect(initial.transient).not.toBeNull();
  const transient = initial.transient;
  if (!transient) throw new Error("Transient highlight was not created.");
  expect(transient.flags).toContain("locked");
  expect(initial.computedCursor).not.toBeNull();
  expect(initial.computedCursor).not.toBe("pointer");
  expect(initial.annotationMutationTypes).toEqual([]);
  expect(initial.selectedAnnotationIdHistory[0]).toEqual([]);
  expect(
    initial.selectedAnnotationIdHistory.every(
      (selectedAnnotationIds) => selectedAnnotationIds.length === 0,
    ),
  ).toBe(true);
  expect(initial.selectedAnnotationCount).toBe(0);
  expect(initial.selectedAnnotationIds).not.toContain(transient.id);

  await page.mouse.move(transient.browserPoint.x, transient.browserPoint.y);
  await page.mouse.down();
  try {
    const whilePointerDown = await viewerInteractionProbe(page);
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

  const afterCompletedClick = await viewerInteractionProbe(page);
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
    initial.hasPendingAnnotationChanges,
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
    .poll(async () => (await viewerInteractionProbe(page)).hasTextSelection)
    .toBe(true);
  expect((await selectedTextAfterDrag(page)).join(" ")).toContain("PDF text");

  await page.waitForTimeout(1_100);
  expect(mocks.annotatedPdfUploads()).toBe(0);

  await page.getByRole("button", { name: "Highlight", exact: true }).click();
  await expect
    .poll(async () => (await viewerInteractionProbe(page)).ordinaryHighlights)
    .toHaveLength(1);
  await expect
    .poll(() => mocks.annotatedPdfUploads(), { timeout: 10_000 })
    .toBeGreaterThan(0);
  const uploadsAfterCreate = mocks.annotatedPdfUploads();

  const withOrdinaryHighlight = await viewerInteractionProbe(page);
  const ordinary = withOrdinaryHighlight.ordinaryHighlights[0];
  if (!ordinary) throw new Error("Ordinary highlight was not created.");
  await page.mouse.click(ordinary.browserPoint.x, ordinary.browserPoint.y);
  await expect
    .poll(
      async () => (await viewerInteractionProbe(page)).selectedAnnotationIds,
    )
    .toContain(ordinary.id);

  const deleteAnnotation = page.getByRole("button", {
    name: /delete (?:selected )?annotation/i,
  });
  await expect(deleteAnnotation).toBeVisible();
  await deleteAnnotation.click();
  await expect
    .poll(async () => (await viewerInteractionProbe(page)).ordinaryHighlights)
    .toHaveLength(0);
  await expect
    .poll(() => mocks.annotatedPdfUploads(), { timeout: 10_000 })
    .toBeGreaterThan(uploadsAfterCreate);
});

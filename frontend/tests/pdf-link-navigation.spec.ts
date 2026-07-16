import { expect, test, type Page } from "@playwright/test";
import type {
  AnnotationCapability,
  AnnotationEvent,
} from "@embedpdf/plugin-annotation";

import { API_ORIGIN, corsHeaders } from "./fixtures/api-core";
import { linkNavigationPdfBuffer } from "./fixtures/api-factories";
import {
  DOC_ALPHA_FIRST_ID,
  PROJECT_ALPHA_ID,
  readProbeState,
  setupWorkspacePersistenceMocks,
} from "./fixtures/workspace-persistence";

const PDF_WIDTH = 612;
const PDF_HEIGHT = 792;
const LINK_CENTER = { x: 180, y: 117 };
const COMMENT_POINT = { x: 360, y: 650 };

type AnnotationMutationType = Extract<
  AnnotationEvent,
  { type: "create" | "delete" | "update" }
>["type"];

type AnnotationProbeSnapshot = {
  activeToolId: string | null;
  hasPendingChanges: boolean;
  mutationTypes: AnnotationMutationType[];
  selectedAnnotationCount: number;
  selectedAnnotationIdHistory: string[][];
  selectedAnnotationIds: string[];
};

type AnnotationProbeRecord = {
  documentId: string;
  mutationTypes: AnnotationMutationType[];
  selectedAnnotationIdHistory: string[][];
  unsubscribe: () => void;
};

type EmbedPdfViewerElement = HTMLElement & {
  annotationProbe?: AnnotationProbeRecord;
  registry: Promise<{
    getPlugin: (
      name: string,
    ) => { provides?: () => unknown } | null | undefined;
  }>;
};

async function firstVisiblePdfPageBounds(page: Page) {
  return page.locator("embedpdf-container *").evaluateAll(
    (elements, pageSize) => {
      const expectedRatio = pageSize.width / pageSize.height;
      const pageElements = elements.filter((candidate) => {
        const rect = candidate.getBoundingClientRect();
        return (
          rect.width > 300 &&
          rect.height > 400 &&
          rect.bottom > 0 &&
          rect.top < window.innerHeight &&
          Math.abs(rect.width / rect.height - expectedRatio) < 0.02
        );
      });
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
      const pageElement = pageElements.sort(
        (left, right) => visibleArea(right) - visibleArea(left),
      )[0];
      if (!pageElement) {
        throw new Error("Visible PDF page bounds were not found.");
      }

      const rect = pageElement.getBoundingClientRect();
      return { height: rect.height, width: rect.width, x: rect.x, y: rect.y };
    },
    { height: PDF_HEIGHT, width: PDF_WIDTH },
  );
}

async function clickPdfPoint(
  page: Page,
  point: { x: number; y: number },
): Promise<void> {
  const bounds = await firstVisiblePdfPageBounds(page);
  await page.mouse.click(
    bounds.x + (point.x / PDF_WIDTH) * bounds.width,
    bounds.y + (point.y / PDF_HEIGHT) * bounds.height,
  );
}

async function annotationProbe(
  page: Page,
  install = false,
): Promise<AnnotationProbeSnapshot> {
  return page
    .locator("embedpdf-container")
    .evaluate(async (container, installProbe) => {
      const viewer = container as EmbedPdfViewerElement;
      const registry = await viewer.registry;
      const manager = registry.getPlugin("document-manager")?.provides?.() as
        | { getActiveDocumentId: () => string | null }
        | undefined;
      const documentId = manager?.getActiveDocumentId();
      const annotations = registry.getPlugin("annotation")?.provides?.() as
        | AnnotationCapability
        | undefined;
      if (!documentId || !annotations) {
        throw new Error("Annotation capability is unavailable.");
      }

      const scope = annotations.forDocument(documentId);
      if (installProbe) {
        viewer.annotationProbe?.unsubscribe();
        const record: AnnotationProbeRecord = {
          documentId,
          mutationTypes: [],
          selectedAnnotationIdHistory: [[...scope.getState().selectedUids]],
          unsubscribe: () => undefined,
        };
        const unsubscribeFromAnnotationEvents = scope.onAnnotationEvent(
          (event) => {
            if (
              event.type === "create" ||
              event.type === "update" ||
              event.type === "delete"
            ) {
              record.mutationTypes.push(event.type);
            }
          },
        );
        const unsubscribeFromState = scope.onStateChange((state) => {
          record.selectedAnnotationIdHistory.push([...state.selectedUids]);
        });
        record.unsubscribe = () => {
          unsubscribeFromAnnotationEvents();
          unsubscribeFromState();
        };
        viewer.annotationProbe = record;
      }

      const record = viewer.annotationProbe;
      if (!record || record.documentId !== documentId) {
        throw new Error("Annotation probe is not installed for this document.");
      }

      return {
        activeToolId: scope.getActiveTool()?.id ?? null,
        hasPendingChanges: scope.getState().hasPendingChanges,
        mutationTypes: [...record.mutationTypes],
        selectedAnnotationCount: scope.getSelectedAnnotations().length,
        selectedAnnotationIdHistory: record.selectedAnnotationIdHistory.map(
          (selectedAnnotationIds) => [...selectedAnnotationIds],
        ),
        selectedAnnotationIds: [...scope.getSelectedAnnotationIds()],
      };
    }, install);
}

test("existing PDF links navigate in one click without becoming editable", async ({
  page,
}) => {
  await setupWorkspacePersistenceMocks(page);

  const documentPdfUrl = `${API_ORIGIN}/api/v1/documents/${DOC_ALPHA_FIRST_ID}/pdf`;
  const annotatedPdfUrl = `${documentPdfUrl}/annotated`;
  let annotatedPdfUploads = 0;
  await page.route(documentPdfUrl, async (route) => {
    await route.fulfill({
      body: linkNavigationPdfBuffer(),
      headers: { ...corsHeaders, "content-type": "application/pdf" },
      status: 200,
    });
  });
  await page.route(annotatedPdfUrl, async (route) => {
    if (route.request().method() === "PUT") annotatedPdfUploads += 1;
    await route.fulfill({
      body: JSON.stringify({
        annotation_revision: annotatedPdfUploads,
        document_id: DOC_ALPHA_FIRST_ID,
        has_annotated_pdf: true,
      }),
      headers: { ...corsHeaders, "content-type": "application/json" },
      status: 200,
    });
  });

  await page.goto(
    `/?projectId=${PROJECT_ALPHA_ID}&documentIds=${DOC_ALPHA_FIRST_ID}`,
  );
  await expect
    .poll(() => readProbeState(page), { timeout: 20_000 })
    .toMatchObject({
      activeDocumentId: DOC_ALPHA_FIRST_ID,
      currentPages: { [DOC_ALPHA_FIRST_ID]: 1 },
    });

  await expect(
    page.locator("embedpdf-container [data-no-interaction]").first(),
  ).toBeAttached({ timeout: 10_000 });
  const installedLinkProbe = await annotationProbe(page, true);
  expect(installedLinkProbe.selectedAnnotationIdHistory[0]).toEqual([]);
  expect(
    installedLinkProbe.selectedAnnotationIdHistory.every(
      (selectedAnnotationIds) => selectedAnnotationIds.length === 0,
    ),
  ).toBe(true);
  expect(installedLinkProbe.selectedAnnotationIds).toEqual([]);

  await clickPdfPoint(page, LINK_CENTER);

  await expect
    .poll(
      async () => (await readProbeState(page)).currentPages[DOC_ALPHA_FIRST_ID],
      { timeout: 10_000 },
    )
    .toBe(2);
  await expect(page.getByRole("button", { name: "Go to Link" })).toHaveCount(0);
  await expect(
    page.getByRole("button", { name: /delete (?:selected )?annotation/i }),
  ).toHaveCount(0);
  const linkSnapshot = await annotationProbe(page);
  expect(linkSnapshot.mutationTypes).toEqual([]);
  expect(linkSnapshot.hasPendingChanges).toBe(false);
  expect(linkSnapshot.selectedAnnotationCount).toBe(0);
  expect(linkSnapshot.selectedAnnotationIds).toEqual([]);
  expect(
    linkSnapshot.selectedAnnotationIdHistory.every(
      (selectedAnnotationIds) => selectedAnnotationIds.length === 0,
    ),
  ).toBe(true);
  expect(annotatedPdfUploads).toBe(0);

  await page.getByRole("button", { name: "View", exact: true }).click();
  await page.getByRole("menuitem", { name: "Annotate", exact: true }).click();
  await page.getByRole("button", { name: "More Tools", exact: true }).click();
  await expect(
    page.getByRole("menuitem", { name: /^(add link|link)$/i }),
  ).toHaveCount(0);
  await page.getByRole("menuitem", { name: "Comment", exact: true }).click();
  await expect
    .poll(async () => (await annotationProbe(page)).activeToolId)
    .toBe("textComment");
  await page.keyboard.press("Escape");
  await expect(
    page.getByRole("menuitem", { name: "Comment", exact: true }),
  ).toHaveCount(0);

  await clickPdfPoint(page, COMMENT_POINT);

  await expect
    .poll(async () => (await annotationProbe(page)).selectedAnnotationCount)
    .toBe(1);
  const deleteAnnotation = page.getByRole("button", {
    name: /delete (?:selected )?annotation/i,
  });
  await expect(deleteAnnotation).toBeVisible();
  await expect(
    page.getByRole("button", { name: /^(add link|link)$/i }),
  ).toHaveCount(0);
  await deleteAnnotation.click();
  await expect
    .poll(async () => (await annotationProbe(page)).selectedAnnotationCount)
    .toBe(0);
  await expect
    .poll(async () => (await annotationProbe(page)).mutationTypes)
    .toEqual(expect.arrayContaining(["create", "delete"]));
  await expect
    .poll(() => annotatedPdfUploads, { timeout: 10_000 })
    .toBeGreaterThan(0);
});

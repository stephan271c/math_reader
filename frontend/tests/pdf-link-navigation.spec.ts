import { expect, test, type Page } from "@playwright/test";
import { PdfAnnotationSubtype } from "@embedpdf/models";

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

async function selectedAnnotationCount(page: Page): Promise<number> {
  return page.locator("embedpdf-container").evaluate(async (container) => {
    const viewer = container as HTMLElement & {
      registry: Promise<{
        getPlugin: (name: string) => {
          provides?: () => {
            forDocument: (documentId: string) => {
              getSelectedAnnotations: () => unknown[];
            };
            getActiveDocumentId?: () => string | null;
          };
        } | null;
      }>;
    };
    const registry = await viewer.registry;
    const manager = registry.getPlugin("document-manager")?.provides?.() as
      | { getActiveDocumentId: () => string | null }
      | undefined;
    const documentId = manager?.getActiveDocumentId();
    const annotations = registry.getPlugin("annotation")?.provides?.();
    if (!documentId || !annotations) return -1;
    return annotations.forDocument(documentId).getSelectedAnnotations().length;
  });
}

async function activeAnnotationToolId(page: Page): Promise<string | null> {
  return page.locator("embedpdf-container").evaluate(async (container) => {
    const viewer = container as HTMLElement & {
      registry: Promise<{
        getPlugin: (name: string) => {
          provides?: () => {
            forDocument: (documentId: string) => {
              getActiveTool: () => { id: string } | null;
            };
          };
        } | null;
      }>;
    };
    const registry = await viewer.registry;
    const manager = registry.getPlugin("document-manager")?.provides?.() as
      | { getActiveDocumentId: () => string | null }
      | undefined;
    const documentId = manager?.getActiveDocumentId();
    const annotations = registry.getPlugin("annotation")?.provides?.();
    if (!documentId || !annotations) return null;
    return annotations.forDocument(documentId).getActiveTool()?.id ?? null;
  });
}

async function createAndSelectTextComment(page: Page): Promise<void> {
  await page
    .locator("embedpdf-container")
    .evaluate(async (container, annotationType) => {
      const viewer = container as HTMLElement & {
        registry: Promise<{
          getPlugin: (name: string) => {
            provides?: () => {
              forDocument: (documentId: string) => {
                createAnnotation: (
                  pageIndex: number,
                  annotation: unknown,
                ) => void;
                selectAnnotation: (
                  pageIndex: number,
                  annotationId: string,
                ) => void;
              };
            };
          } | null;
        }>;
      };
      const registry = await viewer.registry;
      const manager = registry.getPlugin("document-manager")?.provides?.() as
        | { getActiveDocumentId: () => string | null }
        | undefined;
      const documentId = manager?.getActiveDocumentId();
      const annotations = registry.getPlugin("annotation")?.provides?.();
      if (!documentId || !annotations) {
        throw new Error("Annotation capability is unavailable.");
      }

      const scope = annotations.forDocument(documentId);
      scope.createAnnotation(1, {
        author: "Math Reader",
        contents: "Editable ordinary comment",
        id: "ordinary-comment",
        opacity: 1,
        pageIndex: 1,
        rect: {
          origin: { x: 250, y: 300 },
          size: { height: 24, width: 24 },
        },
        strokeColor: "#FFCD45",
        type: annotationType,
      });
      scope.selectAnnotation(1, "ordinary-comment");
    }, PdfAnnotationSubtype.TEXT);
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

  const bounds = await firstVisiblePdfPageBounds(page);
  await page.mouse.click(
    bounds.x + (LINK_CENTER.x / PDF_WIDTH) * bounds.width,
    bounds.y + (LINK_CENTER.y / PDF_HEIGHT) * bounds.height,
  );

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
  await expect.poll(() => selectedAnnotationCount(page)).toBe(0);

  await page.waitForTimeout(1_100);
  expect(annotatedPdfUploads).toBe(0);

  await page.getByRole("button", { name: "View", exact: true }).click();
  await page.getByRole("menuitem", { name: "Annotate", exact: true }).click();
  await page.getByRole("button", { name: "More Tools", exact: true }).click();
  await page.getByRole("menuitem", { name: "Comment", exact: true }).click();
  await expect.poll(() => activeAnnotationToolId(page)).toBe("textComment");
  await createAndSelectTextComment(page);

  await expect.poll(() => selectedAnnotationCount(page)).toBe(1);
  const deleteAnnotation = page.getByRole("button", {
    name: /delete (?:selected )?annotation/i,
  });
  await expect(deleteAnnotation).toBeVisible();
  await expect(
    page.getByRole("button", { name: /^(add link|link)$/i }),
  ).toHaveCount(0);
  await deleteAnnotation.click();
  await expect.poll(() => selectedAnnotationCount(page)).toBe(0);
  await expect
    .poll(() => annotatedPdfUploads, { timeout: 10_000 })
    .toBeGreaterThan(0);
});

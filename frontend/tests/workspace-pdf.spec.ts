import { expect, test } from "./fixtures/test";

import { API_ORIGIN, corsHeaders, errorResponse } from "./fixtures/api-core";
import { expectProjectDocumentActive } from "./fixtures/project-document-navigation";

import { selectThreadViaProject } from "./fixtures/workspace-persistence/chat";
import { readProbeState } from "./fixtures/workspace-persistence/pdf-workspace";
import {
  DOC_ALPHA_FIRST_ID,
  DOC_ALPHA_SECOND_ID,
  DOC_ALPHA_THIRD_ID,
  openProjectDocumentsView,
  PROJECT_ALPHA_ID,
  setupWorkspacePersistenceMocks,
} from "./fixtures/workspace-persistence/projects-documents";
import {
  advanceActiveDocumentToPageTwo,
  expectOpenDocumentSet,
  gotoAlphaProjectWithOpenDocuments,
  projectDocumentCard,
  projectRoute,
} from "./workspace-workflows-test-support";

test.describe("PDF hydration failure", () => {
  test.use({
    expectedBrowserErrors: {
      entries: [
        "Failed to load resource: the server responded with a status of 503",
        "Failed to fetch PDF",
        "Failed to hydrate PDF workspace",
        "Failed to load resource: the server responded with a status of 503",
        "Failed to fetch PDF",
        "Failed to hydrate PDF workspace",
      ],
    },
  });

  test("stays above and isolates the embedded viewer", async ({ page }) => {
    await setupWorkspacePersistenceMocks(page);
    let pdfAttempts = 0;
    await page.route(
      `${API_ORIGIN}/api/v1/documents/${DOC_ALPHA_FIRST_ID}/pdf`,
      async (route) => {
        pdfAttempts += 1;
        await route.fulfill({
          body: JSON.stringify(
            errorResponse("pdf_unavailable", "PDF temporarily unavailable."),
          ),
          headers: {
            ...corsHeaders,
            "content-type": "application/json",
          },
          status: 503,
        });
      },
    );

    await page.goto(projectRoute(PROJECT_ALPHA_ID, [DOC_ALPHA_FIRST_ID]));

    const alert = page.getByRole("alert", {
      name: "Failed to load PDF workspace",
    });
    const retry = page.getByRole("button", { name: "Retry" });
    const viewerLayer = page.getByTestId("pdf-viewer-interaction-layer");
    const recoverySurface = alert.locator("xpath=../..");

    await expect(alert).toBeVisible();
    await expect(retry).toBeFocused();
    await expect(viewerLayer).toHaveAttribute("inert", "");
    await expect(viewerLayer).toHaveAttribute("aria-hidden", "true");
    await expect(page.getByText("Open a paper to start reading")).toHaveCount(
      0,
    );
    expect(
      await viewerLayer.evaluate((element) => (element as HTMLElement).inert),
    ).toBe(true);
    expect(
      await viewerLayer.evaluate(
        (element) => getComputedStyle(element).pointerEvents,
      ),
    ).toBe("none");
    expect(
      await recoverySurface.evaluate((surface) => {
        const rect = surface.getBoundingClientRect();
        const paintedElement = document.elementFromPoint(
          rect.left + rect.width / 2,
          rect.top + rect.height / 2,
        );
        return paintedElement !== null && surface.contains(paintedElement);
      }),
    ).toBe(true);

    const viewerFocusable = viewerLayer.locator("button, [tabindex]").first();
    await expect(viewerFocusable).toBeAttached();
    expect(
      await viewerFocusable.evaluate((element) => {
        (element as HTMLElement).focus();
        const root = element.getRootNode();
        return (
          document.activeElement === element ||
          (root instanceof ShadowRoot && root.activeElement === element)
        );
      }),
    ).toBe(false);

    await retry.evaluate((button) => {
      (button as HTMLElement).click();
      (button as HTMLElement).click();
    });
    await expect.poll(() => pdfAttempts).toBe(2);
    await expect(alert).toBeVisible();
    await expect(
      page.getByRole("alert", { name: "Failed to load PDF workspace" }),
    ).toHaveCount(1);
  });
});

test("saved thread resume unions same-project PDFs and restores saved focus", async ({
  page,
}) => {
  const log = await setupWorkspacePersistenceMocks(page);

  await gotoAlphaProjectWithOpenDocuments(page, [DOC_ALPHA_FIRST_ID]);
  await selectThreadViaProject(
    page,
    "Alpha Persisted Project",
    "Saved Alpha Workspace",
  );

  await expectOpenDocumentSet(page, [
    DOC_ALPHA_FIRST_ID,
    DOC_ALPHA_SECOND_ID,
    DOC_ALPHA_THIRD_ID,
  ]);
  await expect
    .poll(() => readProbeState(page), { timeout: 20000 })
    .toMatchObject({
      projectId: PROJECT_ALPHA_ID,
      activeDocumentId: DOC_ALPHA_THIRD_ID,
      currentPages: { [DOC_ALPHA_THIRD_ID]: 2 },
    });
  expect(log.unhandledRequests).toEqual([]);
});

test("empty thread resume preserves focus and permits later PDF opens", async ({
  page,
}) => {
  const log = await setupWorkspacePersistenceMocks(page);

  await gotoAlphaProjectWithOpenDocuments(page, [DOC_ALPHA_FIRST_ID]);
  await advanceActiveDocumentToPageTwo(page, DOC_ALPHA_FIRST_ID);

  await selectThreadViaProject(
    page,
    "Alpha Persisted Project",
    "Empty Alpha Workspace",
  );

  await expect
    .poll(() => readProbeState(page), { timeout: 20000 })
    .toMatchObject({
      projectId: PROJECT_ALPHA_ID,
      openDocumentIds: [DOC_ALPHA_FIRST_ID],
      activeDocumentId: DOC_ALPHA_FIRST_ID,
      currentPages: { [DOC_ALPHA_FIRST_ID]: 2 },
    });

  await openProjectDocumentsView(page, "Alpha Persisted Project");
  const secondCard = projectDocumentCard(page, "Alpha Second Paper");
  await secondCard
    .getByRole("button", {
      exact: true,
      name: "Open Alpha Second Paper",
    })
    .click();
  await expectProjectDocumentActive(
    page,
    DOC_ALPHA_SECOND_ID,
    "Alpha Second Paper",
  );
  await expectOpenDocumentSet(page, [DOC_ALPHA_FIRST_ID, DOC_ALPHA_SECOND_ID]);

  // Hydration is event-owned. Once the explicit open is reflected in both the
  // viewer probe and selected-document set, no timer remains to remove it.
  await expect
    .poll(() => readProbeState(page), { timeout: 20000 })
    .toMatchObject({
      projectId: PROJECT_ALPHA_ID,
      activeDocumentId: DOC_ALPHA_SECOND_ID,
      currentPages: {
        [DOC_ALPHA_FIRST_ID]: 2,
        [DOC_ALPHA_SECOND_ID]: 1,
      },
    });
  await expectOpenDocumentSet(page, [DOC_ALPHA_FIRST_ID, DOC_ALPHA_SECOND_ID]);
  expect(log.unhandledRequests).toEqual([]);
});

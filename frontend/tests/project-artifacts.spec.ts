import { expect, test, type Locator } from "./fixtures/test";
import { API_ORIGIN, fulfillJson } from "./fixtures/api-core";
import {
  DOC_ALPHA_FIRST_ID,
  PROJECT_ALPHA_ID,
  openProjectDocumentsView,
  openSelectedProjectDetail,
  setupWorkspacePersistenceMocks,
} from "./fixtures/workspace-persistence/projects-documents";
import {
  readProbeState,
  reportDocumentPage,
} from "./fixtures/workspace-persistence/pdf-workspace";
import { selectThreadViaProject } from "./fixtures/workspace-persistence/chat";
import { readTransientHighlightCount } from "./fixtures/pdf-selection-interaction";

const date = "2026-09-11T12:00:00Z";
const artifacts = Array.from({ length: 45 }, (_, index) => ({
  id: `aaaaaaaa-aaaa-4aaa-8aaa-${String(index).padStart(12, "0")}`,
  project_id: PROJECT_ALPHA_ID,
  filename: `notes-${index + 1}.md`,
  title: `Reading notes ${index + 1}`,
  created_at: date,
  updated_at: date,
}));
const documents = Array.from({ length: 65 }, (_, index) => ({
  id:
    index === 0
      ? DOC_ALPHA_FIRST_ID
      : `bbbbbbbb-bbbb-4bbb-8bbb-${String(index).padStart(12, "0")}`,
  title: `Paper ${index + 1}`,
  processing_status: {
    completed: 0,
    failure: null,
    phase: "ready",
    total: null,
  },
}));

async function scrollToEnd(locator: Locator) {
  await locator.evaluate((element) => {
    element.scrollTop = element.scrollHeight;
  });
}

test("a saved chat artifact refreshes Documents and opens its current Markdown without reloading", async ({
  page,
}) => {
  const artifact = artifacts[0]!;
  const log = await setupWorkspacePersistenceMocks(page, {
    savedArtifactResult: {
      id: "saved-artifact-1",
      type: "data-saved-artifact-result",
      data: {
        toolCallId: "write-1",
        project_id: PROJECT_ALPHA_ID,
        artifact_id: artifact.id,
        filename: artifact.filename,
        title: artifact.title,
        updated_at: artifact.updated_at,
      },
    },
  });
  let listRequests = 0;
  await page.route(
    `${API_ORIGIN}/api/v1/projects/${PROJECT_ALPHA_ID}/artifacts**`,
    async (route) => {
      const url = new URL(route.request().url());
      if (url.pathname.endsWith(`/${artifact.id}`)) {
        await fulfillJson(route, {
          ...artifact,
          content:
            "# Notes from the agent\n\nThese notes were saved during chat.",
          citation_parts: [],
        });
        return;
      }
      listRequests++;
      await fulfillJson(route, {
        items: log.startBodies.length ? [artifact] : [],
        next_cursor: null,
      });
    },
  );
  await page.goto(`/?projectId=${PROJECT_ALPHA_ID}`);
  await selectThreadViaProject(
    page,
    "Alpha Persisted Project",
    "Empty Alpha Workspace",
  );
  await openProjectDocumentsView(page, "Alpha Persisted Project");
  await expect(
    page.getByText("No artifacts in this project yet."),
  ).toBeVisible();
  await page
    .getByPlaceholder("Ask about the open PDFs...")
    .fill("Save reading notes");
  await page.getByRole("button", { name: "Send", exact: true }).click();
  const savedResult = page.getByRole("button", {
    name: `Open saved artifact: ${artifact.title}`,
    exact: true,
  });
  await expect(savedResult).toBeVisible();
  await expect(
    page
      .getByTestId("project-artifacts-scroll")
      .getByRole("button", { name: `Open ${artifact.title}`, exact: true }),
  ).toBeVisible();
  expect(listRequests).toBeGreaterThan(1);
  await savedResult.click();
  await expect(
    page
      .getByTestId("artifact-viewer")
      .getByRole("heading", { name: "Notes from the agent" }),
  ).toBeVisible();
  expect((await readProbeState(page)).openDocumentIds).toEqual([]);
  const tabs = page.getByRole("navigation", { name: "Open documents" });
  await expect(
    tabs.getByRole("button", { name: artifact.filename, exact: true }),
  ).toHaveAttribute("aria-current", "page");
  await savedResult.click();
  await expect(
    tabs.getByRole("button", { name: artifact.filename, exact: true }),
  ).toHaveCount(1);
  await tabs
    .getByRole("button", { name: `Close ${artifact.filename}` })
    .click();
  await expect(page.getByTestId("artifact-viewer")).toHaveCount(0);
  await expect(
    page.getByRole("heading", { name: "Open a paper to start reading" }),
  ).toBeVisible();
});

test("Markdown and PDF tabs stay open and preserve reading positions when switching", async ({
  page,
}) => {
  const log = await setupWorkspacePersistenceMocks(page);
  const notes = artifacts.slice(0, 2);
  await page.route(
    `${API_ORIGIN}/api/v1/projects/${PROJECT_ALPHA_ID}/artifacts**`,
    async (route) => {
      const url = new URL(route.request().url());
      const artifact = notes.find((note) =>
        url.pathname.endsWith(`/${note.id}`),
      );
      await fulfillJson(
        route,
        artifact
          ? {
              ...artifact,
              content: `# ${artifact.title}\n\n${"A paragraph of reading notes.\n\n".repeat(80)}`,
              citation_parts: [],
            }
          : { items: notes, next_cursor: null },
      );
    },
  );
  await page.goto(`/?projectId=${PROJECT_ALPHA_ID}`);
  await openSelectedProjectDetail(page, "Alpha Persisted Project");
  await openProjectDocumentsView(page, "Alpha Persisted Project");
  const pdfList = page.getByTestId("project-pdfs-scroll");
  const artifactList = page.getByTestId("project-artifacts-scroll");
  const tabs = page.getByRole("navigation", { name: "Open documents" });
  await pdfList
    .getByRole("button", { name: "Open Alpha First Paper", exact: true })
    .click();
  await reportDocumentPage(page, DOC_ALPHA_FIRST_ID, 2);
  const pdfHost = await page
    .getByTestId("embedpdf-viewer-host")
    .elementHandle();
  const pdfRequests = log.documentPdfRequests.length;

  await artifactList
    .getByRole("button", { name: "Open Reading notes 1", exact: true })
    .click();
  const firstNote = page
    .getByTestId("artifact-viewer")
    .filter({ hasText: "Reading notes 1" });
  await expect(
    firstNote.getByRole("heading", { name: "Reading notes 1", level: 1 }),
  ).toBeVisible();
  await expect(
    tabs.getByRole("button", { name: "Alpha First Paper", exact: true }),
  ).toBeVisible();
  await expect(
    tabs.getByRole("button", { name: "notes-1.md", exact: true }),
  ).toHaveAttribute("aria-current", "page");
  await expect(page.getByTestId("embedpdf-viewer-host")).toBeHidden();
  const noteScroll = firstNote.locator(".overflow-y-auto");
  await noteScroll.evaluate((element) => {
    element.scrollTop = 350;
  });
  const scrollTop = await noteScroll.evaluate((element) => element.scrollTop);
  expect(scrollTop).toBeGreaterThan(0);

  await artifactList
    .getByRole("button", { name: "Open Reading notes 2", exact: true })
    .click();
  await expect(
    tabs.getByRole("button", { name: "notes-2.md", exact: true }),
  ).toHaveAttribute("aria-current", "page");
  await expect(firstNote).toBeHidden();
  await tabs
    .getByRole("button", { name: "Alpha First Paper", exact: true })
    .click();
  await expect(
    tabs.getByRole("button", { name: "Alpha First Paper", exact: true }),
  ).toHaveAttribute("aria-current", "page");
  await expect(page.getByTestId("embedpdf-viewer-host")).toBeVisible();
  expect(await pdfHost!.evaluate((element) => element.isConnected)).toBe(true);
  await expect
    .poll(
      async () => (await readProbeState(page)).currentPages[DOC_ALPHA_FIRST_ID],
    )
    .toBe(2);
  expect(log.documentPdfRequests.length).toBe(pdfRequests);

  await tabs.getByRole("button", { name: "notes-1.md", exact: true }).click();
  await expect(firstNote).toBeVisible();
  expect(await noteScroll.evaluate((element) => element.scrollTop)).toBe(
    scrollTop,
  );
  await artifactList
    .getByRole("button", { name: "Open Reading notes 1", exact: true })
    .click();
  await expect(
    tabs.getByRole("button", { name: "notes-1.md", exact: true }),
  ).toHaveCount(1);
  await tabs
    .getByRole("button", { name: "Close notes-2.md", exact: true })
    .click();
  await expect(firstNote).toBeVisible();
  await expect(
    tabs.getByRole("button", { name: "notes-2.md", exact: true }),
  ).toHaveCount(0);
  await artifactList
    .getByRole("button", { name: "Open Reading notes 2", exact: true })
    .click();
  await tabs
    .getByRole("button", { name: "Close notes-2.md", exact: true })
    .click();
  await expect(
    tabs.getByRole("button", { name: "notes-1.md", exact: true }),
  ).toHaveAttribute("aria-current", "page");
  await tabs
    .getByRole("button", { name: "Close notes-1.md", exact: true })
    .click();
  await expect(page.getByTestId("artifact-viewer")).toHaveCount(0);
  await expect(page.getByTestId("embedpdf-viewer-host")).toBeVisible();
  await expect(
    tabs.getByRole("button", { name: "Alpha First Paper", exact: true }),
  ).toHaveAttribute("aria-current", "page");
  expect((await readProbeState(page)).currentPages[DOC_ALPHA_FIRST_ID]).toBe(2);

  await artifactList
    .getByRole("button", { name: "Open Reading notes 1", exact: true })
    .click();
  await tabs
    .getByRole("button", { name: "Alpha First Paper", exact: true })
    .click();
  await tabs
    .getByRole("button", { name: "Close Alpha First Paper", exact: true })
    .click();
  await expect(firstNote).toBeVisible();
  await expect(
    tabs.getByRole("button", { name: "notes-1.md", exact: true }),
  ).toHaveAttribute("aria-current", "page");
  await expect
    .poll(async () => (await readProbeState(page)).openDocumentIds)
    .toEqual([]);
});

for (const height of [760, 400]) {
  test(`PDF and artifact halves scroll and page independently at ${height}px`, async ({
    page,
  }) => {
    await setupWorkspacePersistenceMocks(page);
    const cursors = {
      pdfs: [] as Array<string | null>,
      artifacts: [] as Array<string | null>,
    };
    await page.route(
      `${API_ORIGIN}/api/v1/projects/*/documents?*`,
      async (route) => {
        const url = new URL(route.request().url());
        const cursor = url.searchParams.get("cursor");
        cursors.pdfs.push(cursor);
        const entries = url.pathname.includes(PROJECT_ALPHA_ID)
          ? documents
          : [];
        const offset = cursor
          ? entries.findIndex((entry) => entry.id === cursor) + 1
          : 0;
        const items = entries.slice(
          offset,
          offset + Number(url.searchParams.get("limit")),
        );
        await fulfillJson(route, {
          items,
          next_cursor:
            offset + items.length < entries.length ? items.at(-1)!.id : null,
        });
      },
    );
    await page.route(
      `${API_ORIGIN}/api/v1/projects/*/artifacts**`,
      async (route) => {
        const url = new URL(route.request().url());
        const artifact = artifacts.find((entry) =>
          url.pathname.endsWith(`/${entry.id}`),
        );
        if (artifact) {
          await fulfillJson(route, {
            ...artifact,
            content: `# A saved reading plan\n\nStudy **compactness** and $x^2 + y^2$. [1](citation:${DOC_ALPHA_FIRST_ID}:read:1-2)`,
            citation_parts: [
              {
                id: "artifact-source-0",
                type: "data-read-file-result",
                data: {
                  document_title: "Paper 1",
                  effective_limit: 2,
                  end_line: 2,
                  preview: "Original PDF passage",
                  requested_start_line: 1,
                  show_document_label: true,
                  start_line: 1,
                  total_lines: 2,
                  source: {
                    citationId: `${DOC_ALPHA_FIRST_ID}:read:1-2`,
                    documentId: DOC_ALPHA_FIRST_ID,
                    startLine: 1,
                    endLine: 2,
                    title: "Paper 1",
                    regions: [
                      {
                        page_index: 0,
                        rect: { x: 0.1, y: 0.1, width: 0.2, height: 0.05 },
                      },
                    ],
                  },
                },
              },
            ],
          });
          return;
        }
        const cursor = url.searchParams.get("cursor");
        cursors.artifacts.push(cursor);
        const entries = url.pathname.includes(PROJECT_ALPHA_ID)
          ? artifacts
          : [];
        const offset = cursor
          ? entries.findIndex((entry) => entry.id === cursor) + 1
          : 0;
        const items = entries.slice(
          offset,
          offset + Number(url.searchParams.get("limit")),
        );
        await fulfillJson(route, {
          items,
          next_cursor:
            offset + items.length < entries.length ? items.at(-1)!.id : null,
        });
      },
    );
    await page.setViewportSize({ width: 1280, height });
    await page.goto(`/?projectId=${PROJECT_ALPHA_ID}`);
    await openSelectedProjectDetail(page, "Alpha Persisted Project");
    await openProjectDocumentsView(page, "Alpha Persisted Project");

    const pdfSection = page.getByRole("region", { name: "PDFs", exact: true });
    const artifactSection = page.getByRole("region", {
      name: "Artifacts",
      exact: true,
    });
    const pdfList = page.getByTestId("project-pdfs-scroll");
    const artifactList = page.getByTestId("project-artifacts-scroll");
    await expect(
      artifactList.getByRole("button", {
        name: "Open Reading notes 1",
        exact: true,
      }),
    ).toBeVisible();
    const pdfBox = (await pdfSection.boundingBox())!;
    const artifactBox = (await artifactSection.boundingBox())!;
    expect(Math.abs(pdfBox.height - artifactBox.height)).toBeLessThanOrEqual(1);
    expect(pdfBox.y + pdfBox.height).toBeLessThanOrEqual(artifactBox.y + 1);
    expect(artifactBox.y + artifactBox.height).toBeLessThanOrEqual(height);
    const headersBefore = await Promise.all([
      pdfSection.getByRole("heading").boundingBox(),
      artifactSection.getByRole("heading").boundingBox(),
    ]);

    await artifactList.hover();
    await page.mouse.wheel(0, 240);
    await expect
      .poll(() => artifactList.evaluate((element) => element.scrollTop))
      .toBeGreaterThan(0);
    expect(await pdfList.evaluate((element) => element.scrollTop)).toBe(0);
    const artifactScroll = await artifactList.evaluate(
      (element) => element.scrollTop,
    );
    await pdfList.hover();
    await page.mouse.wheel(0, 240);
    await expect
      .poll(() => pdfList.evaluate((element) => element.scrollTop))
      .toBeGreaterThan(0);
    expect(await artifactList.evaluate((element) => element.scrollTop)).toBe(
      artifactScroll,
    );

    await scrollToEnd(pdfList);
    await expect(
      pdfList.getByRole("button", { name: "Open Paper 65", exact: true }),
    ).toBeAttached();
    await scrollToEnd(pdfList);
    await expect(
      pdfList.getByRole("button", { name: "Open Paper 65", exact: true }),
    ).toBeInViewport();
    await scrollToEnd(artifactList);
    await expect(
      artifactList.getByRole("button", {
        name: "Open Reading notes 40",
        exact: true,
      }),
    ).toBeAttached();
    await scrollToEnd(artifactList);
    await expect(
      artifactList.getByRole("button", {
        name: "Open Reading notes 45",
        exact: true,
      }),
    ).toBeAttached();
    await scrollToEnd(artifactList);
    await expect(
      artifactList.getByRole("button", {
        name: "Open Reading notes 45",
        exact: true,
      }),
    ).toBeInViewport();
    expect(cursors.pdfs).toContain(documents[49]!.id);
    expect(cursors.artifacts).toContain(artifacts[19]!.id);
    expect(cursors.artifacts).toContain(artifacts[39]!.id);
    expect(
      await Promise.all([
        pdfSection.getByRole("heading").boundingBox(),
        artifactSection.getByRole("heading").boundingBox(),
      ]),
    ).toEqual(headersBefore);

    await artifactList
      .getByRole("button", { name: "Open Reading notes 45", exact: true })
      .click();
    await expect(
      page
        .getByTestId("artifact-viewer")
        .getByRole("heading", { name: "A saved reading plan" }),
    ).toBeVisible();
    await expect(
      page.getByTestId("artifact-viewer").locator(".katex").first(),
    ).toBeVisible();
    expect((await readProbeState(page)).openDocumentIds).toEqual([]);
    await pdfList
      .getByRole("button", { name: "Open Paper 1", exact: true })
      .click();
    await expect(page.getByTestId("artifact-viewer")).toBeHidden();
    await expect
      .poll(() => readProbeState(page))
      .toMatchObject({ activeDocumentId: DOC_ALPHA_FIRST_ID });

    await expect(
      page
        .locator('embedpdf-container #document-content img[src^="blob:"]')
        .first(),
    ).toBeVisible();

    await artifactList
      .getByRole("button", { name: "Open Reading notes 45", exact: true })
      .click();
    await expect(page.getByTestId("artifact-viewer")).toBeVisible();
    await page
      .getByTestId("artifact-viewer")
      .getByRole("button", { name: "1", exact: true })
      .click();
    await expect(page.getByTestId("artifact-viewer")).toBeHidden();
    await expect
      .poll(() => readProbeState(page))
      .toMatchObject({ activeDocumentId: DOC_ALPHA_FIRST_ID });
    await expect.poll(() => readTransientHighlightCount(page)).toBe(1);
    await artifactList
      .getByRole("button", { name: "Open Reading notes 45", exact: true })
      .click();
    await expect(page.getByTestId("artifact-viewer")).toBeVisible();
    await openSelectedProjectDetail(page, "Beta Newest Project");
    await openProjectDocumentsView(page, "Beta Newest Project");
    await expect(page.getByTestId("artifact-viewer")).toHaveCount(0);
    await expect(
      page.getByText("No artifacts in this project yet."),
    ).toBeVisible();
    await expect(
      page.getByText("No documents are linked to this project yet."),
    ).toBeAttached();
    await expect(
      page.getByRole("heading", { name: "PDFs", exact: true }),
    ).toBeVisible();
    await expect(
      page.getByRole("heading", { name: "Artifacts", exact: true }),
    ).toBeVisible();
    expect(
      await page
        .getByTestId("project-artifacts-scroll")
        .evaluate((element) => element.scrollTop),
    ).toBe(0);
  });
}

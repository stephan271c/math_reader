import { expect, test } from "./fixtures/test";
import { API_ORIGIN, fulfillJson } from "./fixtures/api-core";
import { apiRoutes, buildApiPath } from "./fixtures/api-routes";
import { documentFixture } from "./fixtures/api-factories";
import {
  DOC_ALPHA_FIRST_ID,
  DOC_ALPHA_THIRD_ID,
  PROJECT_ALPHA_ID,
  openSelectedProjectDetail,
  openProjectDocumentsView,
  setupWorkspacePersistenceMocks,
} from "./fixtures/workspace-persistence";
import { expectProjectDocumentActive } from "./fixtures/project-document-navigation";

test("Documents automatically append twenty at a time when their pane scrolls near the bottom", async ({
  page,
}) => {
  await setupWorkspacePersistenceMocks(page);
  const documents = Array.from({ length: 75 }, (_, index) =>
    documentFixture(
      `scroll-document-${index}`,
      `Scroll Paper ${index}`,
      "indexed",
    ),
  );
  const requests: URL[] = [];
  await page.route(
    `${API_ORIGIN}${buildApiPath(apiRoutes.listProjectDocuments, { project_id: PROJECT_ALPHA_ID })}?*`,
    async (route) => {
      const url = new URL(route.request().url());
      requests.push(url);
      const offset = Number(url.searchParams.get("cursor") ?? 0);
      const limit = Number(url.searchParams.get("limit"));
      await fulfillJson(route, {
        items: documents.slice(offset, offset + limit),
        next_cursor:
          offset + limit < documents.length ? String(offset + limit) : null,
      });
    },
  );
  await page.goto("/");
  await openSelectedProjectDetail(page, "Alpha Persisted Project");
  await openProjectDocumentsView(page, "Alpha Persisted Project");
  const pane = page.getByTestId("selected-project-documents");
  const rows = pane.getByRole("group", { name: /^Document: Scroll Paper/ });
  await expect(rows).toHaveCount(50);
  expect(requests.every((url) => url.searchParams.get("cursor") === null)).toBe(
    true,
  );
  expect(requests.at(-1)?.searchParams.get("limit")).toBe("50");
  await pane.evaluate((element) => {
    element.scrollTop = element.scrollHeight;
  });
  await expect(rows).toHaveCount(70);
  expect(requests.at(-1)?.searchParams.get("cursor")).toBe("50");
  expect(requests.at(-1)?.searchParams.get("limit")).toBe("20");
  await pane.evaluate((element) => {
    element.scrollTop = element.scrollHeight;
  });
  await expect(rows).toHaveCount(75);
  expect(requests.at(-1)?.searchParams.get("cursor")).toBe("70");
  expect(requests.at(-1)?.searchParams.get("limit")).toBe("20");
  await expect(
    pane.getByRole("button", { name: "Load more documents" }),
  ).toHaveCount(0);
  await expect(rows.first()).toHaveAccessibleName("Document: Scroll Paper 0");
  await expect(rows.last()).toHaveAccessibleName("Document: Scroll Paper 74");
});

test("Documents search opens a result beyond the first 50 and preserves list pagination", async ({
  page,
}) => {
  await setupWorkspacePersistenceMocks(page);
  const firstPage = Array.from({ length: 50 }, (_, index) =>
    documentFixture(
      index === 0 ? DOC_ALPHA_FIRST_ID : `page-document-${index}`,
      `Loaded Paper ${index}`,
      "indexed",
    ),
  );
  const target = {
    ...documentFixture(DOC_ALPHA_THIRD_ID, "Category Theory", "indexed"),
    original_filename: "1234.56789v2.pdf",
    arxiv_id: null,
    metadata_status: "succeeded",
  };
  const requests: URL[] = [];
  const listRequests: URL[] = [];
  await page.route(
    `${API_ORIGIN}${buildApiPath(apiRoutes.listProjectDocuments, { project_id: PROJECT_ALPHA_ID })}?*`,
    async (route) => {
      const url = new URL(route.request().url());
      listRequests.push(url);
      await fulfillJson(route, {
        items: url.searchParams.has("cursor") ? [target] : firstPage,
        next_cursor: url.searchParams.has("cursor") ? null : "ordinary-next",
      });
    },
  );
  await page.route(
    `${API_ORIGIN}${buildApiPath(apiRoutes.searchProjectDocuments, { project_id: PROJECT_ALPHA_ID })}?*`,
    async (route) => {
      const url = new URL(route.request().url());
      requests.push(url);
      const item = url.searchParams.has("cursor")
        ? target
        : { ...target, id: "preview-only", title: "Categories" };
      await fulfillJson(route, {
        items: [item],
        next_cursor: url.searchParams.has("cursor") ? null : "search-next",
      });
    },
  );
  await page.goto("/");
  await openSelectedProjectDetail(page, "Alpha Persisted Project");
  await expect(
    page.getByRole("button", { name: "Search chats", exact: true }),
  ).toBeVisible();
  await openProjectDocumentsView(page, "Alpha Persisted Project");
  const trigger = page.getByRole("button", {
    name: "Search documents",
    exact: true,
  });
  await expect(
    page.getByRole("group", { name: "Document: Loaded Paper 49", exact: true }),
  ).toBeVisible();
  await expect(
    page.getByRole("group", { name: "Document: Category Theory", exact: true }),
  ).toHaveCount(0);
  await trigger.click();
  const dialog = page.getByRole("dialog", { name: "Search documents" });
  const input = dialog.getByRole("combobox", {
    name: "Search document titles and concepts",
  });
  await expect(input).toBeFocused();
  await input.fill("category theo");
  await expect
    .poll(() => requests.at(-1)?.searchParams.get("q"))
    .toBe("category theo");
  await expect(dialog.getByRole("option")).toHaveCount(1);
  await dialog.getByRole("button", { name: "Load more results" }).click();
  await expect(dialog.getByRole("option")).toHaveCount(2);
  await input.press("ArrowDown");
  await input.press("Enter");
  await expect(dialog).toBeHidden();
  await expect(trigger).toBeFocused();
  await expectProjectDocumentActive(
    page,
    DOC_ALPHA_THIRD_ID,
    "Category Theory",
  );
  await expect(
    page
      .getByRole("navigation", { name: "Open documents" })
      .getByRole("button", { name: "Category Theory", exact: true }),
  ).toHaveAttribute("aria-current", "page");
  await expect(
    page.getByRole("group", { name: "Document: Loaded Paper 49", exact: true }),
  ).toBeVisible();
  await page.getByTestId("selected-project-documents").evaluate((element) => {
    element.scrollTop = element.scrollHeight;
  });
  await expect
    .poll(() => listRequests.at(-1)?.searchParams.get("cursor"))
    .toBe("ordinary-next");
  await expect(
    page.getByRole("group", { name: "Document: Category Theory", exact: true }),
  ).toHaveCount(1);
  await page.getByRole("button", { name: "Chats", exact: true }).click();
  await expect(
    page.getByRole("button", { name: "Search chats", exact: true }),
  ).toBeVisible();
});

test("metadata retry refreshes an open title while preserving selection and loaded documents", async ({
  page,
}) => {
  await setupWorkspacePersistenceMocks(page);
  let metadataStatus = "failed";
  let title = "1234.56789v2.pdf";
  const document = () => ({
    ...documentFixture(DOC_ALPHA_FIRST_ID, title, "indexed"),
    metadata_status: metadataStatus,
  });
  const tail = documentFixture(
    "loaded-tail",
    "Loaded continuation paper",
    "indexed",
  );
  const listCursors: Array<string | null> = [];
  await page.route(
    `${API_ORIGIN}${buildApiPath(apiRoutes.listProjectDocuments, { project_id: PROJECT_ALPHA_ID })}?*`,
    async (route) => {
      const cursor = new URL(route.request().url()).searchParams.get("cursor");
      listCursors.push(cursor);
      await fulfillJson(route, {
        items: cursor
          ? [tail]
          : [
              document(),
              ...Array.from({ length: 49 }, (_, index) =>
                documentFixture(
                  `metadata-page-${index}`,
                  `Paper ${index}`,
                  "indexed",
                ),
              ),
            ],
        next_cursor:
          cursor === "after-tail" ? null : cursor ? "after-tail" : "next-page",
      });
    },
  );
  await page.route(
    `${API_ORIGIN}${buildApiPath(apiRoutes.getProjectDocumentStatuses, { project_id: PROJECT_ALPHA_ID })}`,
    async (route) => {
      await fulfillJson(route, [document()]);
    },
  );
  await page.route(
    `${API_ORIGIN}${buildApiPath(apiRoutes.retryDocumentMetadataExtraction, { document_id: DOC_ALPHA_FIRST_ID })}`,
    async (route) => {
      if (route.request().method() === "OPTIONS") {
        await fulfillJson(route, {});
        return;
      }
      expect(route.request().method()).toBe("POST");
      metadataStatus = "pending";
      await fulfillJson(route, {}, 202);
    },
  );
  await page.goto("/");
  await openSelectedProjectDetail(page, "Alpha Persisted Project");
  await openProjectDocumentsView(page, "Alpha Persisted Project");
  await page.getByTestId("selected-project-documents").evaluate((element) => {
    element.scrollTop = element.scrollHeight;
  });
  await expect(
    page.getByRole("group", { name: `Document: ${tail.title}`, exact: true }),
  ).toBeVisible();
  await page
    .getByRole("button", { name: `Open ${title}`, exact: true })
    .click();
  await expectProjectDocumentActive(page, DOC_ALPHA_FIRST_ID, title);
  await page
    .getByRole("button", { name: "Retry metadata", exact: true })
    .click();
  await expect(
    page.getByText("Extracting title and concepts", { exact: true }),
  ).toBeVisible();
  metadataStatus = "succeeded";
  title = "Category Theory";
  await expect(
    page
      .getByRole("navigation", { name: "Open documents" })
      .getByRole("button", { name: title, exact: true }),
  ).toHaveAttribute("aria-current", "page", { timeout: 10_000 });
  await expectProjectDocumentActive(page, DOC_ALPHA_FIRST_ID, title);
  await expect(
    page.getByRole("group", { name: `Document: ${tail.title}`, exact: true }),
  ).toBeVisible();
  await page.getByTestId("selected-project-documents").evaluate((element) => {
    element.scrollTop = element.scrollHeight;
  });
  await expect.poll(() => listCursors.at(-1)).toBe("after-tail");
});

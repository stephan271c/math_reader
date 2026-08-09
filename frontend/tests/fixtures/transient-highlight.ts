import type {
  DocumentStatementCitationTargetRead,
  ResolvedSelectionResponse,
} from "../../src/lib/api-client/types.gen";
import type { Page } from "./test";
import { selectionPdfBuffer } from "./api-factories";
import { API_ORIGIN, corsHeaders, fulfillJson } from "./api-core";
import { openOrActivateProjectDocument } from "./project-document-navigation";
import {
  DOC_INDEXED_ID,
  PROJECT_ALPHA_ID,
  setupSidebarWorkflowMocks,
  THREAD_FIRST_ID,
} from "./sidebar-workflow";

export const TRANSIENT_SELECTION_TEXT =
  "Sample PDF text beneath a transient citation";

export async function openTransientHighlightFixture(page: Page): Promise<void> {
  await setupSidebarWorkflowMocks(page);
  await page.route(
    `${API_ORIGIN}/api/v1/documents/${DOC_INDEXED_ID}/pdf`,
    async (route) => {
      await route.fulfill({
        body: selectionPdfBuffer([
          { text: TRANSIENT_SELECTION_TEXT, x: 72, y: 640 },
        ]),
        headers: { ...corsHeaders, "content-type": "application/pdf" },
        status: 200,
      });
    },
  );

  const statement: DocumentStatementCitationTargetRead = {
    document_id: DOC_INDEXED_ID,
    name: "Lemma 1",
    statement_index: 0,
    target: {
      kind: "lines",
      regions: [{ bbox_2d: [72, 132, 480, 158], page_index: 0 }],
    },
  };
  await page.route(
    `${API_ORIGIN}/api/v1/documents/${DOC_INDEXED_ID}/statements/0/citation-target`,
    async (route) => {
      await fulfillJson(route, statement);
    },
  );

  const resolvedSelection: ResolvedSelectionResponse = {
    document_id: DOC_INDEXED_ID,
    pages: [
      {
        page_index: 0,
        rects: [{ x0: 72, y0: 132, x1: 480, y1: 158 }],
      },
    ],
    sentence_indices: [],
    source_offsets: { end: TRANSIENT_SELECTION_TEXT.length, start: 0 },
    text: TRANSIENT_SELECTION_TEXT,
  };
  await page.route(
    `${API_ORIGIN}/api/v1/documents/${DOC_INDEXED_ID}/selection/resolve`,
    async (route) => {
      if (route.request().method() === "OPTIONS") {
        await route.fallback();
        return;
      }
      await fulfillJson(route, resolvedSelection);
    },
  );

  await page.goto(
    `/?projectId=${PROJECT_ALPHA_ID}&threadId=${THREAD_FIRST_ID}`,
  );
  await page
    .getByRole("button", { name: "Alpha Project", exact: true })
    .click();
  await page.getByText("First thread", { exact: true }).click();
  await page.getByRole("button", { name: "Documents" }).click();
  await openOrActivateProjectDocument(page, DOC_INDEXED_ID, "Indexed Paper");
}

export function lemmaCitation(page: Page) {
  return page.getByRole("button", { name: "D1: Lemma 1" }).last();
}

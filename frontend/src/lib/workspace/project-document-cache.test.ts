import test from "node:test";
import assert from "node:assert/strict";

import type { ProjectDocumentSummaryRead } from "@/lib/api/backend";
import type { ProjectDocumentStatusRead } from "@/lib/api-client/types.gen";
import {
  activeProjectDocumentIds,
  mergeProjectDocumentPage,
  patchProjectDocumentStatuses,
} from "@/lib/workspace/project-document-cache";

function summaryFixture(
  id: string,
  status: ProjectDocumentSummaryRead["status"] = "indexed",
): ProjectDocumentSummaryRead {
  return {
    id,
    processing_progress: null,
    status,
    title: id,
  };
}

test("active document status polling IDs are deduplicated and capped at 100", () => {
  const documents = Array.from({ length: 102 }, (_, index) =>
    summaryFixture(`document-${index}`, "statements_pending"),
  );
  documents.splice(4, 0, documents[3]);
  documents.splice(5, 0, summaryFixture("stable", "indexed"));

  assert.deepEqual(
    activeProjectDocumentIds(documents),
    Array.from({ length: 100 }, (_, index) => `document-${index}`),
  );
});

test("status patches update only matching mutable summary fields", () => {
  const first = summaryFixture("document-1", "statements_pending");
  const second = summaryFixture("document-2", "indexed");
  const status = {
    id: first.id,
    processing_progress: {
      completed: 4,
      phase: "statement_extraction",
      total: 10,
      unit: "chunks",
    },
    rag_indexing_state: null,
    statement_extraction_active: true,
    status: "statements_pending",
  } satisfies ProjectDocumentStatusRead;

  const patched = patchProjectDocumentStatuses([first, second], [status]);

  assert.ok(patched);
  assert.equal(patched[0].title, first.title);
  assert.deepEqual(patched[0].processing_progress, status.processing_progress);
  assert.equal(patched[0].statement_extraction_active, true);
  assert.equal(patched[1], second);
});

test("page merging updates duplicates and appends only new summaries", () => {
  const first = summaryFixture("document-1");
  const second = summaryFixture("document-2");
  const updatedSecond = { ...second, title: "Updated second" };
  const third = summaryFixture("document-3");

  assert.deepEqual(
    mergeProjectDocumentPage([first, second], [updatedSecond, third]),
    [first, updatedSecond, third],
  );
});

test("cursor pages stay ahead of hydration-only summary tails", () => {
  const firstPage = summaryFixture("document-1");
  const hydratedTarget = summaryFixture("document-target");
  const secondPage = summaryFixture("document-2");

  assert.deepEqual(
    mergeProjectDocumentPage(
      [firstPage, hydratedTarget],
      [secondPage],
      [hydratedTarget.id],
    ),
    [firstPage, secondPage, hydratedTarget],
  );
  assert.deepEqual(
    mergeProjectDocumentPage(
      [firstPage, secondPage, hydratedTarget],
      [{ ...hydratedTarget, title: "Server page target" }],
      [hydratedTarget.id],
    ).map((document) => document.title),
    [firstPage.title, secondPage.title, "Server page target"],
  );
});

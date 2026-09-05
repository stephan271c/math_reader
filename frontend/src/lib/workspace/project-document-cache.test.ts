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
  phase: ProjectDocumentSummaryRead["processing_status"]["phase"] = "ready",
): ProjectDocumentSummaryRead {
  return {
    id,
    processing_status: {
      completed: 0,
      failure: null,
      phase,
      total: null,
    },
    title: id,
  };
}

test("active document status polling IDs are deduplicated and capped at 100", () => {
  const documents = Array.from({ length: 102 }, (_, index) =>
    summaryFixture(`document-${index}`, "statement_extraction"),
  );
  documents.splice(4, 0, documents[3]);
  documents.splice(5, 0, summaryFixture("stable", "ready"));

  assert.deepEqual(
    activeProjectDocumentIds(documents),
    Array.from({ length: 100 }, (_, index) => `document-${index}`),
  );
});

test("status patches update only matching mutable summary fields", () => {
  const first = summaryFixture("document-1", "statement_extraction");
  const second = summaryFixture("document-2", "ready");
  const status = {
    id: first.id,
    title: first.title,
    processing_status: {
      completed: 4,
      failure: null,
      phase: "statement_extraction",
      total: 10,
    },
  } satisfies ProjectDocumentStatusRead;

  const patched = patchProjectDocumentStatuses([first, second], [status]);

  assert.ok(patched);
  assert.equal(patched[0].title, first.title);
  assert.deepEqual(patched[0].processing_status, status.processing_status);
  assert.equal(patched[1], second);
});

test("metadata completion updates titles across loaded pages and stops polling without replacing other documents", () => {
  const documents = Array.from({ length: 61 }, (_, index) =>
    summaryFixture(`document-${index}`),
  );
  documents[60] = { ...documents[60], metadata_status: "running" };
  assert.deepEqual(activeProjectDocumentIds(documents), ["document-60"]);
  const patched = patchProjectDocumentStatuses(documents, [
    {
      ...documents[60],
      title: "Category Theory",
      metadata_status: "succeeded",
    },
  ]);
  assert.ok(patched);
  assert.equal(patched.length, 61);
  assert.equal(patched[0], documents[0]);
  assert.equal(patched[60].title, "Category Theory");
  assert.deepEqual(activeProjectDocumentIds(patched), []);
  assert.equal(patchProjectDocumentStatuses(patched, [patched[60]]), patched);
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

import "@/test/dom-test-setup";

import test from "node:test";
import assert from "node:assert/strict";
import { createElement } from "react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render } from "@testing-library/react";

import type { StatementCitationTarget } from "@/sections/chat/citations/targets";
import { chunkCitationTarget } from "@/sections/chat/citations/test-fixtures";
import { useStatementCitationTargetHydration } from "./statement-citation-target-hydration";

const apiUrl = "http://api.test";

function installFetchMock(t: { after: (fn: () => void) => void }) {
  const originalFetch = globalThis.fetch;
  const calls: string[] = [];
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    const url = new URL(request.url);
    calls.push(`${request.method} ${url.pathname}`);

    if (
      request.method === "GET" &&
      url.pathname === "/api/v1/documents/doc-1/statements/3"
    ) {
      return Response.json({
        document_id: "doc-1",
        document_title: "Paper.pdf",
        name: "Theorem A",
        page_indices: [4],
        line_regions: [{ page_index: 4, bbox_2d: [1, 2, 3, 4] }],
        pdf_regions: [{ page_index: 4, bbox_2d: [5, 6, 7, 8] }],
        statement_index: 3,
        statement_text: "Detailed theorem text.",
        proof_text: "Proof geometry must not hydrate the statement target.",
        proof_page_indices: [9],
        proof_line_regions: [{ page_index: 9, bbox_2d: [9, 10, 11, 12] }],
        proof_pdf_regions: [{ page_index: 9, bbox_2d: [13, 14, 15, 16] }],
      });
    }

    return new Response("Unexpected request", { status: 500 });
  };
  t.after(() => {
    globalThis.fetch = originalFetch;
  });
  return calls;
}

test("statement citation hydration fetches detail once and never loads a catalog", async (t) => {
  const calls = installFetchMock(t);
  const queryClient = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  });
  let hydrate: ReturnType<typeof useStatementCitationTargetHydration> | null =
    null;
  function currentHydrate(): ReturnType<
    typeof useStatementCitationTargetHydration
  > {
    assert.ok(hydrate);
    return hydrate;
  }

  function Harness() {
    hydrate = useStatementCitationTargetHydration(apiUrl);
    return null;
  }

  t.after(() => queryClient.clear());
  const view = render(
    createElement(
      QueryClientProvider,
      { client: queryClient },
      createElement(Harness),
    ),
  );

  assert.deepEqual(calls, []);
  const unlocated: StatementCitationTarget = {
    documentId: "doc-1",
    id: "doc-1:statement:3",
    kind: "statement",
    label: "Theorem A",
    name: "Theorem A",
    pageIndices: [],
    regions: [],
    statementIndex: 3,
    statementType: null,
    authorLabel: null,
    systemNumber: null,
    aliases: [],
  };

  const first = await currentHydrate()(unlocated);
  const second = await currentHydrate()(unlocated);

  assert.deepEqual(first.pageIndices, [4]);
  assert.deepEqual(second.pageIndices, [4]);
  assert.deepEqual(first.regions, [{ page_index: 4, bbox_2d: [1, 2, 3, 4] }]);
  assert.deepEqual(second.regions, first.regions);
  assert.deepEqual(calls, ["GET /api/v1/documents/doc-1/statements/3"]);

  const located = { ...unlocated, pageIndices: [0] };
  const chunk = chunkCitationTarget({
    documentId: "doc-1",
    chunkId: "chunk_003",
  });
  assert.equal(await currentHydrate()(located), located);
  assert.equal(await currentHydrate()(chunk), chunk);
  assert.deepEqual(calls, ["GET /api/v1/documents/doc-1/statements/3"]);
  view.unmount();
});

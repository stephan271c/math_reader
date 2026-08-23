import "@/test/dom-test-setup";

import test from "node:test";
import assert from "node:assert/strict";
import { createElement } from "react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render } from "@testing-library/react";

import type { StatementCitationTarget } from "@/sections/chat/citations/targets";
import { chunkCitationTarget } from "@/sections/chat/citations/test-fixtures";
import { documentStatementCitationTargetQueryOptions } from "@/hooks/use-server-state";
import { useStatementCitationTargetHydration } from "./statement-citation-target-hydration";

const apiUrl = "http://api.test";
const documentId = "00000000-0000-4000-8000-000000000001";

function installFetchMock(t: { after: (fn: () => void) => void }) {
  const originalFetch = globalThis.fetch;
  const calls: string[] = [];
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    const url = new URL(request.url);
    calls.push(`${request.method} ${url.pathname}`);

    if (
      request.method === "GET" &&
      url.pathname ===
        `/api/v1/documents/${documentId}/statements/3/citation-target`
    ) {
      return Response.json({
        document_id: documentId,
        name: "Theorem A",
        statement_index: 3,
        regions: [{ page_index: 4, rect: { x0: 1, y0: 2, x1: 3, y1: 4 } }],
      });
    }

    return new Response("Unexpected request", { status: 500 });
  };
  t.after(() => {
    globalThis.fetch = originalFetch;
  });
  return calls;
}

test("statement citation hydration keeps statement identity with current direct regions", async (t) => {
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
    documentId,
    id: `${documentId}:statement:3`,
    kind: "statement",
    label: "Theorem A",
    name: "Theorem A",
    pageIndices: [],
    regions: [],
    statementIndex: 3,
  };

  const first = await currentHydrate()(unlocated);
  const second = await currentHydrate()(unlocated);

  assert.deepEqual(first.pageIndices, [4]);
  assert.deepEqual(second.pageIndices, [4]);
  assert.deepEqual(first.regions, [{ page_index: 4, bbox_2d: [1, 2, 3, 4] }]);
  assert.deepEqual(second.regions, first.regions);
  assert.equal(first.id, `${documentId}:statement:3`);
  assert.equal(first.label, "Theorem A");
  assert.equal(first.kind, "statement");
  assert.equal(first.name, "Theorem A");
  assert.equal(first.snippet, null);
  assert.deepEqual(calls, [
    `GET /api/v1/documents/${documentId}/statements/3/citation-target`,
  ]);

  const located = {
    ...unlocated,
    pageIndices: [0],
    regions: [
      {
        page_index: 0,
        bbox_2d: [1, 2, 3, 4] as [number, number, number, number],
      },
    ],
  };
  const pageOnly = { ...unlocated, pageIndices: [0] };
  const chunk = chunkCitationTarget({
    documentId,
    chunkId: "chunk_003",
  });
  assert.equal(await currentHydrate()(located), located);
  assert.deepEqual((await currentHydrate()(pageOnly)).regions, first.regions);
  assert.equal(await currentHydrate()(chunk), chunk);
  assert.deepEqual(calls, [
    `GET /api/v1/documents/${documentId}/statements/3/citation-target`,
  ]);
  view.unmount();
});

test("invalid statement geometry is rejected before the query cache accepts it", async (t) => {
  const originalFetch = globalThis.fetch;
  globalThis.fetch = async () =>
    Response.json({
      document_id: documentId,
      name: "Theorem A",
      statement_index: 3,
      regions: [
        { page_index: 4, rect: { x0: 1, y0: 2, x1: "invalid", y1: 4 } },
      ],
    });
  t.after(() => {
    globalThis.fetch = originalFetch;
  });
  const queryClient = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  });
  t.after(() => queryClient.clear());
  const options = documentStatementCitationTargetQueryOptions(
    apiUrl,
    documentId,
    3,
  );

  await assert.rejects(
    () => queryClient.fetchQuery(options),
    /expected number/i,
  );
  assert.equal(queryClient.getQueryData(options.queryKey), undefined);
});

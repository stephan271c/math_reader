import "@/test/dom-test-setup";

import test from "node:test";
import assert from "node:assert/strict";
import { createElement } from "react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, waitFor } from "@testing-library/react";

import type { StatementCitationTarget } from "@/sections/chat/citations/targets";
import { chunkCitationTarget } from "@/sections/chat/citations/test-fixtures";
import { queryKeys } from "@/lib/query-keys";
import {
  createStatementCatalogCitationTargetProjector,
  useStatementCitationTargets,
} from "./statement-citation-targets";

const apiUrl = "http://api.test";

function statementCatalogItem(name: string) {
  return {
    document_id: "doc-1",
    document_title: "Paper.pdf",
    name,
    page_indices: [0],
    line_regions: [{ page_index: 0, bbox_2d: [1, 2, 3, 4] }],
    pdf_regions: [{ page_index: 0, bbox_2d: [5, 6, 7, 8] }],
    statement_index: 3,
  };
}

function installFetchMock(t: { after: (fn: () => void) => void }) {
  const originalFetch = globalThis.fetch;
  const calls: string[] = [];
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    const url = new URL(request.url);
    calls.push(`${request.method} ${url.pathname}`);

    if (
      request.method === "GET" &&
      url.pathname === "/api/v1/documents/doc-1/statement-catalog"
    ) {
      return Response.json([statementCatalogItem("Theorem A")]);
    }

    if (
      request.method === "GET" &&
      url.pathname === "/api/v1/documents/doc-2/statement-catalog"
    ) {
      return Response.json([]);
    }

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
      });
    }

    return new Response("Unexpected request", { status: 500 });
  };
  t.after(() => {
    globalThis.fetch = originalFetch;
  });
  return calls;
}

test("useStatementCitationTargets loads catalogs and hydrates statement detail through query cache", async (t) => {
  const calls = installFetchMock(t);
  const queryClient = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  });
  let controls: ReturnType<typeof useStatementCitationTargets> | null = null;
  function currentControls(): ReturnType<typeof useStatementCitationTargets> {
    assert.ok(controls);
    return controls;
  }

  function Harness({ documentId }: { documentId: string | null }) {
    controls = useStatementCitationTargets({
      apiUrl,
      documentId,
    });
    return null;
  }

  function renderHarness(documentId: string | null) {
    return createElement(
      QueryClientProvider,
      { client: queryClient },
      createElement(Harness, { documentId }),
    );
  }

  t.after(() => {
    queryClient.clear();
  });

  const view = render(renderHarness("doc-1"));

  await waitFor(() => {
    assert.equal(
      currentControls().statementCitationTargetsByDocument["doc-1"]?.length,
      1,
    );
  });
  assert.deepEqual(
    currentControls().statementCitationTargetsByDocument["doc-1"]?.map(
      (target) => target.name,
    ),
    ["Theorem A"],
  );
  const initialTargetsByDocument =
    currentControls().statementCitationTargetsByDocument;

  queryClient.setQueryData(
    queryKeys.documentStatementCatalog(apiUrl, "doc-1"),
    [statementCatalogItem("Lemma B")],
  );
  await waitFor(() => {
    assert.deepEqual(
      currentControls().statementCitationTargetsByDocument["doc-1"]?.map(
        (target) => target.name,
      ),
      ["Lemma B"],
    );
  });
  const updatedTargetsByDocument =
    currentControls().statementCitationTargetsByDocument;
  assert.notEqual(updatedTargetsByDocument, initialTargetsByDocument);

  view.rerender(renderHarness("doc-2"));
  await waitFor(() => {
    assert.deepEqual(
      Object.keys(currentControls().statementCitationTargetsByDocument),
      ["doc-2"],
    );
  });
  assert.deepEqual(
    currentControls().statementCitationTargetsByDocument["doc-2"],
    [],
  );
  assert.notEqual(
    currentControls().statementCitationTargetsByDocument,
    updatedTargetsByDocument,
  );

  const detailTarget: StatementCitationTarget = {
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

  const firstHydrated =
    await currentControls().hydrateStatementCitationTarget(detailTarget);
  const secondHydrated =
    await currentControls().hydrateStatementCitationTarget(detailTarget);

  assert.deepEqual(firstHydrated?.pageIndices, [4]);
  assert.deepEqual(secondHydrated?.pageIndices, [4]);
  assert.equal(
    calls.filter((call) => call === "GET /api/v1/documents/doc-1/statements/3")
      .length,
    1,
  );

  const locatedStatementTarget: StatementCitationTarget = {
    ...detailTarget,
    pageIndices: [0],
  };
  const chunkTarget = chunkCitationTarget({
    documentId: "doc-1",
    chunkId: "chunk_003",
    pageIndices: [],
  });

  assert.equal(
    await currentControls().hydrateStatementCitationTarget(
      locatedStatementTarget,
    ),
    locatedStatementTarget,
  );
  assert.equal(
    await currentControls().hydrateStatementCitationTarget(chunkTarget),
    chunkTarget,
  );
  assert.equal(
    calls.filter((call) => call === "GET /api/v1/documents/doc-1/statements/3")
      .length,
    1,
  );
  view.unmount();
  queryClient.clear();
});

test("catalog projection is shared by raw query-data identity and refreshed on replacement", async (t) => {
  const queryClient = new QueryClient({
    defaultOptions: {
      queries: { retry: false, staleTime: Number.POSITIVE_INFINITY },
    },
  });
  t.after(() => queryClient.clear());
  const initialCatalog = [statementCatalogItem("Theorem A")];
  queryClient.setQueryData(
    queryKeys.documentStatementCatalog(apiUrl, "doc-1"),
    initialCatalog,
  );
  const observations: Array<
    ReturnType<typeof useStatementCitationTargets> | undefined
  > = [];

  function Observer({ index }: { index: number }) {
    observations[index] = useStatementCitationTargets({
      apiUrl,
      documentId: "doc-1",
    });
    return null;
  }

  const view = render(
    createElement(
      QueryClientProvider,
      { client: queryClient },
      createElement(Observer, { index: 0 }),
      createElement(Observer, { index: 1 }),
    ),
  );
  await waitFor(() => {
    assert.equal(
      observations[0]?.statementCitationTargetsByDocument["doc-1"]?.length,
      1,
    );
    assert.equal(
      observations[1]?.statementCitationTargetsByDocument["doc-1"]?.length,
      1,
    );
  });
  const firstProjection =
    observations[0]?.statementCitationTargetsByDocument["doc-1"];
  assert.equal(
    observations[1]?.statementCitationTargetsByDocument["doc-1"],
    firstProjection,
  );

  queryClient.setQueryData(
    queryKeys.documentStatementCatalog(apiUrl, "doc-1"),
    [statementCatalogItem("Lemma B")],
  );
  await waitFor(() => {
    assert.equal(
      observations[0]?.statementCitationTargetsByDocument["doc-1"]?.[0]?.name,
      "Lemma B",
    );
    assert.equal(
      observations[1]?.statementCitationTargetsByDocument["doc-1"]?.[0]?.name,
      "Lemma B",
    );
  });
  const replacementProjection =
    observations[0]?.statementCitationTargetsByDocument["doc-1"];
  assert.notEqual(replacementProjection, firstProjection);
  assert.deepEqual(
    observations[1]?.statementCitationTargetsByDocument["doc-1"],
    replacementProjection,
  );
  view.unmount();
});

test("catalog projector converts each raw identity once without sharing distinct catalogs", () => {
  let conversionCount = 0;
  const project = createStatementCatalogCitationTargetProjector((catalog) => {
    conversionCount += 1;
    return catalog as StatementCitationTarget[];
  });
  const firstCatalog: StatementCitationTarget[] = [];
  const replacementCatalog: StatementCitationTarget[] = [];
  const otherDocumentCatalog: StatementCitationTarget[] = [];

  const firstProjection = project(firstCatalog);
  assert.equal(project(firstCatalog), firstProjection);
  assert.equal(conversionCount, 1);

  const replacementProjection = project(replacementCatalog);
  assert.equal(project(replacementCatalog), replacementProjection);
  assert.notEqual(replacementProjection, firstProjection);
  assert.equal(conversionCount, 2);

  const otherDocumentProjection = project(otherDocumentCatalog);
  assert.notEqual(otherDocumentProjection, firstProjection);
  assert.notEqual(otherDocumentProjection, replacementProjection);
  assert.equal(conversionCount, 3);
});

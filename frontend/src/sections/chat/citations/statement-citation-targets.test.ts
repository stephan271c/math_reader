import "@/test/dom-test-setup";

import test from "node:test";
import assert from "node:assert/strict";
import { createElement } from "react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, waitFor } from "@testing-library/react";

import type { StatementCitationTarget } from "@/sections/chat/citations/targets";
import { chunkCitationTarget } from "@/sections/chat/citations/test-fixtures";
import type { AssistantChatMessage, PdfChatMessage } from "@/lib/chat/types";
import { queryKeys } from "@/lib/query-keys";
import { useStatementCitationTargets } from "./statement-citation-targets";

const apiUrl = "http://api.test";

function assistantMessage(documentId: string): AssistantChatMessage {
  return {
    id: `assistant-${documentId}`,
    role: "assistant",
    parts: [],
    metadata: {
      citation_context: {
        current_pdf_document_id: documentId,
      },
    },
  };
}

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

  function Harness({ messages }: { messages: PdfChatMessage[] }) {
    controls = useStatementCitationTargets({
      apiUrl,
      messages,
    });
    return null;
  }

  function renderHarness(messages: PdfChatMessage[]) {
    return createElement(
      QueryClientProvider,
      { client: queryClient },
      createElement(Harness, { messages }),
    );
  }

  t.after(() => {
    queryClient.clear();
  });

  const messages = [assistantMessage("doc-1")];
  const view = render(renderHarness(messages));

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

  view.rerender(renderHarness(messages));
  assert.equal(
    currentControls().statementCitationTargetsByDocument,
    initialTargetsByDocument,
  );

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

  view.rerender(renderHarness([assistantMessage("doc-2")]));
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

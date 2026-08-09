import "@/test/dom-test-setup";

import test from "node:test";
import assert from "node:assert/strict";
import { createElement } from "react";
import { act, render, waitFor } from "@testing-library/react";

import type {
  ChatAnchorOverlayRead,
  ThreadSelectionHighlightRead,
} from "@/lib/api/backend";
import { canonicalThreadId } from "@/lib/chat/canonical-thread-id";
import {
  documentChatAnchorRangeQueryOptions,
  threadSelectionHighlightRangeQueryOptions,
} from "./use-server-state";

import {
  createTestQueryClient,
  DocumentChatAnchorsProbe,
  QueryHarness,
} from "@/test/use-server-state-harness";

test("chat anchor page changes issue one nine-page request and reuse exact caches", async (t) => {
  const originalFetch = globalThis.fetch;
  const requestedRanges: string[] = [];
  t.after(() => {
    globalThis.fetch = originalFetch;
  });
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    const url = new URL(request.url);
    const pageStart = Number(url.searchParams.get("page_start"));
    const pageEnd = Number(url.searchParams.get("page_end"));
    assert.equal(url.searchParams.get("cursor"), null);
    requestedRanges.push(`${pageStart}-${pageEnd}`);
    return Response.json({ items: [], next_cursor: null });
  };

  const queryClient = createTestQueryClient();
  const props = {
    apiUrl: "http://api.test",
    documentId: "document-1",
    pageEnd: 8,
    pageStart: 0,
  };
  const view = render(
    createElement(
      QueryHarness,
      { queryClient },
      createElement(DocumentChatAnchorsProbe, props),
    ),
  );
  await waitFor(() => assert.deepEqual(requestedRanges, ["0-8"]));

  view.rerender(
    createElement(
      QueryHarness,
      { queryClient },
      createElement(DocumentChatAnchorsProbe, {
        ...props,
        pageEnd: 9,
        pageStart: 1,
      }),
    ),
  );
  await waitFor(() => assert.deepEqual(requestedRanges, ["0-8", "1-9"]));
  view.rerender(
    createElement(
      QueryHarness,
      { queryClient },
      createElement(DocumentChatAnchorsProbe, props),
    ),
  );
  await act(async () => undefined);
  assert.deepEqual(requestedRanges, ["0-8", "1-9"]);
  queryClient.clear();
});

test("chat anchor range queries drain 250 anchors through bounded pages", async (t) => {
  const originalFetch = globalThis.fetch;
  const requestedCursors: Array<string | null> = [];
  t.after(() => {
    globalThis.fetch = originalFetch;
  });
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    const url = new URL(request.url);
    const cursor = url.searchParams.get("cursor");
    requestedCursors.push(cursor);
    const pageOffset =
      cursor === "page-2" ? 100 : cursor === "page-3" ? 200 : 0;
    const itemCount = pageOffset === 200 ? 50 : 100;
    return Response.json({
      items: Array.from({ length: itemCount }, (_, index) => {
        const anchorId = `anchor-${pageOffset + index}`;
        return {
          id: anchorId,
          pages: [{ page_index: 4, rect: { x0: 1, y0: 2, x1: 3, y1: 4 } }],
          preview: anchorId,
          thread_id: `thread-${anchorId}`,
        };
      }),
      next_cursor:
        pageOffset === 0 ? "page-2" : pageOffset === 100 ? "page-3" : null,
    });
  };

  const queryClient = createTestQueryClient();
  let anchors: ChatAnchorOverlayRead[] = [];
  render(
    createElement(
      QueryHarness,
      { queryClient },
      createElement(DocumentChatAnchorsProbe, {
        apiUrl: "http://api.test",
        documentId: "document-1",
        onAnchors: (nextAnchors) => {
          anchors = nextAnchors;
        },
        pageEnd: 4,
        pageStart: 4,
      }),
    ),
  );

  await waitFor(() =>
    assert.deepEqual(requestedCursors, [null, "page-2", "page-3"]),
  );
  await waitFor(() => assert.deepEqual(anchors.length, 250));
  queryClient.clear();
});

test("chat anchor cursor loops fail explicitly", async (t) => {
  const originalFetch = globalThis.fetch;
  t.after(() => {
    globalThis.fetch = originalFetch;
  });
  globalThis.fetch = async () =>
    Response.json({ items: [], next_cursor: "repeated-cursor" });

  const queryClient = createTestQueryClient();
  await assert.rejects(
    queryClient.fetchQuery(
      documentChatAnchorRangeQueryOptions(
        "http://api.test",
        "document-1",
        2,
        6,
      ),
    ),
    /repeated cursor/,
  );
  queryClient.clear();
});

test("thread selection highlight range drains every bounded rectangle page", async (t) => {
  const originalFetch = globalThis.fetch;
  const requestedCursors: Array<string | null> = [];
  t.after(() => {
    globalThis.fetch = originalFetch;
  });
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    const url = new URL(request.url);
    assert.match(
      url.pathname,
      /documents\/document-1\/chat-threads\/thread-1\/selection-highlights$/,
    );
    assert.equal(url.searchParams.get("page_start"), "3");
    assert.equal(url.searchParams.get("page_end"), "7");
    const cursor = url.searchParams.get("cursor");
    requestedCursors.push(cursor);
    const offset = cursor === "page-2" ? 100 : cursor === "page-3" ? 200 : 0;
    const count = offset === 200 ? 5 : 100;
    return Response.json({
      items: Array.from({ length: count }, (_, index) => ({
        page_index: 3,
        rect: {
          x0: offset + index,
          y0: 1,
          x1: offset + index + 1,
          y1: 2,
        },
      })),
      next_cursor: offset === 0 ? "page-2" : offset === 100 ? "page-3" : null,
    });
  };

  const queryClient = createTestQueryClient();
  const highlights = await queryClient.fetchQuery(
    threadSelectionHighlightRangeQueryOptions(
      "http://api.test",
      "project-1",
      canonicalThreadId("thread-1"),
      "document-1",
      3,
      7,
    ),
  );

  assert.deepEqual(requestedCursors, [null, "page-2", "page-3"]);
  assert.equal(highlights.length, 205);
  assert.deepEqual(
    highlights.map((item: ThreadSelectionHighlightRead) => item.rect.x0),
    Array.from({ length: 205 }, (_, index) => index),
  );
  queryClient.clear();
});

test("chat anchor page changes abort obsolete nine-page drains and never publish them", async (t) => {
  const originalFetch = globalThis.fetch;
  let obsoleteDrainAborted = false;
  let obsoleteContinuationRequested = false;
  let resolveObsoleteContinuation: (response: Response) => void = () =>
    undefined;
  const obsoleteContinuation = new Promise<Response>((resolve) => {
    resolveObsoleteContinuation = resolve;
  });
  t.after(() => {
    globalThis.fetch = originalFetch;
  });
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    const url = new URL(request.url);
    const pageStart = Number(url.searchParams.get("page_start"));
    const cursor = url.searchParams.get("cursor");
    if (pageStart === 0 && !cursor) {
      return Response.json({ items: [], next_cursor: "obsolete-page-2" });
    }
    if (pageStart === 0) {
      obsoleteContinuationRequested = true;
      request.signal.addEventListener("abort", () => {
        obsoleteDrainAborted = true;
      });
      return obsoleteContinuation;
    }
    return Response.json({
      items: [
        {
          id: "current-anchor",
          pages: [{ page_index: 5, rect: { x0: 1, y0: 2, x1: 3, y1: 4 } }],
          preview: "current",
          thread_id: "current-thread",
        },
      ],
      next_cursor: null,
    });
  };

  const queryClient = createTestQueryClient();
  let anchors: ChatAnchorOverlayRead[] = [];
  const probe = (pageStart: number) =>
    createElement(
      QueryHarness,
      { queryClient },
      createElement(DocumentChatAnchorsProbe, {
        apiUrl: "http://api.test",
        documentId: "document-1",
        onAnchors: (nextAnchors) => {
          anchors = nextAnchors;
        },
        pageEnd: pageStart + 8,
        pageStart,
      }),
    );
  const view = render(probe(0));
  await waitFor(() => assert.equal(obsoleteContinuationRequested, true));

  view.rerender(probe(5));
  await waitFor(() => assert.equal(obsoleteDrainAborted, true));
  await waitFor(() =>
    assert.deepEqual(
      anchors.map((anchor) => anchor.id),
      ["current-anchor"],
    ),
  );

  await act(async () => {
    resolveObsoleteContinuation(
      Response.json({
        items: [
          {
            id: "obsolete-anchor",
            pages: [{ page_index: 0, rect: { x0: 1, y0: 2, x1: 3, y1: 4 } }],
            preview: "obsolete",
            thread_id: "obsolete-thread",
          },
        ],
        next_cursor: null,
      }),
    );
    await obsoleteContinuation;
  });
  assert.deepEqual(
    anchors.map((anchor) => anchor.id),
    ["current-anchor"],
  );
  queryClient.clear();
});

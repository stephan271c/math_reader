import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import test from "node:test";
import { isDeepStrictEqual } from "node:util";
import { createElement } from "react";
import { act, render, waitFor } from "@testing-library/react";
import {
  QueryClient,
  QueryClientProvider,
  QueryObserver,
  useQuery,
} from "@tanstack/react-query";

import { canonicalThreadId } from "@/lib/chat/canonical-thread-id";
import { removeDeletedThreadFromCache } from "@/lib/chat/threads/destructive-cache";
import type { DrawableHighlightRegion } from "@/lib/pdf/highlights";
import { queryKeys } from "@/lib/query-keys";
import { ActiveThreadHighlightApplicationRuntime } from "./active-thread-selection-highlight-runtime";
import type { ActiveThreadHighlightScope } from "./active-thread-selection-highlight-controller";

const regionA: DrawableHighlightRegion = {
  page_index: 2,
  bbox_2d: [1, 2, 3, 4],
};
const regionB: DrawableHighlightRegion = {
  page_index: 14,
  bbox_2d: [5, 6, 7, 8],
};
const scopeA: ActiveThreadHighlightScope = {
  apiUrl: "http://api.test",
  backendDocumentId: "backend-document-a",
  pageEnd: 8,
  pageStart: 0,
  projectId: "project-1",
  threadId: "thread-1",
  viewerDocumentId: "viewer-document-a",
};
const scopeB: ActiveThreadHighlightScope = {
  ...scopeA,
  backendDocumentId: "backend-document-b",
  pageEnd: 17,
  pageStart: 9,
  viewerDocumentId: "viewer-document-b",
};

test("optimistic loading geometry survives query settlement, errors, and document switches", async () => {
  const clears: string[] = [];
  const replacements: Array<{
    regions: DrawableHighlightRegion[];
    viewerDocumentId: string;
  }> = [];
  const loadFailures: unknown[] = [];
  const readiness = {};
  const clear = () => {
    clears.push("clear");
    return true;
  };
  const replace = (
    viewerDocumentId: string,
    _owner: string,
    regions: DrawableHighlightRegion[],
  ) => {
    replacements.push({ regions, viewerDocumentId });
    return { status: "applied" as const };
  };
  const reportApplyFailure = (error: unknown) => assert.fail(String(error));
  const reportLoadFailure = (error: unknown) => loadFailures.push(error);
  const props = {
    canApplyRegions: true,
    clear,
    optimisticRegionsAvailable: true,
    queryFailure: null,
    readiness,
    regions: [regionA],
    replace,
    reportApplyFailure,
    reportLoadFailure,
    scope: scopeA,
  };

  const view = render(
    createElement(ActiveThreadHighlightApplicationRuntime, props),
  );
  await act(async () => Promise.resolve());
  assert.deepEqual(replacements, [
    { regions: [regionA], viewerDocumentId: "viewer-document-a" },
  ]);

  // Durable success with the same geometry only acknowledges the optimistic
  // copy; it must not recreate an identical annotation owner.
  view.rerender(
    createElement(ActiveThreadHighlightApplicationRuntime, {
      ...props,
      optimisticRegionsAvailable: false,
    }),
  );
  await act(async () => Promise.resolve());
  assert.equal(replacements.length, 1);

  const queryFailure = new Error("durable query unavailable");
  const clearsBeforeFailure = clears.length;
  view.rerender(
    createElement(ActiveThreadHighlightApplicationRuntime, {
      ...props,
      queryFailure: { error: queryFailure },
    }),
  );
  await act(async () => Promise.resolve());
  assert.deepEqual(loadFailures, [queryFailure]);
  assert.equal(clears.length, clearsBeforeFailure);
  assert.equal(replacements.length, 1);

  view.rerender(
    createElement(ActiveThreadHighlightApplicationRuntime, {
      ...props,
      readiness,
      regions: [regionB],
      scope: scopeB,
    }),
  );
  await act(async () => Promise.resolve());
  assert.deepEqual(replacements.at(-1), {
    regions: [regionB],
    viewerDocumentId: "viewer-document-b",
  });
  assert.equal(replacements.length, 2);
  view.unmount();
});

test("unavailable annotations retry only after a readiness event", async () => {
  let replacements = 0;
  const applyFailures: unknown[] = [];
  const clear = () => true;
  const replace = () => {
    replacements += 1;
    return {
      cause: new Error("annotations unavailable"),
      status: "failed" as const,
    };
  };
  const reportApplyFailure = (error: unknown) => applyFailures.push(error);
  const reportLoadFailure = (error: unknown) => assert.fail(String(error));
  const props = {
    canApplyRegions: true,
    clear,
    optimisticRegionsAvailable: true,
    queryFailure: null,
    readiness: {},
    regions: [regionA],
    replace,
    reportApplyFailure,
    reportLoadFailure,
    scope: scopeA,
  };
  const view = render(
    createElement(ActiveThreadHighlightApplicationRuntime, props),
  );
  assert.equal(replacements, 1);
  assert.equal(applyFailures.length, 1);

  await act(async () => {
    window.dispatchEvent(new Event("resize"));
    await Promise.resolve();
  });
  assert.equal(replacements, 1);
  assert.equal(applyFailures.length, 1);

  view.rerender(
    createElement(ActiveThreadHighlightApplicationRuntime, {
      ...props,
      readiness: {},
    }),
  );
  await act(async () => Promise.resolve());
  assert.equal(replacements, 2);
  assert.equal(applyFailures.length, 2);
  view.unmount();
});

test("thread deletion publishes empty query data before removal clears installed geometry", async (t) => {
  const clears: string[] = [];
  const replacements: DrawableHighlightRegion[][] = [];
  let visibleRegions: DrawableHighlightRegion[] = [];
  const queryClient = new QueryClient({
    defaultOptions: { queries: { gcTime: 0, retry: false } },
  });
  const threadId = canonicalThreadId(scopeA.threadId);
  const highlightsKey = queryKeys.threadSelectionHighlights(
    scopeA.apiUrl,
    scopeA.projectId,
    threadId,
    scopeA.backendDocumentId,
    scopeA.pageStart,
    scopeA.pageEnd,
  );
  queryClient.setQueryData(highlightsKey, [regionA]);
  const publishedData: (DrawableHighlightRegion[] | undefined)[] = [];
  const observer = new QueryObserver<DrawableHighlightRegion[]>(queryClient, {
    queryKey: highlightsKey,
    queryFn: async () => [],
    staleTime: Number.POSITIVE_INFINITY,
  });
  const unsubscribeObserver = observer.subscribe((result) => {
    publishedData.push(result.data);
  });
  const clear = () => {
    clears.push("clear");
    visibleRegions = [];
    return true;
  };
  const replace = (
    _viewerDocumentId: string,
    _owner: string,
    regions: DrawableHighlightRegion[],
  ) => {
    replacements.push(regions);
    visibleRegions = [...regions];
    return { status: "applied" as const };
  };
  function QueryBackedHighlightRuntime() {
    const highlights = useQuery({
      queryKey: highlightsKey,
      queryFn: async () => [],
      staleTime: Number.POSITIVE_INFINITY,
    });
    return createElement(ActiveThreadHighlightApplicationRuntime, {
      canApplyRegions: highlights.isSuccess,
      clear,
      optimisticRegionsAvailable: false,
      queryFailure: null,
      readiness: queryClient,
      regions: highlights.data ?? [],
      replace,
      reportApplyFailure: (error: unknown) => assert.fail(String(error)),
      reportLoadFailure: (error: unknown) => assert.fail(String(error)),
      scope: scopeA,
    });
  }
  const view = render(
    createElement(
      QueryClientProvider,
      { client: queryClient },
      createElement(QueryBackedHighlightRuntime),
    ),
  );
  t.after(() => {
    unsubscribeObserver();
    view.unmount();
    queryClient.clear();
  });
  await act(async () => Promise.resolve());
  assert.deepEqual(replacements, [[regionA]]);
  assert.deepEqual(visibleRegions, [regionA]);

  const clearsBeforeDeletion = clears.length;
  const replacementsBeforeDeletion = replacements.length;
  await act(async () => {
    removeDeletedThreadFromCache(queryClient, {
      apiUrl: scopeA.apiUrl,
      projectId: scopeA.projectId,
      threadId,
    });
    assert.equal(queryClient.getQueryState(highlightsKey), undefined);
    await new Promise<void>((resolve) => setTimeout(resolve, 0));
  });
  await waitFor(() =>
    assert.ok(
      replacements
        .slice(replacementsBeforeDeletion)
        .some((regions) => isDeepStrictEqual(regions, [])),
    ),
  );
  assert.ok(publishedData.some((data) => data?.length === 0));
  assert.equal(clears.length, clearsBeforeDeletion);
  assert.deepEqual(visibleRegions, []);

  const replacementsBeforeLateRender = replacements.length;
  view.rerender(
    createElement(
      QueryClientProvider,
      { client: queryClient },
      createElement(QueryBackedHighlightRuntime),
    ),
  );
  await act(async () => Promise.resolve());
  assert.deepEqual(visibleRegions, []);
  assert.equal(
    replacements
      .slice(replacementsBeforeLateRender)
      .some((regions) => regions.length > 0),
    false,
  );
});

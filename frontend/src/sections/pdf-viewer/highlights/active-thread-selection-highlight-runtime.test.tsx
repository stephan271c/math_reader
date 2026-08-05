import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import test from "node:test";
import { createElement } from "react";
import { act, render } from "@testing-library/react";

import type { DrawableHighlightRegion } from "@/lib/pdf/highlights";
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

test("unavailable annotations do not poll and a readiness change retries once", async () => {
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
  await act(
    () =>
      new Promise<void>((resolve) => {
        setTimeout(resolve, 80);
      }),
  );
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

test("query removal clears installed geometry before the selected-thread route settles", async () => {
  const clears: string[] = [];
  const replacements: DrawableHighlightRegion[][] = [];
  const clear = () => {
    clears.push("clear");
    return true;
  };
  const replace = (
    _viewerDocumentId: string,
    _owner: string,
    regions: DrawableHighlightRegion[],
  ) => {
    replacements.push(regions);
    return { status: "applied" as const };
  };
  const props = {
    canApplyRegions: true,
    clear,
    optimisticRegionsAvailable: false,
    queryFailure: null,
    readiness: {},
    regions: [regionA],
    replace,
    reportApplyFailure: (error: unknown) => assert.fail(String(error)),
    reportLoadFailure: (error: unknown) => assert.fail(String(error)),
    scope: scopeA,
  };
  const view = render(
    createElement(ActiveThreadHighlightApplicationRuntime, props),
  );
  await act(async () => Promise.resolve());
  assert.deepEqual(replacements, [[regionA]]);

  const clearsBeforeRemoval = clears.length;
  view.rerender(
    createElement(ActiveThreadHighlightApplicationRuntime, {
      ...props,
      canApplyRegions: false,
      regions: [],
    }),
  );
  await act(async () => Promise.resolve());
  assert.equal(clears.length, clearsBeforeRemoval + 1);
  assert.equal(replacements.length, 1);

  view.rerender(
    createElement(ActiveThreadHighlightApplicationRuntime, {
      ...props,
      regions: [regionB],
    }),
  );
  await act(async () => Promise.resolve());
  assert.deepEqual(replacements, [[regionA], [regionB]]);
  view.unmount();
});

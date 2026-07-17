import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import { test } from "node:test";
import { render } from "@testing-library/react";
import { createElement, memo, useEffect } from "react";

import {
  PdfViewerHighlightRuntimeProviders,
  usePdfViewerHighlightRuntime,
} from "./pdf-viewer-highlight-runtime";

type HighlightRuntimeValue = ReturnType<typeof usePdfViewerHighlightRuntime>;
type HighlightRuntimeMembers = Omit<
  Parameters<typeof PdfViewerHighlightRuntimeProviders>[0],
  "children"
>;

const HighlightRuntimeProbe = memo(function HighlightRuntimeProbe({
  onValue,
}: {
  onValue: (value: HighlightRuntimeValue) => void;
}) {
  const value = usePdfViewerHighlightRuntime();

  useEffect(() => {
    onValue(value);
  }, [onValue, value]);

  return null;
});

function createRuntimeMembers(): HighlightRuntimeMembers {
  const clearDocumentHighlights: HighlightRuntimeMembers["clearDocumentHighlights"] =
    () => true;
  const clearTransientHighlightOwner: HighlightRuntimeMembers["clearTransientHighlightOwner"] =
    () => true;
  return {
    clearDocumentHighlights,
    clearTransientHighlightOwner,
    facade: {
      clearTransientHighlightOwner,
      highlightBackendDocumentRegions: async () => true,
      reserveDocumentHighlightFocus: () => ({ isCurrent: () => true }),
    },
    replaceTransientHighlightOwner: () => ({ status: "applied" }),
    withTransientHighlightsSuspended: async ({ run }) => run(),
  };
}

test("highlight runtime provider changes only with its exposed members", () => {
  const observedValues: HighlightRuntimeValue[] = [];
  const probe = createElement(HighlightRuntimeProbe, {
    onValue: (value) => {
      observedValues.push(value);
    },
  });
  const firstMembers = createRuntimeMembers();
  const view = render(
    createElement(
      PdfViewerHighlightRuntimeProviders,
      {
        ...firstMembers,
      },
      probe,
    ),
  );
  const firstValue = observedValues[0];

  view.rerender(
    createElement(
      PdfViewerHighlightRuntimeProviders,
      {
        ...firstMembers,
      },
      probe,
    ),
  );
  assert.equal(observedValues.length, 1);

  const nextClearDocumentHighlights: HighlightRuntimeMembers["clearDocumentHighlights"] =
    () => false;
  view.rerender(
    createElement(
      PdfViewerHighlightRuntimeProviders,
      {
        ...firstMembers,
        clearDocumentHighlights: nextClearDocumentHighlights,
      },
      probe,
    ),
  );
  assert.equal(observedValues.length, 2);
  assert.notEqual(observedValues[1], firstValue);
  assert.equal(
    observedValues[1]?.clearDocumentHighlights,
    nextClearDocumentHighlights,
  );
});

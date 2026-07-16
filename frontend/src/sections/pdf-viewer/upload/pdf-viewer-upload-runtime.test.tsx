import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import { test } from "node:test";
import { render } from "@testing-library/react";
import { createElement, memo, useEffect } from "react";

import type { PdfViewerUploadContextValue } from "@/sections/pdf-viewer/pdf-viewer-upload-context";
import {
  PdfViewerUploadRuntimeProviders,
  usePdfViewerUploadRuntime,
} from "./pdf-viewer-upload-runtime";

type UploadRuntimeValue = ReturnType<typeof usePdfViewerUploadRuntime>;

const UploadRuntimeProbe = memo(function UploadRuntimeProbe({
  onValue,
}: {
  onValue: (value: UploadRuntimeValue) => void;
}) {
  const value = usePdfViewerUploadRuntime();

  useEffect(() => {
    onValue(value);
  }, [onValue, value]);

  return null;
});

test("upload runtime provider follows the backend ID map identity", () => {
  const observedValues: UploadRuntimeValue[] = [];
  const uploadFacade: PdfViewerUploadContextValue = {
    localUploadRowStateByViewerId: {},
    openLocalDocument: async () => undefined,
    retryUpload: () => undefined,
  };
  const probe = createElement(UploadRuntimeProbe, {
    onValue: (value) => {
      observedValues.push(value);
    },
  });
  const firstBackendIds = { "viewer-temp": "backend-1" };
  const view = render(
    createElement(
      PdfViewerUploadRuntimeProviders,
      {
        localUploadBackendDocumentIds: firstBackendIds,
        uploadFacade,
      },
      probe,
    ),
  );
  const firstValue = observedValues[0];

  view.rerender(
    createElement(
      PdfViewerUploadRuntimeProviders,
      {
        localUploadBackendDocumentIds: firstBackendIds,
        uploadFacade,
      },
      probe,
    ),
  );
  assert.equal(observedValues.length, 1);

  const nextBackendIds = { "viewer-temp": "backend-2" };
  view.rerender(
    createElement(
      PdfViewerUploadRuntimeProviders,
      {
        localUploadBackendDocumentIds: nextBackendIds,
        uploadFacade,
      },
      probe,
    ),
  );
  assert.equal(observedValues.length, 2);
  assert.notEqual(observedValues[1], firstValue);
  assert.equal(
    observedValues[1]?.localUploadBackendDocumentIds,
    nextBackendIds,
  );
});

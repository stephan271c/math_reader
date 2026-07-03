import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import { test } from "node:test";
import { createElement, memo } from "react";
import { render } from "@testing-library/react";

import type { ChatRunContext, CurrentPdfPageContext } from "@/lib/chat-scope";
import { PdfCurrentContext } from "@/sections/pdf-viewer/pdf-current-context";
import type { PdfViewerCurrentContextSnapshot } from "@/sections/pdf-viewer/pdf-viewer-facade-types";
import { useChatRunContext } from "./use-chat-run-context";

test("chat run context reads current PDF snapshot only when callbacks run", () => {
  let snapshot: PdfViewerCurrentContextSnapshot = {
    currentPdfDocumentId: null,
    currentPdfName: null,
    currentPdfPage: null,
  };
  const currentPdfContext = {
    getCurrentPdfContext: () => snapshot,
  };
  let renderCount = 0;
  let buildCurrentRunContext: (() => ChatRunContext) | undefined;

  const Consumer = memo(function Consumer() {
    renderCount += 1;
    buildCurrentRunContext = useChatRunContext({
      projectId: "project-1",
    }).buildCurrentRunContext;
    return null;
  });

  function Harness({ stateVersion }: { stateVersion: number }) {
    void stateVersion;
    return createElement(
      PdfCurrentContext.Provider,
      { value: currentPdfContext },
      createElement(Consumer),
    );
  }

  const view = render(createElement(Harness, { stateVersion: 0 }));

  assert.equal(renderCount, 1);
  const initialBuildCurrentRunContext = buildCurrentRunContext;
  assert.ok(initialBuildCurrentRunContext);
  assert.equal(initialBuildCurrentRunContext().currentPdfDocumentId, null);

  const currentPdfPage: CurrentPdfPageContext = {
    document_id: "doc-1",
    page_index: 2,
    page_number: 3,
  };
  snapshot = {
    currentPdfDocumentId: "doc-1",
    currentPdfName: "Paper.pdf",
    currentPdfPage,
  };
  view.rerender(createElement(Harness, { stateVersion: 1 }));

  assert.equal(renderCount, 1);
  const latestBuildCurrentRunContext = buildCurrentRunContext;
  assert.ok(latestBuildCurrentRunContext);
  assert.deepEqual(latestBuildCurrentRunContext(), {
    agentApiKey: null,
    agentBaseUrl: null,
    agentModel: null,
    agentProvider: null,
    agentReasoningEffort: null,
    currentPdfDocumentId: "doc-1",
    currentPdfName: "Paper.pdf",
    currentPdfPage,
    project_id: "project-1",
    selection: null,
  });
});

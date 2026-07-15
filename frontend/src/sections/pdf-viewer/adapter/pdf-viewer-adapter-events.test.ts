import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import { test } from "node:test";
import { createElement, useCallback, useMemo, type ReactNode } from "react";
import { act, render } from "@testing-library/react";

import type { PdfAnnotationEvent, PdfSelectionChange } from "./types";
import {
  PdfAdapterEventBridgeContext,
  usePdfAdapterEventBridge,
  usePdfAdapterEventBridgeRuntime,
  type PdfAdapterEventBridge,
  type PdfAdapterEventBridgeRuntime,
} from "./pdf-viewer-adapter-events";
import {
  usePdfAdapterAnnotationHandlerRegistration,
  usePdfAdapterSelectionHandlerRegistration,
} from "./pdf-viewer-adapter-handler-registration";

const annotationEvent = {
  documentId: "viewer-doc",
  type: "changed",
} satisfies PdfAnnotationEvent;

const selectionChange = {
  documentId: "viewer-doc",
  hasSelection: false,
  reader: null,
} satisfies PdfSelectionChange;

const fallbackDocumentId = "fallback-doc";

function RuntimeProvider({
  onRuntime,
  render,
}: {
  onRuntime?: (runtime: PdfAdapterEventBridgeRuntime) => void;
  render: (runtime: PdfAdapterEventBridgeRuntime) => ReactNode;
}) {
  const runtime = usePdfAdapterEventBridgeRuntime();
  const eventBridge = useMemo<PdfAdapterEventBridge>(
    () => ({
      registerAnnotationHandler: runtime.registerAnnotationHandler,
      registerSelectionHandler: runtime.registerSelectionHandler,
    }),
    [runtime.registerAnnotationHandler, runtime.registerSelectionHandler],
  );
  onRuntime?.(runtime);
  const providerProps = { value: eventBridge } as {
    children: ReactNode;
    value: PdfAdapterEventBridge;
  };

  return createElement(
    PdfAdapterEventBridgeContext.Provider,
    providerProps,
    render(runtime),
  );
}

function AnnotationRegistration({
  label,
  onEvent,
}: {
  label: string;
  onEvent: (
    label: string,
    event: PdfAnnotationEvent,
    fallbackDocumentId?: string | null,
  ) => void;
}) {
  const { registerAnnotationHandler } = usePdfAdapterEventBridge();
  const handler = useCallback(
    (event: PdfAnnotationEvent, currentFallbackDocumentId?: string | null) => {
      onEvent(label, event, currentFallbackDocumentId);
    },
    [label, onEvent],
  );

  usePdfAdapterAnnotationHandlerRegistration(
    registerAnnotationHandler,
    handler,
  );

  return null;
}

function SelectionRegistration({
  label,
  onChange,
}: {
  label: string;
  onChange: (label: string, change: PdfSelectionChange) => void;
}) {
  const { registerSelectionHandler } = usePdfAdapterEventBridge();
  const handler = useCallback(
    async (change: PdfSelectionChange) => {
      onChange(label, change);
    },
    [label, onChange],
  );

  usePdfAdapterSelectionHandlerRegistration(registerSelectionHandler, handler);

  return null;
}

async function dispatchRuntime(runtime: PdfAdapterEventBridgeRuntime) {
  runtime.handleAnnotationEvent(annotationEvent, fallbackDocumentId);
  await runtime.syncPendingSelection(selectionChange);
}

test("adapter event bridge delivers committed dispatch to the latest registered handlers", async () => {
  const annotationLabels: string[] = [];
  const selectionLabels: string[] = [];
  const runtimeRef: { current?: PdfAdapterEventBridgeRuntime } = {};
  const onAnnotationEvent = (
    label: string,
    event: PdfAnnotationEvent,
    currentFallbackDocumentId?: string | null,
  ) => {
    assert.equal(event, annotationEvent);
    assert.equal(currentFallbackDocumentId, fallbackDocumentId);
    annotationLabels.push(label);
  };
  const onSelectionChange = (label: string, change: PdfSelectionChange) => {
    assert.equal(change, selectionChange);
    selectionLabels.push(label);
  };

  function Harness({ label }: { label: string }) {
    return createElement(RuntimeProvider, {
      onRuntime: (currentRuntime) => {
        runtimeRef.current = currentRuntime;
      },
      render: () =>
        createElement(
          "div",
          null,
          createElement(AnnotationRegistration, {
            label,
            onEvent: onAnnotationEvent,
          }),
          createElement(SelectionRegistration, {
            label,
            onChange: onSelectionChange,
          }),
        ),
    });
  }

  const view = render(createElement(Harness, { label: "first" }));
  const initialRuntime = runtimeRef.current;
  assert.ok(initialRuntime);
  await dispatchRuntime(initialRuntime);

  assert.deepEqual(annotationLabels, ["first"]);
  assert.deepEqual(selectionLabels, ["first"]);

  act(() => {
    view.rerender(createElement(Harness, { label: "second" }));
  });

  const updatedRuntime = runtimeRef.current;
  assert.ok(updatedRuntime);
  await dispatchRuntime(updatedRuntime);

  assert.deepEqual(annotationLabels, ["first", "second"]);
  assert.deepEqual(selectionLabels, ["first", "second"]);
});

test("adapter event bridge clears registered handlers on unmount", async () => {
  const annotationLabels: string[] = [];
  const selectionLabels: string[] = [];
  const runtimeRef: { current?: PdfAdapterEventBridgeRuntime } = {};

  function Harness() {
    return createElement(RuntimeProvider, {
      onRuntime: (currentRuntime) => {
        runtimeRef.current = currentRuntime;
      },
      render: () =>
        createElement(
          "div",
          null,
          createElement(AnnotationRegistration, {
            label: "mounted",
            onEvent: (label) => annotationLabels.push(label),
          }),
          createElement(SelectionRegistration, {
            label: "mounted",
            onChange: (label) => selectionLabels.push(label),
          }),
        ),
    });
  }

  const view = render(createElement(Harness));
  const runtime = runtimeRef.current;
  assert.ok(runtime);
  await dispatchRuntime(runtime);

  assert.deepEqual(annotationLabels, ["mounted"]);
  assert.deepEqual(selectionLabels, ["mounted"]);

  view.unmount();

  runtime.handleAnnotationEvent(annotationEvent);
  await runtime.syncPendingSelection(selectionChange);

  assert.deepEqual(annotationLabels, ["mounted"]);
  assert.deepEqual(selectionLabels, ["mounted"]);
});

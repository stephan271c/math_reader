import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import test from "node:test";
import { createElement, useCallback, useMemo, type ReactNode } from "react";
import { act, render } from "@testing-library/react";

import type { PdfAnnotationEvent, PdfSelectionEvent } from "./types";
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
const selectionEvent = {
  documentId: "viewer-doc",
  hasSelection: false,
  revision: 1,
  type: "change",
} satisfies PdfSelectionEvent;

function RuntimeProvider({
  onRuntime,
  children,
}: {
  onRuntime: (runtime: PdfAdapterEventBridgeRuntime) => void;
  children?: ReactNode;
}) {
  const runtime = usePdfAdapterEventBridgeRuntime();
  const bridge = useMemo<PdfAdapterEventBridge>(
    () => ({
      registerAnnotationHandler: runtime.registerAnnotationHandler,
      registerSelectionEventHandler: runtime.registerSelectionEventHandler,
    }),
    [runtime.registerAnnotationHandler, runtime.registerSelectionEventHandler],
  );
  onRuntime(runtime);
  return createElement(
    PdfAdapterEventBridgeContext.Provider,
    { value: bridge },
    children,
  );
}

function Registrations({
  label,
  onAnnotation,
  onSelection,
}: {
  label: string;
  onAnnotation: (label: string) => void;
  onSelection: (label: string) => void;
}) {
  const { registerAnnotationHandler, registerSelectionEventHandler } =
    usePdfAdapterEventBridge();
  const annotationHandler = useCallback(
    () => onAnnotation(label),
    [label, onAnnotation],
  );
  const selectionHandler = useCallback(
    () => onSelection(label),
    [label, onSelection],
  );
  usePdfAdapterAnnotationHandlerRegistration(
    registerAnnotationHandler,
    annotationHandler,
  );
  usePdfAdapterSelectionHandlerRegistration(
    registerSelectionEventHandler,
    selectionHandler,
  );
  return null;
}

test("event bridge dispatches to the latest committed handlers", () => {
  const annotations: string[] = [];
  const selections: string[] = [];
  let runtime: PdfAdapterEventBridgeRuntime | undefined;

  function Harness({ label }: { label: string }) {
    return createElement(
      RuntimeProvider,
      { onRuntime: (value) => (runtime = value) },
      createElement(Registrations, {
        label,
        onAnnotation: (value) => annotations.push(value),
        onSelection: (value) => selections.push(value),
      }),
    );
  }

  const view = render(createElement(Harness, { label: "first" }));
  assert.ok(runtime);
  act(() => {
    runtime!.handleAnnotationEvent(annotationEvent);
    runtime!.handleSelectionEvent(selectionEvent);
  });
  assert.deepEqual(annotations, ["first"]);
  assert.deepEqual(selections, ["first"]);

  view.rerender(createElement(Harness, { label: "second" }));
  act(() => {
    runtime!.handleAnnotationEvent(annotationEvent);
    runtime!.handleSelectionEvent(selectionEvent);
  });
  assert.deepEqual(annotations, ["first", "second"]);
  assert.deepEqual(selections, ["first", "second"]);
});

test("event bridge unregisters handlers on unmount", () => {
  const annotations: string[] = [];
  const selections: string[] = [];
  let runtime: PdfAdapterEventBridgeRuntime | undefined;
  const view = render(
    createElement(
      RuntimeProvider,
      { onRuntime: (value) => (runtime = value) },
      createElement(Registrations, {
        label: "mounted",
        onAnnotation: (value) => annotations.push(value),
        onSelection: (value) => selections.push(value),
      }),
    ),
  );
  assert.ok(runtime);
  view.unmount();
  runtime.handleAnnotationEvent(annotationEvent);
  runtime.handleSelectionEvent(selectionEvent);
  assert.deepEqual(annotations, []);
  assert.deepEqual(selections, []);
});

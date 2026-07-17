import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import test from "node:test";
import { act, render, waitFor } from "@testing-library/react";
import { createElement, useEffect } from "react";

import type { DocumentChatAnchorRead } from "@/lib/api/backend";
import type { PositionedChatAnchor } from "@/lib/pdf/chat-anchor-positioning";
import type {
  PdfViewerLayoutElementOptions,
  PdfViewerLayoutElements,
} from "@/sections/pdf-viewer/pdf-viewer-geometry-types";
import { triggerResize } from "@/test/dom-test-setup";
import {
  useChatAnchorPositions,
  type UseChatAnchorPositionsOptions,
} from "./use-chat-anchor-positions";

type ElementBox = {
  left: number;
  top: number;
  width: number;
  height: number;
};

function anchorFixture(id = "anchor-1"): DocumentChatAnchorRead {
  return {
    id,
    document_id: "backend-doc-1",
    thread_id: `thread-${id}`,
    message_id: null,
    pages: [
      {
        page_index: 0,
        rects: [{ x0: 1, y0: 1, x1: 5, y1: 5 }],
      },
    ],
    selected_text: "A selected theorem statement",
    selection_index: 0,
    sentence_indices: null,
    source_offsets: null,
    created_at: "2026-05-25T00:00:00Z",
    updated_at: "2026-05-25T00:00:00Z",
  };
}

function domRectFromBox(box: ElementBox): DOMRect {
  return {
    x: box.left,
    y: box.top,
    left: box.left,
    top: box.top,
    width: box.width,
    height: box.height,
    right: box.left + box.width,
    bottom: box.top + box.height,
    toJSON: () => box,
  } as DOMRect;
}

function installElementBox(element: HTMLElement, initialBox: ElementBox) {
  let box = initialBox;

  Object.defineProperties(element, {
    offsetWidth: {
      configurable: true,
      get: () => box.width,
    },
    offsetHeight: {
      configurable: true,
      get: () => box.height,
    },
    getBoundingClientRect: {
      configurable: true,
      value: () => domRectFromBox(box),
    },
  });

  return (nextBox: Partial<ElementBox>) => {
    box = { ...box, ...nextBox };
  };
}

function createLayoutFixture({
  available = true,
}: {
  available?: boolean;
} = {}) {
  const viewportElement = document.createElement("div");
  const scrollerElement = document.createElement("div");
  const mutationParent = document.createElement("div");
  const mutationTarget = document.createElement("div");
  mutationParent.append(mutationTarget);
  document.body.append(mutationParent);

  const setViewportBox = installElementBox(viewportElement, {
    left: 0,
    top: 0,
    width: 300,
    height: 200,
  });
  const setScrollerBox = installElementBox(scrollerElement, {
    left: 10,
    top: 20,
    width: 260,
    height: 500,
  });

  viewportElement.append(scrollerElement);
  mutationTarget.append(viewportElement);

  const layoutElements = {
    viewportElement,
    scrollerElement,
  };
  let currentLayoutElements: PdfViewerLayoutElements | null = available
    ? layoutElements
    : null;
  const layoutRequests: PdfViewerLayoutElementOptions[] = [];

  return {
    get currentLayoutElements() {
      return currentLayoutElements;
    },
    set currentLayoutElements(
      nextLayoutElements: PdfViewerLayoutElements | null,
    ) {
      currentLayoutElements = nextLayoutElements;
    },
    getViewerLayoutElements: (options?: PdfViewerLayoutElementOptions) => {
      layoutRequests.push(options ?? {});
      if (!options?.forceRescan && options?.cachedElements) {
        return options.cachedElements;
      }
      return currentLayoutElements;
    },
    getViewerLayoutMutationTarget: () => mutationParent.firstChild,
    layoutElements,
    layoutRequests,
    mutationParent,
    mutationTarget,
    viewportElement,
    scrollerElement,
    setViewportBox,
    setScrollerBox,
  };
}

function HookHarness({
  onPositions,
  options,
}: {
  onPositions?: (positions: PositionedChatAnchor[]) => void;
  options: UseChatAnchorPositionsOptions;
}) {
  const { overlayRef, positions } = useChatAnchorPositions(options);

  useEffect(() => {
    onPositions?.(positions);
  }, [onPositions, positions]);

  return createElement(
    "div",
    {
      "data-testid": "overlay",
      ref: overlayRef,
    },
    positions.map((position) =>
      createElement("output", {
        "data-testid": "position",
        "data-left": String(position.left),
        "data-top": String(position.top),
        key: position.id,
      }),
    ),
  );
}

function createHookOptions({
  activeBackendDocumentId = "backend-doc-1",
  activeViewerDocumentId = "viewer-doc-1",
  anchors = [anchorFixture()],
  events = [],
  layout,
  onPageRect,
  onSubscribe,
}: {
  activeBackendDocumentId?: string | null;
  activeViewerDocumentId?: string | null;
  anchors?: DocumentChatAnchorRead[];
  events?: string[];
  layout: ReturnType<typeof createLayoutFixture>;
  onPageRect?: (documentId: string) => void;
  onSubscribe?: (documentId: string, listener: () => void) => void;
}): UseChatAnchorPositionsOptions {
  return {
    activeBackendDocumentId,
    activeViewerDocumentId,
    anchors,
    getPageRectContentPosition: (documentId, _pageIndex, _rect) => {
      onPageRect?.(documentId);
      return {
        origin: { x: 70, y: 60 },
        size: { width: 20, height: 20 },
      };
    },
    getPageContentBounds: () => null,
    getViewerLayoutElements: layout.getViewerLayoutElements,
    getViewerLayoutMutationTarget: layout.getViewerLayoutMutationTarget,
    subscribeToPdfViewportChanges: (documentId, listener) => {
      events.push("subscribe");
      onSubscribe?.(documentId, listener);
      return () => {
        events.push("unsubscribe");
      };
    },
  };
}

async function waitForAnimationFrame() {
  await act(async () => {
    await new Promise((resolve) => setTimeout(resolve, 0));
  });
}

test("hides anchors and warns once when viewer layout elements are missing", async () => {
  const layout = createLayoutFixture({ available: false });
  const positionPublications: PositionedChatAnchor[][] = [];
  const warnMessages: unknown[][] = [];
  const originalWarn = console.warn;
  console.warn = (...message: unknown[]) => {
    warnMessages.push(message);
  };

  try {
    const view = render(
      createElement(HookHarness, {
        onPositions: (positions) => {
          positionPublications.push(positions);
        },
        options: createHookOptions({ layout }),
      }),
    );
    installElementBox(view.getByTestId("overlay"), {
      left: 0,
      top: 0,
      width: 300,
      height: 200,
    });

    await waitFor(() => {
      assert.equal(warnMessages.length, 1);
    });
    assert.equal(view.queryAllByTestId("position").length, 0);

    act(() => {
      window.dispatchEvent(new Event("resize"));
    });
    await waitForAnimationFrame();

    assert.equal(warnMessages.length, 1);
    assert.equal(view.queryAllByTestId("position").length, 0);
    assert.equal(positionPublications.length, 1);
  } finally {
    console.warn = originalWarn;
  }
});

test("hides positions when backend scope changes under the same viewer document", async () => {
  const layout = createLayoutFixture();
  const positionedDocumentIds: string[] = [];
  const subscribedDocumentIds: string[] = [];
  const view = render(
    createElement(HookHarness, {
      options: createHookOptions({
        activeBackendDocumentId: "backend-doc-1",
        activeViewerDocumentId: "viewer-doc-1",
        layout,
        onPageRect: (documentId) => {
          positionedDocumentIds.push(documentId);
        },
        onSubscribe: (documentId) => {
          subscribedDocumentIds.push(documentId);
        },
      }),
    }),
  );
  installElementBox(view.getByTestId("overlay"), {
    left: 0,
    top: 0,
    width: 300,
    height: 200,
  });

  await waitFor(() => {
    assert.equal(view.queryAllByTestId("position").length, 1);
  });

  view.rerender(
    createElement(HookHarness, {
      options: createHookOptions({
        activeBackendDocumentId: "backend-doc-2",
        activeViewerDocumentId: "viewer-doc-1",
        anchors: [anchorFixture("anchor-2")],
        layout,
        onPageRect: (documentId) => {
          positionedDocumentIds.push(documentId);
        },
        onSubscribe: (documentId) => {
          subscribedDocumentIds.push(documentId);
        },
      }),
    }),
  );

  assert.equal(view.queryAllByTestId("position").length, 0);
  await waitFor(() => {
    assert.equal(view.queryAllByTestId("position").length, 1);
    assert.equal(positionedDocumentIds.at(-1), "viewer-doc-1");
    assert.equal(subscribedDocumentIds.at(-1), "viewer-doc-1");
  });
});

test("rescans layout after mutations and positions anchors once layout appears", async () => {
  const layout = createLayoutFixture({ available: false });
  const view = render(
    createElement(HookHarness, {
      options: createHookOptions({ layout }),
    }),
  );
  installElementBox(view.getByTestId("overlay"), {
    left: 0,
    top: 0,
    width: 300,
    height: 200,
  });

  assert.equal(view.queryAllByTestId("position").length, 0);

  act(() => {
    layout.currentLayoutElements = layout.layoutElements;
    layout.mutationTarget.setAttribute("data-ready", "true");
  });

  await waitFor(() => {
    const position = view.getByTestId("position");
    assert.equal(position.getAttribute("data-left"), "106");
    assert.equal(position.getAttribute("data-top"), "80");
  });
  assert.ok(
    layout.layoutRequests.some((request) => request.forceRescan === true),
  );
});

test("rebinds layout mutation observation when the viewer replaces its mutation target", async () => {
  const layout = createLayoutFixture({ available: false });
  const replacementTarget = document.createElement("div");
  const replacementViewport = document.createElement("div");
  const replacementScroller = document.createElement("div");
  installElementBox(replacementViewport, {
    left: 0,
    top: 0,
    width: 300,
    height: 200,
  });
  installElementBox(replacementScroller, {
    left: 10,
    top: 20,
    width: 260,
    height: 500,
  });
  replacementViewport.append(replacementScroller);
  replacementTarget.append(replacementViewport);
  const view = render(
    createElement(HookHarness, {
      options: createHookOptions({ layout }),
    }),
  );
  installElementBox(view.getByTestId("overlay"), {
    left: 0,
    top: 0,
    width: 300,
    height: 200,
  });

  act(() => {
    layout.currentLayoutElements = {
      scrollerElement: replacementScroller,
      viewportElement: replacementViewport,
    };
    layout.mutationParent.replaceChild(
      replacementTarget,
      layout.mutationTarget,
    );
  });
  await waitFor(() => {
    assert.ok(
      layout.layoutRequests.some((request) => request.forceRescan === true),
    );
  });

  await waitFor(() => {
    assert.equal(view.queryAllByTestId("position").length, 1);
  });
});

test("recomputes positions after resize and PDF viewport notifications", async () => {
  const layout = createLayoutFixture();
  const { scrollerElement, setScrollerBox } = layout;
  let viewportListener: (() => void) | null = null;
  const view = render(
    createElement(HookHarness, {
      options: createHookOptions({
        layout,
        onSubscribe: (_documentId, listener) => {
          viewportListener = listener;
        },
      }),
    }),
  );
  installElementBox(view.getByTestId("overlay"), {
    left: 0,
    top: 0,
    width: 300,
    height: 200,
  });

  await waitFor(() => {
    assert.equal(view.getByTestId("position").getAttribute("data-left"), "106");
  });

  act(() => {
    setScrollerBox({ left: 40 });
    triggerResize(scrollerElement);
  });

  await waitFor(() => {
    assert.equal(view.getByTestId("position").getAttribute("data-left"), "136");
  });

  act(() => {
    setScrollerBox({ left: 70 });
    viewportListener?.();
  });

  await waitFor(() => {
    assert.equal(view.getByTestId("position").getAttribute("data-left"), "166");
  });
});

test("cleanup unsubscribes and cancels pending recomputes", async () => {
  const layout = createLayoutFixture();
  const { scrollerElement } = layout;
  const events: string[] = [];
  let pageRectCalls = 0;
  const view = render(
    createElement(HookHarness, {
      options: createHookOptions({
        events,
        layout,
        onPageRect: () => {
          pageRectCalls += 1;
        },
      }),
    }),
  );
  const overlay = view.getByTestId("overlay");
  installElementBox(overlay, {
    left: 0,
    top: 0,
    width: 300,
    height: 200,
  });

  view.unmount();
  await waitForAnimationFrame();

  act(() => {
    triggerResize(scrollerElement);
    window.dispatchEvent(new Event("resize"));
  });
  await waitForAnimationFrame();

  assert.deepEqual(events, ["subscribe", "unsubscribe"]);
  assert.equal(pageRectCalls, 0);
});

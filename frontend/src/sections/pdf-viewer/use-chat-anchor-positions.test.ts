import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import test from "node:test";
import { act, render, waitFor } from "@testing-library/react";
import { createElement, useEffect, type RefObject } from "react";

import type { DocumentChatAnchorRead } from "@/lib/backend-api";
import type { PositionedChatAnchor } from "@/lib/pdf-chat-anchor-positioning";
import { triggerResize } from "@/test/dom-test-setup";
import {
  useChatAnchorPositions,
  type UseChatAnchorPositionsOptions,
} from "./use-chat-anchor-positions";

type ViewerRef = UseChatAnchorPositionsOptions["viewerRef"];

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
    sentence_indices: null,
    source_offsets: null,
    created_at: "2026-05-25T00:00:00Z",
    updated_at: "2026-05-25T00:00:00Z",
  };
}

function createRef<T>(current: T): RefObject<T> {
  return { current };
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

function createEmbedPdfContainer() {
  const container = document.createElement("div");
  const shadowRoot = container.attachShadow({ mode: "open" });
  const documentContent = document.createElement("div");
  documentContent.id = "document-content";
  shadowRoot.append(documentContent);
  document.body.append(container);

  return { container, documentContent };
}

function appendLayoutElements(documentContent: HTMLElement) {
  const viewportElement = document.createElement("div");
  viewportElement.style.overflow = "auto";
  const scrollerElement = document.createElement("div");
  scrollerElement.style.position = "relative";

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
  documentContent.append(viewportElement);

  return {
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
  anchors = [anchorFixture()],
  container,
  events = [],
  onPageRect,
  onSubscribe,
}: {
  anchors?: DocumentChatAnchorRead[];
  container: HTMLElement;
  events?: string[];
  onPageRect?: () => void;
  onSubscribe?: (listener: () => void) => void;
}): UseChatAnchorPositionsOptions {
  return {
    activeDocumentId: "viewer-doc-1",
    anchors,
    viewerRef: createRef({ container }) as ViewerRef,
    getPageRectContentPosition: (_documentId, _pageIndex, _rect) => {
      onPageRect?.();
      return {
        origin: { x: 70, y: 60 },
        size: { width: 20, height: 20 },
      };
    },
    getPageContentBounds: () => null,
    subscribeToPdfViewportChanges: (_documentId, listener) => {
      events.push("subscribe");
      onSubscribe?.(listener);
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

test("hides anchors and warns once when EmbedPDF layout elements are missing", async () => {
  const { container } = createEmbedPdfContainer();
  const warnMessages: unknown[][] = [];
  const originalWarn = console.warn;
  console.warn = (...message: unknown[]) => {
    warnMessages.push(message);
  };

  try {
    const view = render(
      createElement(HookHarness, {
        options: createHookOptions({ container }),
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
  } finally {
    console.warn = originalWarn;
  }
});

test("rescans layout after mutations and positions anchors once layout appears", async () => {
  const { container, documentContent } = createEmbedPdfContainer();
  const view = render(
    createElement(HookHarness, {
      options: createHookOptions({ container }),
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
    appendLayoutElements(documentContent);
  });

  await waitFor(() => {
    const position = view.getByTestId("position");
    assert.equal(position.getAttribute("data-left"), "106");
    assert.equal(position.getAttribute("data-top"), "80");
  });
});

test("recomputes positions after resize and PDF viewport notifications", async () => {
  const { container, documentContent } = createEmbedPdfContainer();
  const { scrollerElement, setScrollerBox } =
    appendLayoutElements(documentContent);
  let viewportListener: (() => void) | null = null;
  const view = render(
    createElement(HookHarness, {
      options: createHookOptions({
        container,
        onSubscribe: (listener) => {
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
  const { container, documentContent } = createEmbedPdfContainer();
  const { scrollerElement } = appendLayoutElements(documentContent);
  const events: string[] = [];
  let pageRectCalls = 0;
  const view = render(
    createElement(HookHarness, {
      options: createHookOptions({
        container,
        events,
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

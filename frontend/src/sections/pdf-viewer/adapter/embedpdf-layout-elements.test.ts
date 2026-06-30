import "@/test/dom-test-setup";

import test from "node:test";
import assert from "node:assert/strict";

import {
  getEmbedPdfLayoutElements,
  getEmbedPdfLayoutMutationTarget,
} from "./embedpdf-layout-elements";

function installElementSize(
  element: HTMLElement,
  width: number,
  height: number,
) {
  Object.defineProperties(element, {
    offsetWidth: {
      configurable: true,
      get: () => width,
    },
    offsetHeight: {
      configurable: true,
      get: () => height,
    },
  });
}

function appendCandidate({
  parent,
  position = "static",
  size,
  overflow = "visible",
}: {
  parent: HTMLElement;
  position?: string;
  size: { width: number; height: number };
  overflow?: string;
}) {
  const element = document.createElement("div");
  element.style.overflow = overflow;
  element.style.position = position;
  installElementSize(element, size.width, size.height);
  parent.append(element);
  return element;
}

function createEmbedPdfContainer() {
  const container = document.createElement("div");
  const shadowRoot = container.attachShadow({ mode: "open" });
  const documentContent = document.createElement("div");
  documentContent.id = "document-content";
  shadowRoot.append(documentContent);
  document.body.append(container);

  return { container, documentContent, shadowRoot };
}

test("finds the largest scrollable viewport and relative scroller inside document content", () => {
  const { container, documentContent } = createEmbedPdfContainer();
  appendCandidate({
    parent: documentContent,
    overflow: "auto",
    size: { width: 100, height: 100 },
  });
  const viewportElement = appendCandidate({
    parent: documentContent,
    overflow: "scroll",
    size: { width: 300, height: 200 },
  });
  appendCandidate({
    parent: viewportElement,
    position: "relative",
    size: { width: 10, height: 10 },
  });
  const scrollerElement = appendCandidate({
    parent: viewportElement,
    position: "relative",
    size: { width: 260, height: 500 },
  });

  assert.deepEqual(getEmbedPdfLayoutElements(container), {
    viewportElement,
    scrollerElement,
  });
});

test("reuses connected cached elements unless a rescan is forced", () => {
  const { container, documentContent } = createEmbedPdfContainer();
  const cachedViewport = appendCandidate({
    parent: documentContent,
    overflow: "auto",
    size: { width: 100, height: 100 },
  });
  const cachedScroller = appendCandidate({
    parent: cachedViewport,
    position: "relative",
    size: { width: 100, height: 100 },
  });
  const nextViewport = appendCandidate({
    parent: documentContent,
    overflow: "auto",
    size: { width: 300, height: 200 },
  });
  const nextScroller = appendCandidate({
    parent: nextViewport,
    position: "relative",
    size: { width: 300, height: 200 },
  });
  const cachedElements = {
    viewportElement: cachedViewport,
    scrollerElement: cachedScroller,
  };

  assert.equal(
    getEmbedPdfLayoutElements(container, { cachedElements })?.viewportElement,
    cachedViewport,
  );
  assert.deepEqual(
    getEmbedPdfLayoutElements(container, {
      cachedElements,
      forceRescan: true,
    }),
    {
      viewportElement: nextViewport,
      scrollerElement: nextScroller,
    },
  );
});

test("returns the document content element as the layout mutation target", () => {
  const { container, documentContent } = createEmbedPdfContainer();

  assert.equal(getEmbedPdfLayoutMutationTarget(container), documentContent);
});

test("falls back to the shadow root as mutation target before document content exists", () => {
  const container = document.createElement("div");
  const shadowRoot = container.attachShadow({ mode: "open" });

  assert.equal(getEmbedPdfLayoutMutationTarget(container), shadowRoot);
});

import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import test from "node:test";

import {
  EMBEDPDF_PAGE_COLOR_STYLE_ID,
  EMBEDPDF_PAGE_DARK_FILTER,
  EMBEDPDF_PAGE_BASE_RENDER_SELECTOR,
  EMBEDPDF_PAGE_SURFACE_SELECTOR,
  EMBEDPDF_PAGE_TILE_RENDER_SELECTOR,
  removeEmbedPdfPageColorMode,
  setEmbedPdfPageColorMode,
} from "./embedpdf-page-color-mode";

function createViewerContainer() {
  const container = document.createElement("embedpdf-container");
  const shadowRoot = container.attachShadow({ mode: "open" });
  document.body.append(container);
  return { container, shadowRoot };
}

function appendImageLayer(parent: ParentNode, layerName: string) {
  const layer = document.createElement("div");
  layer.dataset.layer = layerName;
  const image = document.createElement("img");
  layer.append(image);
  parent.append(layer);
  return image;
}

function appendInstalledPageDom(shadowRoot: ShadowRoot) {
  const documentContent = document.createElement("div");
  documentContent.id = "document-content";
  const page = document.createElement("div");
  page.style.position = "absolute";
  page.style.transformOrigin = "0 0";
  page.style.backgroundColor = "#fff";
  const pagePointerProvider = document.createElement("div");
  pagePointerProvider.style.position = "relative";

  const baseRender = document.createElement("img");
  baseRender.style.pointerEvents = "none";
  baseRender.style.width = "100%";
  baseRender.style.height = "100%";
  pagePointerProvider.append(baseRender);

  const tilingLayer = document.createElement("div");
  tilingLayer.style.pointerEvents = "none";
  const tiles = Array.from({ length: 2 }, () => {
    const tile = document.createElement("img");
    tile.style.position = "absolute";
    tile.style.display = "block";
    tilingLayer.append(tile);
    return tile;
  });
  pagePointerProvider.append(tilingLayer);

  const unfilteredImages = [
    appendImageLayer(pagePointerProvider, "selection"),
    appendImageLayer(pagePointerProvider, "search"),
    appendImageLayer(pagePointerProvider, "annotation"),
    appendImageLayer(pagePointerProvider, "stamp"),
    appendImageLayer(pagePointerProvider, "signature"),
  ];
  page.append(pagePointerProvider);
  documentContent.append(page);
  const coloredDecoy = document.createElement("div");
  coloredDecoy.style.position = "absolute";
  coloredDecoy.style.transformOrigin = "0 0";
  coloredDecoy.style.backgroundColor = "rgb(239, 68, 68)";
  documentContent.append(coloredDecoy);
  shadowRoot.append(documentContent);
  const toolbarImage = appendImageLayer(shadowRoot, "ui");

  return {
    baseRender,
    coloredDecoy,
    page,
    tiles,
    toolbarImage,
    unfilteredImages,
  };
}

test("locks the installed EmbedPDF page DOM and excludes interaction and UI images", () => {
  const { container, shadowRoot } = createViewerContainer();
  const dom = appendInstalledPageDom(shadowRoot);

  assert.deepEqual(
    Array.from(shadowRoot.querySelectorAll(EMBEDPDF_PAGE_SURFACE_SELECTOR)),
    [dom.page],
  );
  assert.equal(
    Array.from(
      shadowRoot.querySelectorAll(EMBEDPDF_PAGE_SURFACE_SELECTOR),
    ).includes(dom.coloredDecoy),
    false,
  );
  assert.deepEqual(
    Array.from(shadowRoot.querySelectorAll(EMBEDPDF_PAGE_BASE_RENDER_SELECTOR)),
    [dom.baseRender],
  );
  assert.deepEqual(
    Array.from(shadowRoot.querySelectorAll(EMBEDPDF_PAGE_TILE_RENDER_SELECTOR)),
    dom.tiles,
  );
  const filtered = new Set([
    ...shadowRoot.querySelectorAll(EMBEDPDF_PAGE_BASE_RENDER_SELECTOR),
    ...shadowRoot.querySelectorAll(EMBEDPDF_PAGE_TILE_RENDER_SELECTOR),
  ]);
  for (const image of [...dom.unfilteredImages, dom.toolbarImage]) {
    assert.equal(filtered.has(image), false);
  }

  setEmbedPdfPageColorMode(container, "dark");
  setEmbedPdfPageColorMode(container, "dark");

  const styles = shadowRoot.querySelectorAll<HTMLStyleElement>(
    `style#${EMBEDPDF_PAGE_COLOR_STYLE_ID}`,
  );
  assert.equal(styles.length, 1);
  assert.equal(styles[0]?.media, "screen");
  const css = styles[0]?.textContent ?? "";
  assert.match(css, /#document-content/);
  assert.match(css, /PagePointerProvider|position: relative/);
  assert.match(css, /background-color: var\(--ep-background-app, #111827\)/);
  assert.match(
    css,
    new RegExp(EMBEDPDF_PAGE_DARK_FILTER.replace(/[()]/g, "\\$&")),
  );
  assert.doesNotMatch(css, /#document-content img\s*\{/);
  assert.doesNotMatch(css, /annotation|selection|search|stamp|signature/);
});

test("light mode and disposal remove every owned style without observers", () => {
  const { container, shadowRoot } = createViewerContainer();
  setEmbedPdfPageColorMode(container, "dark");
  const duplicate = document.createElement("style");
  duplicate.id = EMBEDPDF_PAGE_COLOR_STYLE_ID;
  shadowRoot.append(duplicate);

  setEmbedPdfPageColorMode(container, "dark");
  assert.equal(
    shadowRoot.querySelectorAll(`style#${EMBEDPDF_PAGE_COLOR_STYLE_ID}`).length,
    1,
  );

  setEmbedPdfPageColorMode(container, "light");
  assert.equal(shadowRoot.getElementById(EMBEDPDF_PAGE_COLOR_STYLE_ID), null);
  setEmbedPdfPageColorMode(container, "dark");
  removeEmbedPdfPageColorMode(container);
  assert.equal(shadowRoot.getElementById(EMBEDPDF_PAGE_COLOR_STYLE_ID), null);
});

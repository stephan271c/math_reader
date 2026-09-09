import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import test from "node:test";
import type { EmbedPdfContainer } from "@embedpdf/react-pdf-viewer";

import { EMBEDPDF_PAGE_COLOR_STYLE_ID } from "./embedpdf-page-color-mode";
import { EmbedPdfColorModeController } from "./embedpdf-color-mode-controller";

function createContainer() {
  const element = document.createElement("embedpdf-container");
  const shadowRoot = element.attachShadow({ mode: "open" });
  const themes: unknown[] = [];
  const container = Object.assign(element, {
    setTheme: (theme: unknown) => themes.push(theme),
  }) as unknown as EmbedPdfContainer;
  document.body.append(container);
  return { container, shadowRoot, themes };
}

function trackRemovals(style: HTMLStyleElement): () => number {
  const remove = style.remove.bind(style);
  let count = 0;
  style.remove = () => {
    count += 1;
    remove();
  };
  return () => count;
}

test("synchronizes exact themes idempotently and owns one page style", () => {
  const colorModeController = new EmbedPdfColorModeController();
  const first = createContainer();

  colorModeController.sync(first.container, "dark");
  const initialStyle = first.shadowRoot.getElementById(
    EMBEDPDF_PAGE_COLOR_STYLE_ID,
  );
  assert.ok(initialStyle);
  colorModeController.sync(first.container, "dark");
  assert.equal(
    first.shadowRoot.querySelectorAll(`style#${EMBEDPDF_PAGE_COLOR_STYLE_ID}`)
      .length,
    1,
  );
  assert.equal(
    first.shadowRoot.getElementById(EMBEDPDF_PAGE_COLOR_STYLE_ID),
    initialStyle,
  );

  colorModeController.sync(first.container, "light");
  assert.deepEqual(first.themes, [
    { preference: "dark" },
    { preference: "light" },
  ]);
  assert.equal(
    first.shadowRoot.getElementById(EMBEDPDF_PAGE_COLOR_STYLE_ID),
    null,
  );

  colorModeController.sync(first.container, "dark");
  assert.deepEqual(first.themes, [
    { preference: "dark" },
    { preference: "light" },
    { preference: "dark" },
  ]);
  assert.equal(
    first.shadowRoot.querySelectorAll(`style#${EMBEDPDF_PAGE_COLOR_STYLE_ID}`)
      .length,
    1,
  );
});

test("cleans replaced and disposed containers once without stale writes", () => {
  const colorModeController = new EmbedPdfColorModeController();
  const first = createContainer();
  const second = createContainer();

  colorModeController.sync(first.container, "dark");
  const firstStyle = first.shadowRoot.getElementById(
    EMBEDPDF_PAGE_COLOR_STYLE_ID,
  );
  assert.ok(firstStyle instanceof window.HTMLStyleElement);
  const firstRemovalCount = trackRemovals(firstStyle);

  colorModeController.sync(second.container, "dark");
  assert.equal(
    first.shadowRoot.getElementById(EMBEDPDF_PAGE_COLOR_STYLE_ID),
    null,
  );
  assert.equal(firstRemovalCount(), 1);
  assert.deepEqual(first.themes, [{ preference: "dark" }]);
  assert.deepEqual(second.themes, [{ preference: "dark" }]);

  colorModeController.sync(second.container, "light");
  colorModeController.sync(second.container, "dark");
  const secondStyle = second.shadowRoot.getElementById(
    EMBEDPDF_PAGE_COLOR_STYLE_ID,
  );
  assert.ok(secondStyle instanceof window.HTMLStyleElement);
  const secondRemovalCount = trackRemovals(secondStyle);

  colorModeController.dispose();
  assert.equal(
    second.shadowRoot.getElementById(EMBEDPDF_PAGE_COLOR_STYLE_ID),
    null,
  );
  assert.equal(secondRemovalCount(), 1);
  colorModeController.dispose();
  assert.equal(firstRemovalCount(), 1);
  assert.equal(secondRemovalCount(), 1);
  assert.deepEqual(first.themes, [{ preference: "dark" }]);
  assert.deepEqual(second.themes, [
    { preference: "dark" },
    { preference: "light" },
    { preference: "dark" },
  ]);
});

import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import test from "node:test";
import type { EmbedPdfContainer } from "@embedpdf/react-pdf-viewer";

import { EMBEDPDF_PAGE_COLOR_STYLE_ID } from "./embedpdf-page-color-mode";
import { EmbedPdfViewerPresentation } from "./embedpdf-viewer-presentation";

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

test("synchronizes initial and later themes without replacing viewer state", () => {
  const presentation = new EmbedPdfViewerPresentation();
  const first = createContainer();
  const activeDocument = { id: "document-a", page: 7 };
  const annotationAutosave = { dirty: true };

  presentation.sync(first.container, "dark");
  presentation.sync(first.container, "dark");
  presentation.sync(first.container, "light");

  assert.deepEqual(first.themes, [
    { preference: "dark" },
    { preference: "light" },
  ]);
  assert.equal(
    first.shadowRoot.getElementById(EMBEDPDF_PAGE_COLOR_STYLE_ID),
    null,
  );
  assert.deepEqual(activeDocument, { id: "document-a", page: 7 });
  assert.deepEqual(annotationAutosave, { dirty: true });
});

test("cleans old and disposed containers without stale writes", () => {
  const presentation = new EmbedPdfViewerPresentation();
  const first = createContainer();
  const second = createContainer();

  presentation.sync(first.container, "dark");
  assert.ok(first.shadowRoot.getElementById(EMBEDPDF_PAGE_COLOR_STYLE_ID));
  presentation.sync(second.container, "dark");
  assert.equal(
    first.shadowRoot.getElementById(EMBEDPDF_PAGE_COLOR_STYLE_ID),
    null,
  );
  assert.deepEqual(first.themes, [{ preference: "dark" }]);
  assert.deepEqual(second.themes, [{ preference: "dark" }]);

  presentation.dispose();
  assert.equal(
    second.shadowRoot.getElementById(EMBEDPDF_PAGE_COLOR_STYLE_ID),
    null,
  );
  presentation.dispose();
  assert.deepEqual(second.themes, [{ preference: "dark" }]);
});

import assert from "node:assert/strict";
import { test } from "node:test";
import { LockModeType } from "@embedpdf/plugin-annotation";

import {
  embedPdfViewerConfig,
  embedPdfViewerConfigForOrigin,
} from "./embedpdf-viewer-config";

test("EmbedPDF configuration locks existing links without broadening annotation locking", () => {
  const annotations = embedPdfViewerConfig.annotations;
  assert.ok(annotations);
  assert.equal(annotations.annotationAuthor, "Math Reader");
  assert.equal(annotations.autoCommit, false);

  const locked = annotations.locked;
  assert.ok(locked);
  assert.equal(locked.type, LockModeType.Include);
  assert.deepEqual(locked.categories, ["form", "link-navigation"]);
  assert.equal(locked.categories.includes("annotation"), false);
  assert.equal(locked.categories.includes("markup"), false);

  assert.equal(annotations.tools?.length, 1);
  const linkTool = annotations.tools?.[0];
  assert.equal(linkTool?.id, "link");
  assert.deepEqual(linkTool?.categories, [
    "annotation",
    "markup",
    "link-navigation",
  ]);

  const dedicatedCategories = locked.categories.filter(
    (category) => category !== "form",
  );
  assert.deepEqual(dedicatedCategories, ["link-navigation"]);
  assert.equal(linkTool?.categories?.includes(dedicatedCategories[0]), true);
  assert.deepEqual(embedPdfViewerConfig.disabledCategories, [
    "annotation-link",
  ]);
});

test("EmbedPDF configuration is self-hosted and does not require CDN assets", () => {
  assert.equal(embedPdfViewerConfig.wasmUrl, "/embedpdf/pdfium.wasm");
  assert.equal(embedPdfViewerConfig.fontFallback, null);
  assert.deepEqual(embedPdfViewerConfig.fonts, {
    ui: null,
    signature: null,
  });
  assert.deepEqual(embedPdfViewerConfig.stamp, {
    manifests: [],
    defaultLibrary: false,
  });
  assert.equal(
    embedPdfViewerConfigForOrigin("https://reader.example").wasmUrl,
    "https://reader.example/embedpdf/pdfium.wasm",
  );
});

test("EmbedPDF initial configuration follows the binary application theme without mutation", () => {
  assert.equal(embedPdfViewerConfig.theme?.preference, "light");
  const darkConfig = embedPdfViewerConfigForOrigin(
    "https://reader.example",
    "dark",
  );
  assert.equal(darkConfig.theme?.preference, "dark");
  assert.deepEqual(darkConfig.theme?.dark, embedPdfViewerConfig.theme?.dark);
  assert.deepEqual(darkConfig.theme?.light, embedPdfViewerConfig.theme?.light);
  assert.equal(embedPdfViewerConfig.theme?.preference, "light");
});

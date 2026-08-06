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

test("EmbedPDF uses light-blue reader chrome in light mode", () => {
  assert.deepEqual(embedPdfViewerConfig.theme?.light?.background, {
    app: "#d8e8f7",
    surface: "#f1f7fd",
    surfaceAlt: "#e3eef9",
    elevated: "#fbfdff",
    overlay: "rgb(15 23 42 / 0.45)",
    input: "#eaf3fb",
  });
  assert.deepEqual(embedPdfViewerConfig.theme?.light?.accent, {
    primary: "#1e3a5f",
    primaryHover: "#172f4f",
    primaryActive: "#11263f",
    primaryLight: "#d7e7f5",
    primaryForeground: "#ffffff",
  });
  assert.deepEqual(embedPdfViewerConfig.theme?.light?.interactive, {
    hover: "#dceaf7",
    active: "#cbdff0",
    selected: "#b9d4eb",
    focus: "#1e3a5f",
    focusRing: "#8fabc7",
  });
});

test("EmbedPDF uses dark-blue reader chrome in dark mode", () => {
  assert.deepEqual(embedPdfViewerConfig.theme?.dark?.background, {
    app: "#07121f",
    surface: "#0b1a2a",
    surfaceAlt: "#10243a",
    elevated: "#142b44",
    overlay: "rgb(0 0 0 / 0.72)",
    input: "#081725",
  });
  assert.deepEqual(embedPdfViewerConfig.theme?.dark?.accent, {
    primary: "#5f8fbe",
    primaryHover: "#73a0ca",
    primaryActive: "#4c79a7",
    primaryLight: "#173653",
    primaryForeground: "#081421",
  });
  assert.deepEqual(embedPdfViewerConfig.theme?.dark?.interactive, {
    hover: "#122942",
    active: "#193653",
    selected: "#204663",
    focus: "#6c9dca",
    focusRing: "#2d506f",
  });
});

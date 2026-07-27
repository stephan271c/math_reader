import type { PDFViewerConfig } from "@embedpdf/react-pdf-viewer";
import { LockModeType } from "@embedpdf/plugin-annotation";

const LINK_NAVIGATION_CATEGORY = "link-navigation";

export const embedPdfViewerConfig: PDFViewerConfig = {
  wasmUrl: "/embedpdf/pdfium.wasm",
  fontFallback: null,
  fonts: {
    ui: null,
    signature: null,
  },
  stamp: {
    manifests: [],
    defaultLibrary: false,
  },
  tabBar: "multiple",
  disabledCategories: ["annotation-link"],
  theme: {
    preference: "system",
    light: {
      accent: {
        primary: "#2F6868",
        primaryHover: "#275858",
        primaryActive: "#214a4a",
        primaryLight: "#dfeeee",
        primaryForeground: "#ffffff",
      },
    },
    dark: {
      accent: {
        primary: "#73b3b1",
        primaryHover: "#5ca3a0",
        primaryActive: "#4a8f8c",
        primaryLight: "#173334",
        primaryForeground: "#071314",
      },
    },
  },
  documentManager: {
    maxDocuments: 12,
  },
  annotations: {
    annotationAuthor: "Math Reader",
    autoCommit: false,
    tools: [
      {
        id: "link",
        categories: ["annotation", "markup", LINK_NAVIGATION_CATEGORY],
      },
    ],
    locked: {
      type: LockModeType.Include,
      categories: ["form", LINK_NAVIGATION_CATEGORY],
    },
  },
  export: {
    defaultFileName: "annotated-document.pdf",
  },
};

export function embedPdfViewerConfigForOrigin(
  origin: string | undefined,
): PDFViewerConfig {
  if (!origin || !embedPdfViewerConfig.wasmUrl) return embedPdfViewerConfig;
  return {
    ...embedPdfViewerConfig,
    wasmUrl: new URL(embedPdfViewerConfig.wasmUrl, origin).href,
  };
}

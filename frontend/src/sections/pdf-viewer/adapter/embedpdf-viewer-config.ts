import type { PDFViewerConfig } from "@embedpdf/react-pdf-viewer";

export const embedPdfViewerConfig: PDFViewerConfig = {
  tabBar: "multiple",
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
  },
  export: {
    defaultFileName: "annotated-document.pdf",
  },
};

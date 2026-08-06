import type {
  PDFViewerConfig,
  ThemePreference,
} from "@embedpdf/react-pdf-viewer";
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
    preference: "light",
    light: {
      background: {
        app: "#d8e8f7",
        surface: "#f1f7fd",
        surfaceAlt: "#e3eef9",
        elevated: "#fbfdff",
        overlay: "rgb(15 23 42 / 0.45)",
        input: "#eaf3fb",
      },
      foreground: {
        primary: "#17263a",
        secondary: "#36536f",
        muted: "#637d96",
        disabled: "#91a6ba",
        onAccent: "#ffffff",
      },
      border: {
        default: "#adc2d7",
        subtle: "#ccdae8",
        strong: "#7693b0",
      },
      accent: {
        primary: "#1e3a5f",
        primaryHover: "#172f4f",
        primaryActive: "#11263f",
        primaryLight: "#d7e7f5",
        primaryForeground: "#ffffff",
      },
      interactive: {
        hover: "#dceaf7",
        active: "#cbdff0",
        selected: "#b9d4eb",
        focus: "#1e3a5f",
        focusRing: "#8fabc7",
      },
      scrollbar: {
        track: "#dce8f3",
        thumb: "#8fa8c0",
        thumbHover: "#6685a3",
      },
      tooltip: {
        background: "#17263a",
        foreground: "#ffffff",
      },
    },
    dark: {
      background: {
        app: "#07121f",
        surface: "#0b1a2a",
        surfaceAlt: "#10243a",
        elevated: "#142b44",
        overlay: "rgb(0 0 0 / 0.72)",
        input: "#081725",
      },
      foreground: {
        primary: "#edf4fb",
        secondary: "#b8c8d9",
        muted: "#8297ad",
        disabled: "#52687e",
        onAccent: "#f8fbff",
      },
      border: {
        default: "#28435f",
        subtle: "#1b324a",
        strong: "#3c5f82",
      },
      accent: {
        primary: "#5f8fbe",
        primaryHover: "#73a0ca",
        primaryActive: "#4c79a7",
        primaryLight: "#173653",
        primaryForeground: "#081421",
      },
      interactive: {
        hover: "#122942",
        active: "#193653",
        selected: "#204663",
        focus: "#6c9dca",
        focusRing: "#2d506f",
      },
      scrollbar: {
        track: "#081522",
        thumb: "#355472",
        thumbHover: "#4b6f92",
      },
      tooltip: {
        background: "#dce8f5",
        foreground: "#081421",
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
  themePreference: Exclude<ThemePreference, "system"> = "light",
): PDFViewerConfig {
  return {
    ...embedPdfViewerConfig,
    ...(origin && embedPdfViewerConfig.wasmUrl
      ? { wasmUrl: new URL(embedPdfViewerConfig.wasmUrl, origin).href }
      : {}),
    theme: {
      ...embedPdfViewerConfig.theme,
      preference: themePreference,
    },
  };
}

/**
 * Screen-only dark treatment for EmbedPDF 2.14.x page bitmaps.
 *
 * The drop-in viewer renders each visible page inside a rotated, absolutely
 * positioned wrapper with an inline white background. That page contains a
 * relative PagePointerProvider whose first renderers are the low-resolution
 * RenderLayer image and TilingLayer div of absolutely positioned tile images.
 * Annotation, form, selection, search, stamp, and signature layers are later
 * siblings and must remain unfiltered. These unsupported Shadow DOM facts are
 * intentionally isolated here.
 */

export type PdfPageColorMode = "light" | "dark";

export const EMBEDPDF_PAGE_DARK_FILTER =
  "invert(0.9) hue-rotate(180deg) brightness(0.9)";
export const EMBEDPDF_PAGE_COLOR_STYLE_ID =
  "math-reader-embedpdf-page-color-mode";

export const EMBEDPDF_PAGE_SURFACE_SELECTOR =
  '#document-content div[style*="position: absolute"][style*="transform-origin"][style*="background-color: rgb(255, 255, 255)"]';
export const EMBEDPDF_PAGE_BASE_RENDER_SELECTOR = `${EMBEDPDF_PAGE_SURFACE_SELECTOR} > div[style*="position: relative"] > img[style*="pointer-events: none"][style*="width: 100%"][style*="height: 100%"]`;
export const EMBEDPDF_PAGE_TILE_RENDER_SELECTOR = `${EMBEDPDF_PAGE_SURFACE_SELECTOR} > div[style*="position: relative"] > div[style*="pointer-events: none"] > img[style*="position: absolute"][style*="display: block"]`;

function pageColorStyleText(): string {
  return `
${EMBEDPDF_PAGE_SURFACE_SELECTOR} {
  background-color: var(--ep-background-app, #111827) !important;
}

${EMBEDPDF_PAGE_BASE_RENDER_SELECTOR},
${EMBEDPDF_PAGE_TILE_RENDER_SELECTOR} {
  filter: ${EMBEDPDF_PAGE_DARK_FILTER};
}
`;
}

export function setEmbedPdfPageColorMode(
  container: HTMLElement | null | undefined,
  mode: PdfPageColorMode,
): void {
  const shadowRoot = container?.shadowRoot;
  if (!shadowRoot) return;

  const ownedStyles = Array.from(
    shadowRoot.querySelectorAll<HTMLStyleElement>(
      `style#${EMBEDPDF_PAGE_COLOR_STYLE_ID}`,
    ),
  );

  if (mode === "light") {
    ownedStyles.forEach((style) => style.remove());
    return;
  }

  const [ownedStyle, ...duplicates] = ownedStyles;
  duplicates.forEach((style) => style.remove());
  const style = ownedStyle ?? shadowRoot.ownerDocument.createElement("style");
  style.id = EMBEDPDF_PAGE_COLOR_STYLE_ID;
  style.media = "screen";
  style.dataset.mathReaderPdfPageColorMode = "dark";
  style.textContent = pageColorStyleText();
  if (!ownedStyle) shadowRoot.append(style);
}

export function removeEmbedPdfPageColorMode(
  container: HTMLElement | null | undefined,
): void {
  setEmbedPdfPageColorMode(container, "light");
}

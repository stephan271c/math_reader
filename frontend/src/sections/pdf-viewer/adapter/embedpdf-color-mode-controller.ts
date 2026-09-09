import type { EmbedPdfContainer } from "@embedpdf/react-pdf-viewer";

import {
  removeEmbedPdfPageColorMode,
  setEmbedPdfPageColorMode,
  type PdfPageColorMode,
} from "./embedpdf-page-color-mode";

export class EmbedPdfColorModeController {
  #applied: {
    colorMode: PdfPageColorMode;
    container: EmbedPdfContainer;
  } | null = null;

  sync(container: EmbedPdfContainer, colorMode: PdfPageColorMode): void {
    if (
      this.#applied?.container === container &&
      this.#applied.colorMode === colorMode
    ) {
      return;
    }
    if (this.#applied && this.#applied.container !== container) {
      removeEmbedPdfPageColorMode(this.#applied.container);
    }

    if (typeof container.setTheme === "function") {
      container.setTheme({ preference: colorMode });
    }
    setEmbedPdfPageColorMode(container, colorMode);
    this.#applied = { colorMode, container };
  }

  dispose(): void {
    if (this.#applied) {
      removeEmbedPdfPageColorMode(this.#applied.container);
    }
    this.#applied = null;
  }
}

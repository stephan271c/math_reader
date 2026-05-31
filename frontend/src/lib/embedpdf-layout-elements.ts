export type EmbedPdfLayoutElements = {
  viewportElement: HTMLElement;
  scrollerElement: HTMLElement;
};

type LayoutElementOptions = {
  cachedElements?: EmbedPdfLayoutElements | null;
  forceRescan?: boolean;
};

const scrollableOverflowValues = new Set(["auto", "scroll"]);

function getDocumentContentElement(
  container: HTMLElement | null | undefined,
): HTMLElement | null {
  return container?.shadowRoot?.getElementById("document-content") ?? null;
}

function hasVisibleBox(element: HTMLElement): boolean {
  return element.offsetWidth > 0 && element.offsetHeight > 0;
}

function getElementArea(element: HTMLElement): number {
  return element.offsetWidth * element.offsetHeight;
}

function isScrollableElement(element: HTMLElement): boolean {
  const style = window.getComputedStyle(element);
  const hasScrollableOverflow = [
    style.overflow,
    style.overflowX,
    style.overflowY,
  ].some((value) => scrollableOverflowValues.has(value));

  return hasScrollableOverflow && hasVisibleBox(element);
}

function isRelativeLayoutElement(element: HTMLElement): boolean {
  const style = window.getComputedStyle(element);
  return style.position === "relative" && hasVisibleBox(element);
}

export function chooseLargestElementByArea<T>(
  candidates: Iterable<T>,
  getArea: (candidate: T) => number,
): T | null {
  let largest: T | null = null;
  let largestArea = 0;

  for (const candidate of candidates) {
    const area = getArea(candidate);
    if (!Number.isFinite(area) || area <= 0) continue;
    if (area > largestArea) {
      largest = candidate;
      largestArea = area;
    }
  }

  return largest;
}

function getLargestMatchingDescendant(
  root: HTMLElement,
  predicate: (element: HTMLElement) => boolean,
): HTMLElement | null {
  return chooseLargestElementByArea(
    Array.from(root.querySelectorAll<HTMLElement>("*")).filter(predicate),
    getElementArea,
  );
}

export function areEmbedPdfLayoutElementsConnected(
  container: HTMLElement | null | undefined,
  elements: EmbedPdfLayoutElements | null | undefined,
): elements is EmbedPdfLayoutElements {
  if (!container?.shadowRoot || !elements) return false;

  const { viewportElement, scrollerElement } = elements;
  return (
    container.isConnected &&
    viewportElement.isConnected &&
    scrollerElement.isConnected &&
    container.shadowRoot.contains(viewportElement) &&
    viewportElement.contains(scrollerElement)
  );
}

export function getEmbedPdfLayoutElements(
  container: HTMLElement | null | undefined,
  { cachedElements, forceRescan = false }: LayoutElementOptions = {},
): EmbedPdfLayoutElements | null {
  if (
    !forceRescan &&
    areEmbedPdfLayoutElementsConnected(container, cachedElements)
  ) {
    return cachedElements;
  }

  const documentContent = getDocumentContentElement(container);
  if (!documentContent) return null;

  const viewportElement = getLargestMatchingDescendant(
    documentContent,
    isScrollableElement,
  );
  if (!viewportElement) return null;

  const scrollerElement = getLargestMatchingDescendant(
    viewportElement,
    isRelativeLayoutElement,
  );
  if (!scrollerElement) return null;

  return { viewportElement, scrollerElement };
}

export function getEmbedPdfLayoutMutationTarget(
  container: HTMLElement | null | undefined,
): Node | null {
  return getDocumentContentElement(container) ?? container?.shadowRoot ?? null;
}

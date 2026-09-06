/**
 * Locators use UTF-16 offsets into visible text nodes in one rendered body part.
 * Block boundaries and <br> contribute one newline. Code controls and KaTeX's
 * duplicate accessibility tree are excluded. No whitespace or Unicode folding
 * is applied, and restoration verifies the complete quote at the exact offsets.
 */
export interface TranscriptLocator {
  body_index: number;
  start: number;
  end: number;
}

const EXCLUDED =
  'button, input, textarea, select, [contenteditable="true"], [data-annotation-exclude], .katex-mathml, [hidden], script, style';
const BLOCKS = new Set([
  "P",
  "DIV",
  "PRE",
  "BLOCKQUOTE",
  "LI",
  "H1",
  "H2",
  "H3",
  "H4",
  "H5",
  "H6",
  "TR",
]);

type TextSegment = { node: Text; start: number; end: number };

export function transcriptText(root: HTMLElement) {
  let text = "";
  const segments: TextSegment[] = [];
  const newline = () => {
    if (text && !text.endsWith("\n")) text += "\n";
  };
  const visit = (node: Node) => {
    if (node.nodeType === Node.TEXT_NODE) {
      const value = node.textContent ?? "";
      if (!value) return;
      segments.push({
        node: node as Text,
        start: text.length,
        end: text.length + value.length,
      });
      text += value;
      return;
    }
    if (!(node instanceof Element) || node.matches(EXCLUDED)) return;
    if (node.tagName === "BR") {
      text += "\n";
      return;
    }
    const block = BLOCKS.has(node.tagName);
    if (block) newline();
    for (const child of node.childNodes) visit(child);
    if (block) newline();
  };
  for (const child of root.childNodes) visit(child);
  return { text, segments };
}

function supportedEndpoint(root: HTMLElement, node: Node) {
  const element = node instanceof Element ? node : node.parentElement;
  return root.contains(node) && !element?.closest(EXCLUDED);
}

export function captureTranscriptRange(
  root: HTMLElement,
  range: Range,
  bodyIndex: number,
): { selected_text: string; locator: TranscriptLocator } | null {
  if (
    range.collapsed ||
    !supportedEndpoint(root, range.startContainer) ||
    !supportedEndpoint(root, range.endContainer)
  )
    return null;
  const { text, segments } = transcriptText(root);
  let start: number | undefined;
  let end: number | undefined;
  for (const segment of segments) {
    if (!range.intersectsNode(segment.node)) continue;
    const from = range.startContainer === segment.node ? range.startOffset : 0;
    const to =
      range.endContainer === segment.node
        ? range.endOffset
        : segment.node.length;
    // intersectsNode includes boundary-only contact in some engines.
    if (
      from >= to ||
      range.comparePoint(segment.node, to) === -1 ||
      range.comparePoint(segment.node, from) === 1
    )
      continue;
    start ??= segment.start + from;
    end = segment.start + to;
  }
  if (start === undefined || end === undefined) return null;
  const selected_text = text.slice(start, end);
  if (!selected_text.trim()) return null;
  return { selected_text, locator: { body_index: bodyIndex, start, end } };
}

export function restoreTranscriptRange(
  root: HTMLElement,
  locator: TranscriptLocator,
  quote: string,
): Range | null {
  const { text, segments } = transcriptText(root);
  if (
    !Number.isSafeInteger(locator.start) ||
    !Number.isSafeInteger(locator.end) ||
    locator.start < 0 ||
    locator.end <= locator.start ||
    text.slice(locator.start, locator.end) !== quote
  )
    return null;
  const first = segments.find(
    (segment) => locator.start >= segment.start && locator.start < segment.end,
  );
  const last = segments.find(
    (segment) => locator.end > segment.start && locator.end <= segment.end,
  );
  if (!first || !last) return null;
  const range = root.ownerDocument.createRange();
  range.setStart(first.node, locator.start - first.start);
  range.setEnd(last.node, locator.end - last.start);
  return range;
}

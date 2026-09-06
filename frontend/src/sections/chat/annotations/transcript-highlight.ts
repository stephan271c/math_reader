import { transcriptText } from "./transcript-range";

type HighlightRect = {
  top: number;
  left: number;
  width: number;
  height: number;
};

/** Paint visible text once, joining adjacent fragments into highlighter strokes. */
export function transcriptHighlightRects(
  root: HTMLElement,
  selection: Range,
  bounds: DOMRect,
): HighlightRect[] {
  const fragments: HighlightRect[] = [];
  // Element rectangles include KaTeX struts and duplicate accessibility markup.
  // Measure only the visible text model already used to capture the quotation.
  for (const { node } of transcriptText(root).segments) {
    if (!selection.intersectsNode(node)) continue;
    const start = selection.startContainer === node ? selection.startOffset : 0;
    const end =
      selection.endContainer === node ? selection.endOffset : node.length;
    if (start >= end || !node.data.slice(start, end).trim()) continue;
    const range = root.ownerDocument.createRange();
    range.setStart(node, start);
    range.setEnd(node, end);
    for (const rect of range.getClientRects()) {
      if (rect.width <= 0 || rect.height <= 0) continue;
      fragments.push({
        top: rect.top - bounds.top,
        left: rect.left - bounds.left,
        width: rect.width,
        height: rect.height,
      });
    }
  }

  const strokes: HighlightRect[] = [];
  for (const fragment of fragments.sort(
    (a, b) => a.top - b.top || a.left - b.left,
  )) {
    let stroke = fragment;
    for (let index = 0; index < strokes.length;) {
      const other = strokes[index]!;
      const overlap =
        Math.min(stroke.top + stroke.height, other.top + other.height) -
        Math.max(stroke.top, other.top);
      const gap =
        Math.max(stroke.left, other.left) -
        Math.min(stroke.left + stroke.width, other.left + other.width);
      const textHeight = Math.min(stroke.height, other.height);
      // KaTeX adds spacing around relation symbols. Scale the join tolerance
      // with the text so those spaces remain highlighted at any font size.
      if (overlap < textHeight / 2 || gap > textHeight / 2) {
        index += 1;
        continue;
      }
      const top = Math.min(stroke.top, other.top);
      const left = Math.min(stroke.left, other.left);
      stroke = {
        top,
        left,
        width:
          Math.max(stroke.left + stroke.width, other.left + other.width) - left,
        height:
          Math.max(stroke.top + stroke.height, other.top + other.height) - top,
      };
      strokes.splice(index, 1);
      // The enlarged stroke can now meet a fragment examined earlier.
      index = 0;
    }
    strokes.push(stroke);
  }
  return strokes.sort((a, b) => a.top - b.top || a.left - b.left);
}

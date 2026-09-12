import { expect, type Locator, type Page } from "./test";

// Use the browser's real Selection/Range and measured text geometry. This does
// not invoke a feature callback or inject application state, and supports a
// quotation crossing Markdown text nodes as well as repeated occurrences.
export async function selectText(
  page: Page,
  root: Locator,
  quote: string,
  occurrence = 0,
): Promise<{ x: number; y: number }> {
  const point = await root.evaluate(
    async (element, input) => {
      const walker = document.createTreeWalker(element, NodeFilter.SHOW_TEXT);
      const nodes: Text[] = [];
      let text = "";
      while (walker.nextNode()) {
        nodes.push(walker.currentNode as Text);
        text += walker.currentNode.textContent ?? "";
      }
      let start = -1;
      for (let index = 0; index <= input.occurrence; index += 1) {
        start = text.indexOf(input.quote, start + 1);
        if (start < 0)
          throw new Error(`Quotation occurrence missing: ${input.quote}`);
      }
      const boundary = (offset: number): [Text, number] => {
        for (const node of nodes) {
          if (offset < node.length) return [node, offset];
          offset -= node.length;
        }
        if (offset === 0 && nodes.length) {
          const last = nodes[nodes.length - 1]!;
          return [last, last.length];
        }
        throw new Error("Quotation boundary lies outside the source body");
      };
      const range = document.createRange();
      range.setStart(...boundary(start));
      range.setEnd(...boundary(start + input.quote.length));
      range.startContainer.parentElement!.scrollIntoView({ block: "center" });
      await new Promise<void>((resolve) =>
        requestAnimationFrame(() => resolve()),
      );
      const selection = window.getSelection()!;
      selection.removeAllRanges();
      selection.addRange(range);
      const rect = range.getClientRects()[0]!;
      return { x: rect.x + rect.width / 2, y: rect.y + rect.height / 2 };
    },
    { quote, occurrence },
  );
  await page.mouse.move(point.x, point.y);
  await page.mouse.up();
  await expect
    .poll(() => page.evaluate(() => window.getSelection()?.toString()))
    .toBe(quote);
  return point;
}

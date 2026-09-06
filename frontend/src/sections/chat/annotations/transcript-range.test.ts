import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import test from "node:test";
import {
  captureTranscriptRange,
  restoreTranscriptRange,
  transcriptText,
} from "./transcript-range";

test("a repeated quotation restores its original occurrence across Markdown nodes and Unicode", () => {
  const root = document.createElement("div");
  root.innerHTML =
    "<p>same quotation</p><p>same <strong>quotation 🧮</strong> end</p>";
  const paragraph = root.children[1]!;
  const range = document.createRange();
  range.setStart(paragraph.firstChild!, 0);
  range.setEnd(
    paragraph.querySelector("strong")!.firstChild!,
    "quotation 🧮".length,
  );
  const captured = captureTranscriptRange(root, range, 3)!;
  assert.deepEqual(captured, {
    selected_text: "same quotation 🧮",
    locator: { body_index: 3, start: 15, end: 32 },
  });
  const restored = restoreTranscriptRange(
    root,
    captured.locator,
    captured.selected_text,
  )!;
  assert.equal(restored.startContainer, paragraph.firstChild);
  assert.equal(restored.toString(), "same quotation 🧮");
  paragraph.querySelector("strong")!.textContent = "changed quotation 🧮";
  assert.equal(
    restoreTranscriptRange(root, captured.locator, captured.selected_text),
    null,
  );
});

test("block separators and code highlighting keep deterministic offsets without controls or duplicate math", () => {
  const root = document.createElement("div");
  root.innerHTML =
    '<p>before <span class="katex"><span class="katex-mathml">hidden equation</span><span class="katex-html">x</span></span></p><pre><div data-annotation-exclude>tsx<button>Copy</button></div><code>let <span>answer</span> = 2;</code></pre><p>after</p>';
  assert.equal(transcriptText(root).text, "before x\nlet answer = 2;\nafter\n");
  const range = document.createRange();
  range.setStart(root.firstChild!.firstChild!, 0);
  range.setEnd(root.lastChild!.firstChild!, 5);
  const captured = captureTranscriptRange(root, range, 0)!;
  assert.equal(captured.selected_text, "before x\nlet answer = 2;\nafter");
  const restored = restoreTranscriptRange(
    root,
    captured.locator,
    captured.selected_text,
  )!;
  assert.equal(restored.endContainer, root.lastChild!.firstChild);
  root.querySelector("code")!.innerHTML =
    "<span>let answer</span><span> = 2;</span>";
  assert.ok(
    restoreTranscriptRange(root, captured.locator, captured.selected_text),
  );
});

test("cross-root, control, hidden math and blank selections cannot be attached", () => {
  const outer = document.createElement("div");
  outer.innerHTML =
    '<div><p>text</p><button>Copy</button><span class="katex-mathml">hidden</span><p>   </p></div><p>other response</p>';
  const root = outer.firstElementChild as HTMLElement;
  const range = document.createRange();
  range.setStart(root.firstChild!.firstChild!, 0);
  range.setEnd(outer.lastChild!.firstChild!, 3);
  assert.equal(captureTranscriptRange(root, range, 0), null);
  for (const element of [
    root.children[1]!,
    root.children[2]!,
    root.children[3]!,
  ]) {
    range.selectNodeContents(element);
    assert.equal(captureTranscriptRange(root, range, 0), null);
  }
});

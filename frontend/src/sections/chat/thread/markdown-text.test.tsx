import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import { register } from "node:module";
import test from "node:test";
import { render } from "@testing-library/react";
import userEvent from "@testing-library/user-event";

import type { ComponentType } from "react";
import type { CitationTarget } from "@/sections/chat/citations/targets";

const cssLoaderSource = `
export async function load(url, context, nextLoad) {
  if (url.endsWith(".css")) {
    return {
      format: "module",
      shortCircuit: true,
      source: "export default {};"
    };
  }

  return nextLoad(url, context);
}
`;

register(
  `data:text/javascript,${encodeURIComponent(cssLoaderSource)}`,
  import.meta.url,
);

type MarkdownTextComponent = ComponentType<{
  children: string;
  citationTargets?: CitationTarget[];
  suppressLinksAndImages?: boolean;
  selectedCitationId?: string | null;
  onCitationClick?: (target: CitationTarget) => void;
}>;

async function loadMarkdownText(): Promise<MarkdownTextComponent> {
  const markdownTextModule = await import("./markdown-text");
  return markdownTextModule.MarkdownText;
}

function citationTarget(
  overrides: Partial<CitationTarget> = {},
): CitationTarget {
  return {
    id: "doc-1:chunk:chunk_001",
    kind: "chunk",
    label: "Alpha Notes (chunk 1)",
    documentId: "doc-1",
    pageIndices: [0],
    regions: [],
    ...overrides,
  };
}

test("MarkdownText renders known citation links as citation buttons", async () => {
  const MarkdownText = await loadMarkdownText();
  const target = citationTarget({ snippet: "Relevant source excerpt" });
  let clickedTarget: CitationTarget | null = null;

  const { findByRole } = render(
    <MarkdownText
      citationTargets={[target]}
      selectedCitationId={target.id}
      onCitationClick={(clicked) => {
        clickedTarget = clicked;
      }}
    >
      {"Use [1](citation:doc-1%3Achunk%3Achunk_001)."}
    </MarkdownText>,
  );

  const button = await findByRole("button", { name: "1" });

  assert.equal(button.getAttribute("title"), "Relevant source excerpt");
  assert.match(button.className, /bg-amber-500/);

  await userEvent.click(button);

  assert.equal(clickedTarget, target);
});

test("MarkdownText falls back to normal links for regular and unknown citation links", async () => {
  const MarkdownText = await loadMarkdownText();

  const { findByRole } = render(
    <MarkdownText citationTargets={[]}>
      {
        "Read [paper](https://example.test/paper), [missing](citation:missing), and [bad](citation:%E0%A4%A)."
      }
    </MarkdownText>,
  );

  const paperLink = await findByRole("link", { name: "paper" });
  const missingLink = await findByRole("link", { name: "missing" });
  const malformedLink = await findByRole("link", { name: "bad" });

  assert.equal(paperLink.getAttribute("href"), "https://example.test/paper");
  assert.equal(missingLink.getAttribute("href"), "citation:missing");
  assert.equal(malformedLink.getAttribute("href"), "citation:%E0%A4%25A");
  assert.match(paperLink.className, /underline/);
});

test("MarkdownText suppresses links and images when requested", async () => {
  const MarkdownText = await loadMarkdownText();

  const { findByText, getByText, queryAllByRole } = render(
    <MarkdownText suppressLinksAndImages>
      {
        "Read [paper](https://example.test/paper). ![Diagram](figure.png) ![](empty.png)"
      }
    </MarkdownText>,
  );

  await findByText("paper");

  assert.equal(queryAllByRole("link").length, 0);
  assert.equal(queryAllByRole("img").length, 0);
  assert.ok(getByText("paper"));
  assert.ok(getByText("Diagram"));
});

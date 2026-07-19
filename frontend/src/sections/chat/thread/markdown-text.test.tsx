import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import { register } from "node:module";
import test from "node:test";
import { render, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";

import type { ComponentType } from "react";
import type {
  ChunkCitationTarget,
  CitationTarget,
} from "@/sections/chat/citations/targets";

const cssLoaderSource = `
export async function load(url, context, nextLoad) {
  if (url.endsWith(".css")) {
    return {
      format: "module",
      shortCircuit: true,
      source: "export default {};"
    };
  }
  if (url.endsWith("/sections/chat/thread/syntax-highlighter.tsx")) {
    return {
      format: "module",
      shortCircuit: true,
      source: \`import { createElement } from "react";
        export function SyntaxHighlighter({ children, className, language }) {
          return createElement(
            "code",
            {
              className,
              "data-language": language,
              "data-syntax-highlighter": "loaded"
            },
            children
          );
        }\`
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
  className?: string;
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
  overrides: Partial<ChunkCitationTarget> = {},
): ChunkCitationTarget {
  return {
    id: "doc-1:chunk:chunk_001",
    kind: "chunk",
    label: "Alpha Notes (chunk 1)",
    documentId: "doc-1",
    chunkId: "chunk_001",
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

test("citation-free Markdown keeps its link renderer stable across unrelated rerenders", async () => {
  const MarkdownText = await loadMarkdownText();
  const markdown = "Read [paper](https://example.test/paper).";
  const view = render(
    <MarkdownText className="before-rerender">{markdown}</MarkdownText>,
  );
  const initialLink = await view.findByRole("link", { name: "paper" });

  view.rerender(
    <MarkdownText className="after-rerender">{markdown}</MarkdownText>,
  );

  assert.equal(await view.findByRole("link", { name: "paper" }), initialLink);
});

test("MarkdownText preserves GFM, math, KaTeX, and lazy code highlighting", async () => {
  const MarkdownText = await loadMarkdownText();
  const originalClipboard = Object.getOwnPropertyDescriptor(
    navigator,
    "clipboard",
  );
  const writes: string[] = [];
  Object.defineProperty(navigator, "clipboard", {
    configurable: true,
    value: {
      writeText: async (value: string) => {
        writes.push(value);
      },
    },
  });

  try {
    const view = render(
      <MarkdownText>{`~~outdated~~

| Name | Value |
| --- | --- |
| answer | 42 |

Inline math: $x^2$.

\`\`\`js
const answer = 42;
\`\`\``}</MarkdownText>,
    );

    await view.findByText("outdated");
    assert.ok(view.container.querySelector("del"));
    assert.ok(view.container.querySelector("table"));
    assert.ok(view.container.querySelector(".katex"));
    await waitFor(() => {
      assert.ok(
        view.container.querySelector(
          'code[data-syntax-highlighter="loaded"][data-language="js"]',
        ),
      );
    });

    await userEvent.click(view.getByRole("button", { name: "Copy" }));
    await waitFor(() => {
      assert.deepEqual(writes, ["const answer = 42;"]);
    });
  } finally {
    if (originalClipboard) {
      Object.defineProperty(navigator, "clipboard", originalClipboard);
    } else {
      delete (navigator as { clipboard?: Clipboard }).clipboard;
    }
  }
});

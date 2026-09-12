import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import test from "node:test";
import { render, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";

import type { ComponentType } from "react";
import type {
  ChunkCitationTarget,
  CitationTarget,
  ExternalSourceCitationTarget,
  ReadCitationTarget,
} from "@/sections/chat/citations/targets";
import {
  ensureCssModuleHooks,
  registerTestModuleStubs,
} from "@/test/module-hooks";

ensureCssModuleHooks();

type MarkdownTextComponent = ComponentType<{
  children: string;
  className?: string;
  citationTargets?: CitationTarget[];
  presentation?: "default" | "citation-preview";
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

  assert.equal(button.getAttribute("title"), null);
  assert.equal(button.getAttribute("aria-pressed"), "true");

  await userEvent.click(button);

  assert.equal(clickedTarget, target);
});

test("MarkdownText opens a persisted PDF line-range citation", async () => {
  const MarkdownText = await loadMarkdownText();
  const target: ReadCitationTarget = {
    id: "document-a:read:11-15",
    kind: "read",
    label: "Lines 11–15",
    documentId: "document-a",
    documentTitle: "Paper A",
    startLine: 11,
    endLine: 15,
    pageIndices: [2],
    regions: [],
  };
  let clicked: CitationTarget | null = null;
  const view = render(
    <MarkdownText
      citationTargets={[target]}
      onCitationClick={(citation) => {
        clicked = citation;
      }}
    >
      {"See [1](citation:document-a%3Aread%3A11-15)."}
    </MarkdownText>,
  );
  await userEvent.click(await view.findByRole("button", { name: "1" }));
  assert.equal(clicked, target);
});

test("MarkdownText resolves citation URI scheme casing consistently", async () => {
  const MarkdownText = await loadMarkdownText();
  const target = citationTarget();
  const view = render(
    <MarkdownText citationTargets={[target]}>
      {
        "Use [lower](citation:doc-1%3Achunk%3Achunk_001), [title](Citation:doc-1%3Achunk%3Achunk_001), and [upper](CITATION:doc-1%3Achunk%3Achunk_001)."
      }
    </MarkdownText>,
  );

  for (const name of ["lower", "title", "upper"]) {
    assert.ok(await view.findByRole("button", { name }));
  }
});

test("MarkdownText renders resolved external citations as protected canonical links", async () => {
  const MarkdownText = await loadMarkdownText();
  const target: ExternalSourceCitationTarget = {
    id: "assistant:external-source:ext_001",
    kind: "external-source",
    label: "Synthetic Stacks Entry",
    sourceRef: "ext_001",
    snippet: "Trusted exact source",
    entry: {
      source: "stacks",
      source_key: "synthetic-test-entry.tex",
      title: "Synthetic Stacks Entry",
      canonical_url: "https://stacks.math.columbia.edu/tag/ZT03",
      section: "Synthetic lemma",
      content: "Exact source",
      previewMarkdown: "Exact source",
      sourceRef: "ext_001",
    },
  };
  let clicked = false;
  const view = render(
    <MarkdownText
      citationTargets={[target]}
      onCitationClick={() => {
        clicked = true;
      }}
    >
      {"Use [1](CITATION:assistant%3Aexternal-source%3Aext_001)."}
    </MarkdownText>,
  );

  const link = await view.findByRole("link", { name: "1" });
  assert.equal(
    link.getAttribute("href"),
    "https://stacks.math.columbia.edu/tag/ZT03",
  );
  assert.equal(link.getAttribute("target"), "_blank");
  assert.equal(link.getAttribute("rel"), "noopener noreferrer");
  await userEvent.click(link);
  assert.equal(clicked, false);
});

test("MarkdownText renders unresolved citation links as visible inert text", async () => {
  const MarkdownText = await loadMarkdownText();

  const { findByRole, getByText, queryByRole } = render(
    <MarkdownText citationTargets={[]}>
      {
        "Read [paper](https://example.test/paper), [missing](Citation:missing), and [bad](CITATION:%E0%A4%A)."
      }
    </MarkdownText>,
  );

  const paperLink = await findByRole("link", { name: "paper" });

  assert.equal(paperLink.getAttribute("href"), "https://example.test/paper");
  assert.ok(getByText("missing"));
  assert.ok(getByText("bad"));
  assert.equal(queryByRole("link", { name: "missing" }), null);
  assert.equal(queryByRole("link", { name: "bad" }), null);
  assert.equal(queryByRole("button", { name: "missing" }), null);
  assert.equal(queryByRole("button", { name: "bad" }), null);
  assert.match(paperLink.className, /underline/);
});

test("MarkdownText sanitizes unsafe shortcut reference destinations", async () => {
  const MarkdownText = await loadMarkdownText();
  const view = render(
    <MarkdownText>
      {
        "Read [safe_ref] and [unsafe_ref].\n\n[safe_ref]: https://example.test/source\n[unsafe_ref]: javascript:alert(1)"
      }
    </MarkdownText>,
  );

  assert.equal(
    (await view.findByRole("link", { name: "safe_ref" })).getAttribute("href"),
    "https://example.test/source",
  );
  assert.equal(view.queryByRole("link", { name: "unsafe_ref" }), null);
  assert.ok(view.getByText("unsafe_ref"));
});

test("MarkdownText treats duplicate citation targets as unresolved", async () => {
  const MarkdownText = await loadMarkdownText();
  const duplicateId = "doc-1:chunk:chunk_001";
  const view = render(
    <MarkdownText
      citationTargets={[
        citationTarget({ id: duplicateId, label: "First" }),
        citationTarget({ id: duplicateId, label: "Second" }),
      ]}
    >
      {"Use [inspectable marker](citation:doc-1%3Achunk%3Achunk_001)."}
    </MarkdownText>,
  );

  assert.ok(view.getByText("inspectable marker"));
  assert.equal(view.queryByRole("link", { name: "inspectable marker" }), null);
  assert.equal(
    view.queryByRole("button", { name: "inspectable marker" }),
    null,
  );
});

test("MarkdownText treats unsupported runtime citation targets as unresolved", async () => {
  const MarkdownText = await loadMarkdownText();
  const unsupported = {
    id: "runtime:unsupported",
    kind: "future-target-kind",
    label: "Unsupported",
  } as unknown as CitationTarget;
  const view = render(
    <MarkdownText citationTargets={[unsupported]}>
      {"Use [inspectable marker](citation:runtime%3Aunsupported)."}
    </MarkdownText>,
  );

  assert.ok(view.getByText("inspectable marker"));
  assert.equal(view.queryByRole("link", { name: "inspectable marker" }), null);
  assert.equal(
    view.queryByRole("button", { name: "inspectable marker" }),
    null,
  );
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

test("citation preview presentation renders fenced code as plain code", async () => {
  const MarkdownText = await loadMarkdownText();
  const view = render(
    <MarkdownText presentation="citation-preview">
      {"```js\nconst answer = 42;\n```"}
    </MarkdownText>,
  );

  const code = await view.findByText("const answer = 42;");
  assert.equal(code.tagName, "CODE");
  assert.match(code.className, /whitespace-pre/);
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

test("MarkdownText preserves GFM, math, KaTeX, and lazy code highlighting", async (t) => {
  const hooks = registerTestModuleStubs({ syntaxHighlighter: true });
  t.after(() => hooks.deregister());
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

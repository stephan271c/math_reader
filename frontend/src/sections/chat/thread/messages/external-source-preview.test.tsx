import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import test, { type TestContext } from "node:test";
import { setTimeout as delay } from "node:timers/promises";
import {
  act,
  fireEvent,
  render,
  waitFor,
  within,
} from "@testing-library/react";
import userEvent from "@testing-library/user-event";

import { ExternalSourceCitationMarker } from "@/sections/chat/citations/external-source-citation-preview";
import { CitationPreviewPopoverProvider } from "@/sections/chat/citations/citation-preview-popover-provider";
import { CitationButton } from "@/sections/chat/citations/citation-button";
import { citationTargetsFromMessageParts } from "@/sections/chat/citations/targets";
import type {
  ChunkCitationTarget,
  ExternalSourceCitationTarget,
  StatementCitationTarget,
} from "@/sections/chat/citations/targets";
import { ensureCssModuleHooks } from "@/test/module-hooks";

ensureCssModuleHooks();

type ScheduledTimer = Readonly<{
  callback: () => void;
  dueAt: number;
}>;

function installFakeWindowTimers(t: TestContext) {
  let now = 0;
  let nextId = 1;
  const timers = new Map<number, ScheduledTimer>();
  t.mock.method(window, "setTimeout", (callback: TimerHandler, delay = 0) => {
    if (typeof callback !== "function") {
      throw new TypeError("The test timer requires a callback function");
    }
    const id = nextId++;
    timers.set(id, { callback: () => callback(), dueAt: now + delay });
    return id;
  });
  t.mock.method(window, "clearTimeout", (id: number | undefined) => {
    if (id !== undefined) timers.delete(id);
  });
  const advance = (elapsedMs: number) => {
    now += elapsedMs;
    for (;;) {
      const due = [...timers.entries()]
        .filter(([, timer]) => timer.dueAt <= now)
        .toSorted((left, right) => left[1].dueAt - right[1].dueAt)[0];
      if (!due) return;
      timers.delete(due[0]);
      due[1].callback();
    }
  };
  return Object.assign(advance, { pendingCount: () => timers.size });
}

function target(
  overrides: Partial<
    Pick<
      ExternalSourceCitationTarget["entry"],
      "canonical_url" | "content" | "previewMarkdown" | "source" | "title"
    >
  > = {},
): ExternalSourceCitationTarget {
  const source = overrides.source ?? "nlab";
  return {
    id: "assistant-external:external-source:ext_001",
    kind: "external-source",
    label: overrides.title ?? "Synthetic Fixture Concept",
    sourceRef: "ext_001",
    snippet: overrides.content ?? "Exact source text",
    entry: {
      source,
      source_key:
        source === "nlab"
          ? "synthetic-fixture-concept"
          : source === "wikipedia"
            ? "Synthetic_fixture_concept"
            : "tag-ZT05",
      title: overrides.title ?? "Synthetic Fixture Concept",
      canonical_url:
        overrides.canonical_url ??
        (source === "wikipedia"
          ? "https://en.wikipedia.org/wiki/Synthetic_fixture_concept"
          : source === "nlab"
            ? "https://ncatlab.org/nlab/show/synthetic+fixture+concept"
            : "https://stacks.math.columbia.edu/tag/ZT05"),
      section: "Lemma",
      content: overrides.content ?? "Exact source text",
      previewMarkdown: overrides.previewMarkdown ?? "Exact source text",
      sourceRef: "ext_001",
    },
  };
}

function PreviewHarness({
  leadingControl = false,
  target: targetValue,
}: {
  leadingControl?: boolean;
  target: ExternalSourceCitationTarget;
}) {
  return (
    <CitationPreviewPopoverProvider>
      {leadingControl ? <button type="button">Previous control</button> : null}
      <ExternalSourceCitationMarker target={targetValue}>
        1
      </ExternalSourceCitationMarker>
      <button type="button">Next control</button>
    </CitationPreviewPopoverProvider>
  );
}

async function unmountPreview(view: ReturnType<typeof render>) {
  await act(async () => {
    view.unmount();
    await delay(0);
  });
}

test("external citation hover uses cancellable 500 ms show and hide delays", async (t) => {
  const advance = installFakeWindowTimers(t);
  const targetValue = target({ previewMarkdown: "Immediate **Markdown**." });
  const view = render(<PreviewHarness target={targetValue} />);
  const marker = view.getByRole("link", { name: "1" });

  assert.equal(marker.getAttribute("href"), targetValue.entry.canonical_url);
  assert.equal(marker.getAttribute("target"), "_blank");
  assert.equal(marker.getAttribute("rel"), "noopener noreferrer");

  fireEvent.pointerEnter(marker);
  act(() => advance(499));
  assert.equal(view.queryByRole("dialog"), null);

  act(() => advance(1));
  const dialog = await view.findByRole("dialog", {
    name: "Synthetic Fixture Concept source preview",
  });
  await waitFor(() =>
    assert.equal(dialog.querySelector("strong")?.textContent, "Markdown"),
  );

  fireEvent.pointerLeave(marker);
  act(() => advance(499));
  assert.ok(view.getByRole("dialog"));
  fireEvent.pointerEnter(dialog);
  act(() => advance(1));
  assert.ok(view.getByRole("dialog"));

  fireEvent.pointerLeave(dialog);
  act(() => advance(500));
  assert.equal(view.queryByRole("dialog"), null);
  await unmountPreview(view);
});

test("PDF citation hover renders its snippet without a native title tooltip", async (t) => {
  const advance = installFakeWindowTimers(t);
  const finalChunkLine = "Final PDF chunk line remains visible.";
  const targetValue: ChunkCitationTarget = {
    id: "document-1:chunk:chunk_001",
    kind: "chunk",
    label: "chunk_001",
    documentId: "document-1",
    documentTitle: "Algebraic Geometry Notes",
    chunkId: "chunk_001",
    pageIndices: [4],
    regions: [],
    snippet: `A regular PDF chunk preview.\n\n${"Long chunk content. ".repeat(80)}\n\n${finalChunkLine}`,
  };
  let clicks = 0;
  const view = render(
    <CitationPreviewPopoverProvider>
      <CitationButton target={targetValue} onClick={() => clicks++}>
        1
      </CitationButton>
    </CitationPreviewPopoverProvider>,
  );
  const marker = view.getByRole("button", { name: "1" });

  assert.equal(marker.getAttribute("title"), null);
  fireEvent.pointerEnter(marker);
  act(() => advance(499));
  assert.equal(view.queryByRole("tooltip"), null);

  act(() => advance(1));
  const preview = await view.findByRole("tooltip");
  assert.ok(within(preview).getByText("Algebraic Geometry Notes"));
  assert.ok(within(preview).getByText("chunk_001"));
  assert.ok(within(preview).getByText(/A regular PDF chunk preview/));
  assert.ok(within(preview).getByText(finalChunkLine));
  assert.ok(preview.querySelector(".max-h-80.overflow-y-auto"));

  await userEvent.click(marker);
  assert.equal(clicks, 1);
  await unmountPreview(view);
});

test("statement citation hover renders stored Markdown and math", async (t) => {
  const advance = installFakeWindowTimers(t);
  const finalStatementLine = "Final statement line remains visible.";
  const targetValue: StatementCitationTarget = {
    id: "document-1:statement:4",
    kind: "statement",
    label: "Theorem 4.5",
    documentId: "document-1",
    documentTitle: "Category Notes",
    statementIndex: 4,
    name: "Theorem 4.5",
    pageIndices: [2],
    regions: [],
    snippet: `**Theorem 4.5.** Every object $X$ is compact.\n\n${"Long statement content. ".repeat(80)}\n\n${finalStatementLine}`,
  };
  const view = render(
    <CitationPreviewPopoverProvider>
      <CitationButton target={targetValue}>1</CitationButton>
    </CitationPreviewPopoverProvider>,
  );
  const marker = view.getByRole("button", { name: "Theorem 4.5" });

  fireEvent.pointerEnter(marker);
  act(() => advance(500));
  const preview = await view.findByRole("tooltip");
  assert.equal(
    (await within(preview).findByText("Theorem 4.5.")).tagName,
    "STRONG",
  );
  assert.ok(preview.querySelector(".katex"));
  assert.ok(within(preview).getByText(finalStatementLine));
  assert.ok(preview.querySelector(".max-h-80.overflow-y-auto"));
  assert.equal(marker.getAttribute("title"), null);
  await unmountPreview(view);
});

test("read-line citations render their saved passage after the shared 500 ms delay", async (t) => {
  const advance = installFakeWindowTimers(t);
  const [readTarget] = citationTargetsFromMessageParts([
    {
      type: "data-read-file-result",
      id: "call-read",
      data: {
        document_title: "Basic Category Theory",
        show_document_label: true,
        requested_start_line: 3150,
        effective_limit: 60,
        start_line: 3150,
        end_line: 3209,
        total_lines: 4000,
        preview: "**Adjoints** are unique up to isomorphism: $F \\cong G$.",
        source: {
          citationId: "document-1:read:3150-3209",
          documentId: "document-1",
          title: "Basic Category Theory",
          startLine: 3150,
          endLine: 3209,
          regions: [{ page_index: 2, rect: { x0: 1, y0: 2, x1: 3, y1: 4 } }],
        },
      },
    },
  ]);
  assert.equal(readTarget?.kind, "read");
  const view = render(
    <CitationPreviewPopoverProvider>
      <CitationButton target={readTarget}>
        Basic Category Theory: lines 3150–3209
      </CitationButton>
    </CitationPreviewPopoverProvider>,
  );
  t.after(() => unmountPreview(view));
  const marker = view.getByRole("button", {
    name: "Basic Category Theory: lines 3150–3209",
  });
  fireEvent.pointerEnter(marker);
  act(() => advance(499));
  assert.equal(view.queryByRole("tooltip"), null);
  act(() => advance(1));
  const preview = await view.findByRole("tooltip");
  assert.equal(
    (await within(preview).findByText("Adjoints")).tagName,
    "STRONG",
  );
  assert.ok(preview.querySelector(".katex"));
  assert.ok(within(preview).getByText("Lines 3150–3209"));
});

test("document citation markers transfer shared preview ownership", async () => {
  const firstTarget: ChunkCitationTarget = {
    id: "document-1:chunk:first",
    kind: "chunk",
    label: "first",
    documentId: "document-1",
    documentTitle: "First document",
    chunkId: "first",
    pageIndices: [0],
    regions: [],
    snippet: "First preview",
  };
  const secondTarget: ChunkCitationTarget = {
    ...firstTarget,
    id: "document-2:chunk:second",
    label: "second",
    documentId: "document-2",
    documentTitle: "Second document",
    chunkId: "second",
    snippet: "Second preview",
  };
  const view = render(
    <CitationPreviewPopoverProvider>
      <CitationButton target={firstTarget}>First marker</CitationButton>
      <CitationButton target={secondTarget}>Second marker</CitationButton>
    </CitationPreviewPopoverProvider>,
  );

  act(() => view.getByRole("button", { name: "First marker" }).focus());
  assert.ok(
    within(await view.findByRole("tooltip")).getByText("First preview"),
  );

  act(() => view.getByRole("button", { name: "Second marker" }).focus());
  const preview = await view.findByRole("tooltip");
  assert.ok(within(preview).getByText("Second preview"));
  assert.equal(within(preview).queryByText("First preview"), null);
  assert.equal(view.getAllByRole("tooltip").length, 1);
  await unmountPreview(view);
});

test("pending document preview survives fresh same-ID target objects", async (t) => {
  const advance = installFakeWindowTimers(t);
  const liveTarget: ChunkCitationTarget = {
    id: "document-1:chunk:stable",
    kind: "chunk",
    label: "stable",
    documentId: "document-1",
    documentTitle: "Stable document",
    chunkId: "stable",
    pageIndices: [0],
    regions: [],
    snippet: "Live preview",
  };
  const preview = (targetValue: ChunkCitationTarget) => (
    <CitationPreviewPopoverProvider>
      <CitationButton target={targetValue}>Marker</CitationButton>
    </CitationPreviewPopoverProvider>
  );
  const view = render(preview(liveTarget));
  const marker = view.getByRole("button", { name: "Marker" });

  fireEvent.pointerEnter(marker);
  act(() => advance(250));
  view.rerender(preview({ ...liveTarget, snippet: "Streamed preview" }));
  assert.equal(view.getByRole("button", { name: "Marker" }), marker);
  act(() => advance(250));
  assert.ok(
    within(await view.findByRole("tooltip")).getByText("Streamed preview"),
  );
  await unmountPreview(view);
  assert.equal(advance.pendingCount(), 0);
});

test("open document preview survives repeated same-ID target objects", async (t) => {
  const advance = installFakeWindowTimers(t);
  const liveTarget: ChunkCitationTarget = {
    id: "document-1:chunk:stable",
    kind: "chunk",
    label: "stable",
    documentId: "document-1",
    documentTitle: "Stable document",
    chunkId: "stable",
    pageIndices: [0],
    regions: [],
    snippet: "Live preview",
  };
  const preview = (targetValue: ChunkCitationTarget) => (
    <CitationPreviewPopoverProvider>
      <CitationButton target={targetValue}>Marker</CitationButton>
    </CitationPreviewPopoverProvider>
  );
  const view = render(preview(liveTarget));
  const marker = view.getByRole("button", { name: "Marker" });

  fireEvent.pointerEnter(marker);
  act(() => advance(500));
  assert.ok(within(await view.findByRole("tooltip")).getByText("Live preview"));

  for (const snippet of ["Streaming preview", "Latest preview"]) {
    view.rerender(preview({ ...liveTarget, snippet }));
    assert.equal(view.getByRole("button", { name: "Marker" }), marker);
    const tooltip = await view.findByRole("tooltip");
    assert.ok(within(tooltip).getByText(snippet));
    assert.equal(within(tooltip).queryByText("Live preview"), null);
  }
  assert.equal(view.getAllByRole("tooltip").length, 1);
  await unmountPreview(view);
});

test("focused document preview stays described across target churn", async () => {
  const liveTarget: ChunkCitationTarget = {
    id: "document-1:chunk:stable",
    kind: "chunk",
    label: "stable",
    documentId: "document-1",
    documentTitle: "Stable document",
    chunkId: "stable",
    pageIndices: [0],
    regions: [],
    snippet: "Live preview",
  };
  const preview = (targetValue: ChunkCitationTarget) => (
    <CitationPreviewPopoverProvider>
      <CitationButton target={targetValue}>Marker</CitationButton>
    </CitationPreviewPopoverProvider>
  );
  const view = render(preview(liveTarget));
  const marker = view.getByRole("button", { name: "Marker" });

  act(() => marker.focus());
  const initialTooltip = await view.findByRole("tooltip");
  const descriptionId = marker.getAttribute("aria-describedby");
  assert.equal(descriptionId, initialTooltip.id);

  view.rerender(
    preview({
      ...liveTarget,
      documentTitle: "Current document",
      snippet: "Current preview",
    }),
  );
  assert.equal(view.getByRole("button", { name: "Marker" }), marker);
  assert.equal(marker.getAttribute("aria-describedby"), descriptionId);
  const currentTooltip = await view.findByRole("tooltip");
  assert.equal(currentTooltip.id, descriptionId);
  assert.ok(within(currentTooltip).getByText("Current document"));
  assert.ok(within(currentTooltip).getByText("Current preview"));
  assert.equal(within(currentTooltip).queryByText("Live preview"), null);
  await unmountPreview(view);
});

test("document citation blur uses the shared delayed close", async (t) => {
  const advance = installFakeWindowTimers(t);
  const targetValue: ChunkCitationTarget = {
    id: "document-1:chunk:focusable",
    kind: "chunk",
    label: "focusable",
    documentId: "document-1",
    documentTitle: "Focusable document",
    chunkId: "focusable",
    pageIndices: [0],
    regions: [],
    snippet: "Focusable preview",
  };
  const view = render(
    <CitationPreviewPopoverProvider>
      <CitationButton target={targetValue}>Marker</CitationButton>
      <button type="button">Outside</button>
    </CitationPreviewPopoverProvider>,
  );
  const marker = view.getByRole("button", { name: "Marker" });
  const outside = view.getByRole("button", { name: "Outside" });

  act(() => marker.focus());
  assert.ok(await view.findByRole("tooltip"));
  fireEvent.blur(marker, { relatedTarget: outside });
  act(() => advance(499));
  assert.ok(view.getByRole("tooltip"));
  act(() => advance(1));
  assert.equal(view.queryByRole("tooltip"), null);
  assert.equal(advance.pendingCount(), 0);
  await unmountPreview(view);
});

test("document citation unmount cancels pending and active previews", async (t) => {
  const advance = installFakeWindowTimers(t);
  const targetValue: ChunkCitationTarget = {
    id: "document-1:chunk:removable",
    kind: "chunk",
    label: "removable",
    documentId: "document-1",
    documentTitle: "Removable document",
    chunkId: "removable",
    pageIndices: [0],
    regions: [],
    snippet: "Removable preview",
  };
  const preview = (showMarker: boolean) => (
    <CitationPreviewPopoverProvider>
      {showMarker ? (
        <CitationButton target={targetValue}>Marker</CitationButton>
      ) : null}
      <button type="button">Outside</button>
    </CitationPreviewPopoverProvider>
  );
  const view = render(preview(true));
  const marker = view.getByRole("button", { name: "Marker" });

  fireEvent.pointerEnter(marker);
  view.rerender(preview(false));
  assert.equal(advance.pendingCount(), 0);
  act(() => advance(500));
  assert.equal(view.queryByRole("tooltip"), null);

  view.rerender(preview(true));
  act(() => view.getByRole("button", { name: "Marker" }).focus());
  assert.ok(await view.findByRole("tooltip"));
  view.rerender(preview(false));
  await waitFor(() => assert.equal(view.queryByRole("tooltip"), null));
  assert.equal(advance.pendingCount(), 0);
  await unmountPreview(view);
});

test("keyboard focus exits the card through its scrollable preview region", async () => {
  const user = userEvent.setup();
  const view = render(
    <PreviewHarness
      leadingControl
      target={target({ previewMarkdown: "Preview text" })}
    />,
  );

  await user.tab();
  assert.equal(
    document.activeElement,
    view.getByRole("button", { name: "Previous control" }),
  );
  await user.tab();
  const marker = view.getByRole("link", { name: "1" });
  assert.equal(document.activeElement, marker);
  const dialog = await view.findByRole("dialog");
  assert.ok(await within(dialog).findByText("Preview text"));
  const sourceLink = within(dialog).getByRole("link", {
    name: "Synthetic Fixture Concept",
  });

  await user.tab();
  assert.equal(document.activeElement, sourceLink);
  const previewRegion = within(dialog).getByRole("region", {
    name: "Synthetic Fixture Concept preview content",
  });
  await user.tab();
  assert.equal(document.activeElement, previewRegion);
  const nextControl = view.getByRole("button", { name: "Next control" });
  await user.tab();
  assert.equal(document.activeElement, nextControl);
  assert.equal(dialog.contains(document.activeElement), false);
  await unmountPreview(view);
});

test("Shift+Tab returns to the marker and Escape restores marker focus", async () => {
  const user = userEvent.setup();
  const view = render(
    <PreviewHarness target={target({ previewMarkdown: "Preview text" })} />,
  );
  const marker = view.getByRole("link", { name: "1" });

  await user.tab();
  assert.equal(document.activeElement, marker);
  const dialog = await view.findByRole("dialog");
  assert.ok(await within(dialog).findByText("Preview text"));
  const sourceLink = within(dialog).getByRole("link", {
    name: "Synthetic Fixture Concept",
  });
  await user.tab();
  assert.equal(document.activeElement, sourceLink);
  await user.tab({ shift: true });
  assert.equal(document.activeElement, marker);
  await user.tab();
  assert.equal(document.activeElement, sourceLink);
  await user.keyboard("{Escape}");
  await waitFor(() => assert.equal(view.queryByRole("dialog"), null));
  assert.equal(document.activeElement, marker);
  await unmountPreview(view);
});

test("marker Enter and the card source link preserve canonical new-context navigation", async () => {
  const user = userEvent.setup();
  const view = render(
    <PreviewHarness target={target({ previewMarkdown: "Preview text" })} />,
  );
  const marker = view.getByRole("link", { name: "1" });
  let clicks = 0;
  let defaultPrevented = true;
  marker.addEventListener("click", (event) => {
    clicks += 1;
    defaultPrevented = event.defaultPrevented;
    event.preventDefault();
  });

  act(() => marker.focus());
  const dialog = await view.findByRole("dialog");
  assert.ok(await within(dialog).findByText("Preview text"));
  await user.keyboard("{Enter}");

  assert.equal(clicks, 1);
  assert.equal(defaultPrevented, false);
  const sourceLink = within(dialog).getByRole("link", {
    name: "Synthetic Fixture Concept",
  });
  assert.equal(
    sourceLink.getAttribute("href"),
    "https://ncatlab.org/nlab/show/synthetic+fixture+concept",
  );
  assert.equal(sourceLink.getAttribute("target"), "_blank");
  assert.equal(sourceLink.getAttribute("rel"), "noopener noreferrer");
  await unmountPreview(view);
});

test("Indexed source previews render message-owned GFM and math through MarkdownText", async () => {
  for (const source of ["nlab", "stacks", "wikipedia"] as const) {
    const view = render(
      <PreviewHarness
        target={target({
          source,
          previewMarkdown: `**Bounded ${source} source**\n\n| x | y |\n| - | - |\n| 1 | $a^2$ |`,
        })}
      />,
    );
    act(() => view.getByRole("link", { name: "1" }).focus());
    const dialog = await view.findByRole("dialog");
    assert.ok(await within(dialog).findByText(`Bounded ${source} source`));
    assert.ok(dialog.querySelector("strong"));
    assert.ok(dialog.querySelector("table"));
    assert.ok(dialog.querySelector(".katex"));
    if (source === "wikipedia") {
      assert.ok(
        within(dialog).getByText("Wikipedia contributors · CC BY-SA · Lemma"),
      );
      assert.equal(
        view.getByRole("link", { name: "1" }).getAttribute("href"),
        "https://en.wikipedia.org/wiki/Synthetic_fixture_concept",
      );
    }
    await unmountPreview(view);
  }
});

test("projected Stacks font declarations stay inline in the hover preview", async () => {
  const view = render(
    <PreviewHarness
      target={target({
        source: "stacks",
        previewMarkdown:
          "Declare $u^*\\theta$ to be the *velvet lift* of $\\theta$.",
      })}
    />,
  );
  act(() => view.getByRole("link", { name: "1" }).focus());
  const dialog = await view.findByRole("dialog");

  const velvetLift = await within(dialog).findByText("velvet lift");
  assert.equal(velvetLift.tagName, "EM");
  assert.equal(dialog.querySelector("pre"), null);
  assert.doesNotMatch(dialog.textContent ?? "", /[{}]\\?it/);
  await unmountPreview(view);
});

test("fenced preview code renders in the plain preview presentation", async () => {
  const view = render(
    <PreviewHarness
      target={target({
        previewMarkdown: "```js\nconst answer = 42;\n```",
      })}
    />,
  );
  act(() => view.getByRole("link", { name: "1" }).focus());
  const dialog = await view.findByRole("dialog");

  const code = await within(dialog).findByText("const answer = 42;");
  assert.equal(code.tagName, "CODE");
  assert.match(code.className, /whitespace-pre/);
  await unmountPreview(view);
});

test("preview Markdown disables raw HTML, links, and remote images", async () => {
  const previewMarkdown =
    '<script>alert("bad")</script><svg><use href="bad" /></svg>\n\n[unsafe link](https://evil.test) ![Remote diagram](https://evil.test/diagram.png)';
  const view = render(<PreviewHarness target={target({ previewMarkdown })} />);
  act(() => view.getByRole("link", { name: "1" }).focus());
  const dialog = await view.findByRole("dialog");

  assert.ok(await within(dialog).findByText("unsafe link"));
  assert.ok(within(dialog).getByText("Remote diagram"));
  assert.equal(dialog.querySelector("script"), null);
  assert.equal(dialog.querySelector("svg"), null);
  assert.equal(dialog.querySelector("img"), null);
  assert.deepEqual(
    within(dialog)
      .getAllByRole("link")
      .map((link) => link.textContent),
    ["Synthetic Fixture Concept"],
  );
  await unmountPreview(view);
});

test("unsupported TeX remains visible instead of failing the source card", async () => {
  const view = render(
    <PreviewHarness
      target={target({
        previewMarkdown: String.raw`Unsupported: $\badcommand{x}$.`,
      })}
    />,
  );
  act(() => view.getByRole("link", { name: "1" }).focus());
  const dialog = await view.findByRole("dialog");

  await waitFor(() =>
    assert.match(dialog.textContent ?? "", /\\badcommand\{x\}/),
  );
  assert.ok(view.getByRole("dialog"));
  await unmountPreview(view);
});

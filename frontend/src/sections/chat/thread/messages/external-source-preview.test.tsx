import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import { registerHooks } from "node:module";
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

import {
  ExternalSourceCitationMarker,
  ExternalSourcePreviewPopoverProvider,
} from "@/sections/chat/citations/external-source-citation-preview";
import type { ExternalSourceCitationTarget } from "@/sections/chat/citations/targets";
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
  return (elapsedMs: number) => {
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
    label: overrides.title ?? "Exactness",
    sourceRef: "ext_001",
    snippet: overrides.content ?? "Exact source text",
    entry: {
      source,
      source_key: source === "nlab" ? "exactness" : "tag-Z1V4",
      title: overrides.title ?? "Exactness",
      canonical_url:
        overrides.canonical_url ??
        (source === "nlab"
          ? "https://ncatlab.org/nlab/show/synthetic+fixture+concept"
          : "https://stacks.math.columbia.edu/tag/Z1V4"),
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
    <ExternalSourcePreviewPopoverProvider>
      {leadingControl ? <button type="button">Previous control</button> : null}
      <ExternalSourceCitationMarker target={targetValue}>
        1
      </ExternalSourceCitationMarker>
      <button type="button">Next control</button>
    </ExternalSourcePreviewPopoverProvider>
  );
}

async function unmountPreview(view: ReturnType<typeof render>) {
  act(() => view.unmount());
  await delay(0);
}

test("external citation hover uses cancellable 500 ms show and hide delays without work", async (t) => {
  const advance = installFakeWindowTimers(t);
  let fetches = 0;
  t.mock.method(globalThis, "fetch", async () => {
    fetches += 1;
    throw new Error("Opening a source marker must not fetch");
  });
  const targetValue = target({ previewMarkdown: "Immediate **Markdown**." });
  const view = render(<PreviewHarness target={targetValue} />);
  const marker = view.getByRole("link", { name: "1" });

  assert.equal(marker.getAttribute("href"), targetValue.entry.canonical_url);
  assert.equal(marker.getAttribute("target"), "_blank");
  assert.equal(marker.getAttribute("rel"), "noopener noreferrer");

  fireEvent.pointerEnter(marker);
  act(() => advance(499));
  assert.equal(view.queryByRole("dialog"), null);
  assert.equal(fetches, 0);

  act(() => advance(1));
  const dialog = await view.findByRole("dialog", {
    name: "Synthetic Fixture Concept source preview",
  });
  await waitFor(() =>
    assert.equal(dialog.querySelector("strong")?.textContent, "Markdown"),
  );
  assert.equal(fetches, 0);
  assert.equal(dialog.querySelector("iframe"), null);

  fireEvent.pointerLeave(marker);
  act(() => advance(499));
  assert.ok(view.getByRole("dialog"));
  fireEvent.pointerEnter(dialog);
  act(() => advance(1));
  assert.ok(view.getByRole("dialog"));

  fireEvent.pointerLeave(dialog);
  act(() => advance(500));
  assert.equal(view.queryByRole("dialog"), null);
  assert.equal(fetches, 0);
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

test("nLab and Stacks previews render message-owned GFM and math through MarkdownText", async () => {
  for (const source of ["nlab", "stacks"] as const) {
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

test("fenced preview code stays plain without starting lazy highlighter work", async (t) => {
  let syntaxHighlighterImports = 0;
  const hooks = registerHooks({
    resolve(specifier, context, nextResolve) {
      if (specifier === "@/sections/chat/thread/syntax-highlighter") {
        syntaxHighlighterImports += 1;
      }
      return nextResolve(specifier, context);
    },
  });
  t.after(() => hooks.deregister());
  const view = render(
    <PreviewHarness
      target={target({
        previewMarkdown: "```js\nconst answer = 42;\n```",
      })}
    />,
  );
  act(() => view.getByRole("link", { name: "1" }).focus());
  const dialog = await view.findByRole("dialog");

  assert.ok(await within(dialog).findByText("const answer = 42;"));
  await delay(0);
  assert.equal(syntaxHighlighterImports, 0);
  assert.equal(within(dialog).queryByRole("button", { name: "Copy" }), null);
  assert.equal(dialog.querySelector("[data-syntax-highlighter]"), null);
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

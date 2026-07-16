import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import { register } from "node:module";
import test from "node:test";
import { createElement } from "react";
import { act, fireEvent, render, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";

import {
  chunkCitationTarget,
  messageWithRagSources,
} from "@/sections/chat/citations/test-fixtures";
import type { CitationTarget } from "@/sections/chat/citations/targets";
import { PdfViewerHighlightContext } from "@/sections/pdf-viewer/pdf-viewer-highlight-context";
import { AssistantMessage } from "./ai";
import { AssistantActionRow } from "./shared";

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

function deferred<T>() {
  let resolve!: (value: T | PromiseLike<T>) => void;
  const promise = new Promise<T>((promiseResolve) => {
    resolve = promiseResolve;
  });
  return { promise, resolve };
}

test("assistant copy feedback follows clipboard success without bubbling", async () => {
  const user = userEvent.setup();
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
  let parentClicks = 0;

  try {
    const view = render(
      <div
        onClick={() => {
          parentClicks += 1;
        }}
      >
        <AssistantActionRow content="Copied answer" isLoading={false} />
      </div>,
    );
    const copyButton = view.getByRole("button", { name: "Copy content" });

    await user.click(copyButton);
    await waitFor(() => {
      assert.deepEqual(writes, ["Copied answer"]);
      assert.ok(view.container.querySelector(".text-green-500"));
    });
    assert.equal(parentClicks, 0);

    fireEvent.blur(copyButton);
    fireEvent.focus(copyButton);
    const tooltip = await view.findByRole("tooltip");
    assert.equal(tooltip.textContent, "Copy content");
    assert.equal(copyButton.getAttribute("aria-describedby"), tooltip.id);
    view.unmount();
  } finally {
    if (originalClipboard) {
      Object.defineProperty(navigator, "clipboard", originalClipboard);
    } else {
      delete (navigator as { clipboard?: Clipboard }).clipboard;
    }
  }
});

test("older citation hydration cannot focus after a newer click", async () => {
  const citationA = chunkCitationTarget({
    documentId: "document-a",
    documentTitle: "Document A",
    chunkId: "chunk-a",
    pageIndices: [0],
    snippet: "Citation A",
  });
  const citationB = chunkCitationTarget({
    documentId: "document-b",
    documentTitle: "Document B",
    chunkId: "chunk-b",
    pageIndices: [1],
    snippet: "Citation B",
  });
  const message = messageWithRagSources(
    "Compare [source:chunk-a] with [source:chunk-b].",
    [citationA, citationB],
  );
  const hydratedA = deferred<CitationTarget>();
  const highlightCalls: string[] = [];
  const clearCalls: unknown[] = [];
  let focusRevision = 0;
  const user = userEvent.setup();
  const view = render(
    createElement(
      PdfViewerHighlightContext.Provider,
      {
        value: {
          clearDocumentHighlights: (target) => {
            clearCalls.push(target);
            return true;
          },
          highlightBackendDocumentRegions: async (documentId) => {
            highlightCalls.push(documentId);
            return true;
          },
          reserveDocumentHighlightFocus: () => {
            const reservationRevision = ++focusRevision;
            return {
              isCurrent: () => reservationRevision === focusRevision,
            };
          },
        },
      },
      createElement(AssistantMessage, {
        messageId: message.id,
        message,
        isLoading: false,
        onRegenerate: () => undefined,
        hydrateCitationTarget: async (target) =>
          target.id === citationA.id ? await hydratedA.promise : target,
      }),
    ),
  );
  const buttonA = await view.findByTitle("Citation A");

  await user.click(buttonA);
  const buttonB = await view.findByTitle("Citation B");
  await user.click(buttonB);
  await waitFor(() => {
    assert.deepEqual(highlightCalls, ["document-b"]);
  });

  await act(async () => {
    hydratedA.resolve(citationA);
    await hydratedA.promise;
  });

  assert.deepEqual(highlightCalls, ["document-b"]);
  assert.deepEqual(clearCalls, [{ type: "all" }, { type: "all" }]);
  assert.equal(
    (await view.findByTitle("Citation A")).className.includes("bg-amber-500"),
    false,
  );
  assert.equal(
    (await view.findByTitle("Citation B")).className.includes("bg-amber-500"),
    true,
  );
});

test("citation intent is shared across distinct assistant messages", async () => {
  const citationA = chunkCitationTarget({
    documentId: "document-a",
    documentTitle: "Document A",
    chunkId: "chunk-a",
    pageIndices: [0],
    snippet: "Citation A",
  });
  const citationB = chunkCitationTarget({
    documentId: "document-b",
    documentTitle: "Document B",
    chunkId: "chunk-b",
    pageIndices: [1],
    snippet: "Citation B",
  });
  const hydratedA = deferred<CitationTarget>();
  const highlightCalls: string[] = [];
  let focusRevision = 0;
  const user = userEvent.setup();
  const contextValue = {
    clearDocumentHighlights: () => true,
    highlightBackendDocumentRegions: async (
      documentId: string,
      _regions: CitationTarget["regions"],
      options?: { focusReservation?: { isCurrent: () => boolean } },
    ) => {
      if (!options?.focusReservation?.isCurrent()) return false;
      highlightCalls.push(documentId);
      return true;
    },
    reserveDocumentHighlightFocus: () => {
      const reservationRevision = ++focusRevision;
      return { isCurrent: () => reservationRevision === focusRevision };
    },
  };
  const messageA = messageWithRagSources("First [source:chunk-a].", [
    citationA,
  ]);
  const messageB = messageWithRagSources("Second [source:chunk-b].", [
    citationB,
  ]);
  const view = render(
    createElement(
      PdfViewerHighlightContext.Provider,
      { value: contextValue },
      createElement(AssistantMessage, {
        messageId: messageA.id,
        message: messageA,
        isLoading: false,
        onRegenerate: () => undefined,
        hydrateCitationTarget: async () => await hydratedA.promise,
      }),
      createElement(AssistantMessage, {
        messageId: messageB.id,
        message: messageB,
        isLoading: false,
        onRegenerate: () => undefined,
        hydrateCitationTarget: async (target) => target,
      }),
    ),
  );

  await user.click(await view.findByTitle("Citation A"));
  await user.click(await view.findByTitle("Citation B"));
  await waitFor(() => assert.deepEqual(highlightCalls, ["document-b"]));

  await act(async () => {
    hydratedA.resolve(citationA);
    await hydratedA.promise;
  });

  assert.deepEqual(highlightCalls, ["document-b"]);
});

import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import { register } from "node:module";
import test from "node:test";
import type { ComponentProps } from "react";
import { act, render, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";

import {
  chunkCitationTarget,
  messageWithRagSources,
} from "@/sections/chat/citations/test-fixtures";
import type { CitationTarget } from "@/sections/chat/citations/targets";
import type { AssistantChatMessage } from "@/lib/chat/types";
import { PdfViewerHighlightContext } from "@/sections/pdf-viewer/pdf-viewer-highlight-context";
import { AssistantMessageContent } from "./ai";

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

type AssistantMessageTestProps = ComponentProps<typeof AssistantMessageContent>;
type HighlightContextValue = ComponentProps<
  typeof PdfViewerHighlightContext.Provider
>["value"];

function renderAssistantMessages(
  highlightContext: HighlightContextValue,
  messages: AssistantMessageTestProps[],
) {
  return render(
    <PdfViewerHighlightContext.Provider value={highlightContext}>
      {messages.map((message, index) => (
        <AssistantMessageContent
          key={`${message.message.id}-${index}`}
          {...message}
        />
      ))}
    </PdfViewerHighlightContext.Provider>,
  );
}

test("narrowed persisted tool parts remain renderable", async () => {
  const message: AssistantChatMessage = {
    id: "assistant-tool",
    role: "assistant",
    parts: [
      {
        type: "tool-list_project_documents",
        toolCallId: "list-1",
        state: "output-available",
        input: {},
        output: [
          {
            id: "document-1",
            title: "Topology Notes",
            status: "fully_indexed",
          },
        ],
        title: "Listing documents",
      },
    ],
  };
  const view = renderAssistantMessages(
    {
      clearTransientHighlightOwner: () => true,
      highlightBackendDocumentRegions: async () => true,
      reserveDocumentHighlightFocus: () => ({ isCurrent: () => true }),
    },
    [{ message }],
  );

  await userEvent.setup().click(await view.findByText("Listing documents"));

  assert.match(view.container.textContent ?? "", /Topology Notes/);
  assert.match(view.container.textContent ?? "", /fully_indexed/);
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
  let focusRevision = 0;
  const user = userEvent.setup();
  const view = renderAssistantMessages(
    {
      clearTransientHighlightOwner: () => true,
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
    [
      {
        message,
        hydrateCitationTarget: async (target) =>
          target.id === citationA.id ? await hydratedA.promise : target,
      },
    ],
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
    clearTransientHighlightOwner: () => true,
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
  const view = renderAssistantMessages(contextValue, [
    {
      message: messageA,
      hydrateCitationTarget: async () => await hydratedA.promise,
    },
    {
      message: messageB,
      hydrateCitationTarget: async (target) => target,
    },
  ]);

  await user.click(await view.findByTitle("Citation A"));
  await user.click(await view.findByTitle("Citation B"));
  await waitFor(() => assert.deepEqual(highlightCalls, ["document-b"]));

  await act(async () => {
    hydratedA.resolve(citationA);
    await hydratedA.promise;
  });

  assert.deepEqual(highlightCalls, ["document-b"]);
});

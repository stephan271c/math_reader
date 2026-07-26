import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import test from "node:test";
import type { ComponentProps } from "react";
import { act, render, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";

import {
  chunkCitationTarget,
  messageWithRagSources,
  statementCitationTarget,
} from "@/sections/chat/citations/test-fixtures";
import type { CitationTarget } from "@/sections/chat/citations/targets";
import {
  buildAssistantCitationProjection,
  buildStreamingAssistantCitationProjection,
} from "@/sections/chat/citations/projection";
import {
  useAssistantCitations,
  type AssistantCitationProjectors,
} from "@/sections/chat/citations/use-assistant-citations";
import type { AssistantChatMessage } from "@/lib/chat/types";
import { PdfViewerHighlightContext } from "@/sections/pdf-viewer/pdf-viewer-highlight-context";
import { ensureCssModuleHooks } from "@/test/module-hooks";
import { AssistantMessageContent } from "./ai";

ensureCssModuleHooks();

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
  return render(assistantMessagesElement(highlightContext, messages));
}

function assistantMessagesElement(
  highlightContext: HighlightContextValue,
  messages: AssistantMessageTestProps[],
) {
  return (
    <PdfViewerHighlightContext.Provider value={highlightContext}>
      {messages.map((message, index) => (
        <AssistantMessageContent
          key={`${message.message.id}-${index}`}
          {...message}
        />
      ))}
    </PdfViewerHighlightContext.Provider>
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
    [{ isLoading: true, message }],
  );

  await userEvent.setup().click(await view.findByText("Listing documents"));

  assert.match(view.container.textContent ?? "", /Topology Notes/);
  assert.match(view.container.textContent ?? "", /fully_indexed/);
});

test("running prefixes keep explicit sources live and defer full citation annotation until settlement", async () => {
  const chunkTarget = chunkCitationTarget({
    documentId: "doc-1",
    documentTitle: "Alpha Notes",
    chunkId: "chunk_001",
    sourceRef: "chunk_001",
    pageIndices: [0],
    snippet: "Chunk source",
  });
  const statementTarget = statementCitationTarget({
    documentId: "doc-1",
    documentTitle: "Alpha Notes",
    statementIndex: 4,
    name: "Theorem 4.5",
    statementType: "Theorem",
    authorLabel: "4.5",
    pageIndices: [1],
    snippet: "Statement source",
  });
  const targetsByDocument = { "doc-1": [statementTarget] };
  const highlightContext: HighlightContextValue = {
    clearTransientHighlightOwner: () => true,
    highlightBackendDocumentRegions: async () => true,
    reserveDocumentHighlightFocus: () => ({ isCurrent: () => true }),
  };
  const messageAt = (text: string): AssistantChatMessage => ({
    ...messageWithRagSources(text, [chunkTarget]),
    metadata: {
      citation_context: { current_pdf_document_id: "doc-1" },
    },
  });
  const propsAt = (
    text: string,
    isLoading: boolean,
  ): AssistantMessageTestProps => ({
    isLoading,
    message: messageAt(text),
    statementCitationTargetsByDocument: targetsByDocument,
  });
  const view = render(
    assistantMessagesElement(highlightContext, [propsAt("Use Theorem", true)]),
  );

  for (const prefix of [
    "Use Theorem 4.5",
    "Use Theorem 4.5 with [source:chunk_001].",
  ]) {
    view.rerender(
      assistantMessagesElement(highlightContext, [propsAt(prefix, true)]),
    );
    await waitFor(() => {
      assert.equal((view.container.textContent ?? "").includes(prefix), true);
    });
    assert.equal(view.queryByTitle("Statement source"), null);
  }

  assert.ok(await view.findByTitle("Chunk source"));
  assert.match(view.container.textContent ?? "", /\[source:chunk_001\]/);

  view.rerender(
    assistantMessagesElement(highlightContext, [
      propsAt("Use Theorem 4.5 with [source:chunk_001].", false),
    ]),
  );

  assert.ok(await view.findByTitle("Statement source"));
  assert.ok(await view.findByTitle("Chunk source"));
  await waitFor(() => {
    assert.doesNotMatch(
      view.container.textContent ?? "",
      /\[source:chunk_001\]/,
    );
  });
});

test("active streamed prefixes do not rebuild an older settled projection", () => {
  const olderMessage: AssistantChatMessage = {
    id: "assistant-settled",
    parts: [{ type: "text", text: "Stable answer", state: "done" }],
    role: "assistant",
  };
  const settledCalls: string[] = [];
  const projectors: AssistantCitationProjectors = {
    settled: (message, targets) => {
      settledCalls.push(message.id);
      return buildAssistantCitationProjection(message, targets);
    },
    streaming: buildStreamingAssistantCitationProjection,
  };
  const statementTargets = {};

  function ProjectionHarness({
    activeMessage,
    activeIsRunning,
  }: {
    activeMessage: AssistantChatMessage;
    activeIsRunning: boolean;
  }) {
    useAssistantCitations(olderMessage, statementTargets, false, projectors);
    useAssistantCitations(
      activeMessage,
      statementTargets,
      activeIsRunning,
      projectors,
    );
    return null;
  }

  const activeMessage = (text: string): AssistantChatMessage => ({
    id: "assistant-active",
    parts: [{ type: "text", text, state: "streaming" }],
    role: "assistant",
  });
  const view = render(
    <ProjectionHarness
      activeIsRunning
      activeMessage={activeMessage("First")}
    />,
  );
  assert.deepEqual(settledCalls, ["assistant-settled"]);

  for (const prefix of ["First prefix", "First prefix and more"]) {
    view.rerender(
      <ProjectionHarness
        activeIsRunning
        activeMessage={activeMessage(prefix)}
      />,
    );
  }
  assert.deepEqual(settledCalls, ["assistant-settled"]);

  view.rerender(
    <ProjectionHarness
      activeIsRunning={false}
      activeMessage={{
        ...activeMessage("First prefix and more"),
        parts: [{ type: "text", text: "First prefix and more", state: "done" }],
      }}
    />,
  );
  assert.deepEqual(settledCalls, ["assistant-settled", "assistant-active"]);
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

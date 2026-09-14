import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import test from "node:test";
import type { ComponentProps } from "react";
import { act, render, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { Chat } from "@ai-sdk/react";
import { DefaultChatTransport } from "ai";

import {
  chunkCitationTarget,
  messageWithRagSources,
} from "@/sections/chat/citations/test-fixtures";
import { aiSdkPdfChatDataPartSchemas } from "@/lib/chat/ai-sdk-data-part-schemas";
import type { CitationTarget } from "@/sections/chat/citations/targets";
import type { AssistantChatMessage, PdfChatMessage } from "@/lib/chat/types";
import { PdfViewerHighlightContext } from "@/sections/pdf-viewer/pdf-viewer-highlight-context";
import { ensureCssModuleHooks } from "@/test/module-hooks";
import { AssistantMessageContent, AssistantMessageLoading } from "./ai";
import { formatAssistantDuration } from "./assistant-duration";

ensureCssModuleHooks();

test("assistant loading indicator exposes an accessible status", () => {
  const view = render(<AssistantMessageLoading />);
  assert.ok(
    view.getByRole("status", {
      name: "Assistant is responding",
    }),
  );
});

test("pending unified reader has a generic source label before input arrives", () => {
  const message: AssistantChatMessage = {
    id: "assistant-pending-read",
    role: "assistant",
    parts: [
      {
        type: "tool-read_source",
        toolCallId: "pending-read",
        state: "input-streaming",
      },
    ],
  };
  const view = renderAssistantMessages(
    {
      clearTransientHighlightOwner: () => true,
      navigateBackendDocumentRegions: async () => ({
        status: "applied" as const,
        viewerDocumentId: "viewer-test",
      }),
      highlightBackendDocumentRegions: async () => true,
      reserveDocumentHighlightFocus: () => ({ isCurrent: () => true }),
    },
    [{ message }],
  );

  assert.ok(view.getByRole("status", { name: "Reading source: In progress" }));
});

test("restored Wikipedia evidence renders artifact Markdown safely", async () => {
  const message: AssistantChatMessage = {
    id: "assistant-wikipedia",
    role: "assistant",
    parts: [
      {
        type: "tool-read_source",
        toolCallId: "wikipedia-fetch",
        state: "output-available",
        input: { summary: "Wikipedia: Synthetic Fixture Article" },
        output: null,
      },
      {
        type: "data-external-source-tool-result",
        id: "wikipedia-fetch",
        data: {
          source_statuses: [],
          entries: [
            {
              source: "wikipedia",
              source_key: "A/Synthetic_fixture_article",
              title: "Synthetic Fixture Article",
              canonical_url:
                "https://en.wikipedia.org/wiki/Synthetic_fixture_article",
              section: "Definition",
              content: "Model-visible numbered text.",
              previewMarkdown:
                "Rendered **display Markdown** with [unsafe link](https://example.com) and ![unsafe image](https://example.com/x.png).",
            },
          ],
        },
      },
    ],
  };
  const view = renderAssistantMessages(
    {
      clearTransientHighlightOwner: () => true,
      navigateBackendDocumentRegions: async () => ({
        status: "applied" as const,
        viewerDocumentId: "viewer-test",
      }),
      highlightBackendDocumentRegions: async () => true,
      reserveDocumentHighlightFocus: () => ({ isCurrent: () => true }),
    },
    [{ message }],
  );

  assert.ok(view.getByText("Wikipedia contributors · CC BY-SA"));
  assert.equal(
    view
      .getByRole("link", { name: "Synthetic Fixture Article" })
      .getAttribute("href"),
    "https://en.wikipedia.org/wiki/Synthetic_fixture_article",
  );
  const formatted = await view.findByText("display Markdown");
  assert.equal(formatted.tagName, "STRONG");
  assert.equal(view.queryByText("Model-visible numbered text."), null);
  assert.equal(view.queryByRole("link", { name: "unsafe link" }), null);
  assert.equal(view.queryByRole("img", { name: "unsafe image" }), null);
});

test("Wikipedia answer markers render from message-owned evidence after restoration", async () => {
  const message: AssistantChatMessage = {
    id: "assistant-wikipedia-citation",
    role: "assistant",
    parts: [
      {
        type: "text",
        text: "A test widget has a neutral token [source:ext_001].",
        state: "done",
      },
      {
        type: "data-external-source-tool-result",
        id: "wikipedia-read",
        data: {
          source_statuses: [],
          entries: [
            {
              source: "wikipedia",
              source_key: "Synthetic_fixture_article",
              title: "Synthetic Fixture Article",
              canonical_url:
                "https://en.wikipedia.org/wiki/Synthetic_fixture_article",
              content: "A neutral token satisfies $n \\diamond x=x$.",
              previewMarkdown: "A neutral token satisfies $n \\diamond x=x$.",
              sourceRef: "ext_001",
            },
          ],
        },
      },
    ],
  };
  const restored = JSON.parse(JSON.stringify(message)) as AssistantChatMessage;
  const view = renderAssistantMessages(
    {
      clearTransientHighlightOwner: () => true,
      navigateBackendDocumentRegions: async () => ({
        status: "applied" as const,
        viewerDocumentId: "viewer-test",
      }),
      highlightBackendDocumentRegions: async () => {
        throw new Error("External citations must not navigate the PDF");
      },
      reserveDocumentHighlightFocus: () => ({ isCurrent: () => true }),
    },
    [{ message: restored }],
  );
  const marker = await view.findByRole("link", {
    name: "Synthetic Fixture Article",
  });
  assert.equal(
    marker.getAttribute("href"),
    "https://en.wikipedia.org/wiki/Synthetic_fixture_article",
  );
  assert.equal(marker.getAttribute("target"), "_blank");
  assert.equal(view.queryByText(/\[source:ext_001\]/), null);
  await act(async () => view.unmount());
});

test("restored arXiv evidence shows exact text and canonical link", async () => {
  const message: AssistantChatMessage = {
    id: "assistant-arxiv",
    role: "assistant",
    parts: [
      {
        type: "tool-read_source",
        toolCallId: "arxiv-read",
        state: "output-available",
        input: { summary: "arXiv: 2012.40076v2" },
        output: null,
      },
      {
        type: "data-external-source-tool-result",
        id: "arxiv-read",
        data: {
          source_statuses: [],
          entries: [
            {
              source: "arxiv",
              source_key: "2012.40076v2",
              title: "Exact Paper",
              canonical_url: "https://arxiv.org/abs/2012.40076v2",
              section: "Main theorem",
              content: "Exact $x+y$ source window.",
              previewMarkdown: "Exact $x+y$ source window.",
            },
          ],
        },
      },
    ],
  };
  const view = renderAssistantMessages(
    {
      clearTransientHighlightOwner: () => true,
      navigateBackendDocumentRegions: async () => ({
        status: "applied" as const,
        viewerDocumentId: "viewer-test",
      }),
      highlightBackendDocumentRegions: async () => true,
      reserveDocumentHighlightFocus: () => ({ isCurrent: () => true }),
    },
    [{ message }],
  );

  assert.equal(
    view.getByRole("link", { name: "Exact Paper" }).getAttribute("href"),
    "https://arxiv.org/abs/2012.40076v2",
  );
  const preview = await view.findByText(
    (_text, element) =>
      element?.tagName === "P" &&
      element.textContent?.includes("Exact") === true &&
      element.textContent.includes("source window."),
  );
  assert.ok(preview.textContent?.includes("x+y"));
});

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

function assistantMessageSlotElement(
  highlightContext: HighlightContextValue,
  message: AssistantMessageTestProps,
) {
  return (
    <PdfViewerHighlightContext.Provider value={highlightContext}>
      <AssistantMessageContent {...message} />
    </PdfViewerHighlightContext.Provider>
  );
}

test("assistant duration formatter uses stable whole-second boundaries", () => {
  assert.equal(formatAssistantDuration(999), "<1 s");
  assert.equal(formatAssistantDuration(1_000), "1 s");
  assert.equal(formatAssistantDuration(59_999), "59 s");
  assert.equal(formatAssistantDuration(60_000), "1 m 0 s");
  assert.equal(formatAssistantDuration(127_000), "2 m 7 s");
});

test("activity uses stable active labels and preserves disclosure state when server durations settle", async () => {
  const running: AssistantChatMessage = {
    id: "assistant-activity",
    role: "assistant",
    parts: [
      {
        type: "reasoning",
        text: "Inspect the source",
        state: "streaming",
      },
      {
        type: "tool-list_project_documents",
        toolCallId: "list-activity",
        state: "input-available",
        input: { summary: "List available documents" },
        title: "Listing documents",
      },
    ],
  };
  const highlightContext = {
    clearTransientHighlightOwner: () => true,
    navigateBackendDocumentRegions: async () => ({
      status: "applied" as const,
      viewerDocumentId: "viewer-test",
    }),
    highlightBackendDocumentRegions: async () => true,
    reserveDocumentHighlightFocus: () => ({ isCurrent: () => true }),
  };
  const view = renderAssistantMessages(highlightContext, [
    { isLoading: true, message: running },
  ]);
  const user = userEvent.setup();

  const working = view.getByText("Working…").closest("details");
  assert.ok(working instanceof HTMLElement);
  assert.equal(working.tagName, "DETAILS");
  assert.equal((working as HTMLDetailsElement).open, true);
  assert.ok(view.getByText("Listing documents"));
  assert.equal(view.queryByText("Inspect the source"), null);
  assert.equal(view.queryByText(/^Working for /), null);
  assert.equal(view.queryByText(/^Thinking for /), null);
  await user.click(view.getByText("Thinking"));
  assert.ok(await view.findByText("Inspect the source"));

  const completed: AssistantChatMessage = {
    ...running,
    metadata: { activity_segment_durations_ms: [18_000] },
    parts: running.parts.map((part) =>
      part.type === "reasoning"
        ? {
            ...part,
            state: "done",
            providerMetadata: { mathReader: { durationMs: 8_000 } },
          }
        : part,
    ),
  };
  view.rerender(
    assistantMessagesElement(highlightContext, [
      { isLoading: false, message: completed },
    ]),
  );

  const worked = view.getByText("Worked for 18 s").closest("details");
  assert.ok(worked instanceof HTMLElement);
  assert.equal(worked.tagName, "DETAILS");
  assert.equal((worked as HTMLDetailsElement).open, true);
  const thought = view.getByText("Thought for 8 s").closest("details");
  assert.ok(thought instanceof HTMLElement);
  assert.equal((thought as HTMLDetailsElement).open, true);
  assert.ok(view.getByText("Inspect the source"));
});

test("a replacement assistant in the same slot receives the active default disclosure state", async () => {
  const highlightContext = {
    clearTransientHighlightOwner: () => true,
    navigateBackendDocumentRegions: async () => ({
      status: "applied" as const,
      viewerDocumentId: "viewer-test",
    }),
    highlightBackendDocumentRegions: async () => true,
    reserveDocumentHighlightFocus: () => ({ isCurrent: () => true }),
  };
  const completed: AssistantChatMessage = {
    id: "assistant-completed-before-regenerate",
    role: "assistant",
    metadata: { activity_segment_durations_ms: [4_000] },
    parts: [
      {
        type: "reasoning",
        text: "Completed thought",
        state: "done",
        providerMetadata: { mathReader: { durationMs: 2_000 } },
      },
    ],
  };
  const replacement: AssistantChatMessage = {
    id: "assistant-active-after-regenerate",
    role: "assistant",
    parts: [
      {
        type: "reasoning",
        text: "Replacement thought",
        state: "streaming",
      },
    ],
  };
  const view = render(
    assistantMessageSlotElement(highlightContext, { message: completed }),
  );
  const user = userEvent.setup();

  await user.click(view.getByText("Worked for 4 s"));
  await user.click(view.getByText("Worked for 4 s"));
  const completedActivity = view.getByText("Worked for 4 s").closest("details");
  assert.ok(completedActivity instanceof HTMLElement);
  assert.equal((completedActivity as HTMLDetailsElement).open, false);

  view.rerender(
    assistantMessageSlotElement(highlightContext, {
      isLoading: true,
      message: replacement,
    }),
  );

  const replacementActivity = view.getByText("Working…").closest("details");
  assert.ok(replacementActivity instanceof HTMLElement);
  assert.equal((replacementActivity as HTMLDetailsElement).open, true);
  assert.ok(view.getByText("Thinking"));
  assert.equal(view.queryByText("Worked for 4 s"), null);
  assert.equal(view.queryByText("Completed thought"), null);
});

test("a replacement assistant does not inherit expanded reasoning in the same slot", async () => {
  const highlightContext = {
    clearTransientHighlightOwner: () => true,
    navigateBackendDocumentRegions: async () => ({
      status: "applied" as const,
      viewerDocumentId: "viewer-test",
    }),
    highlightBackendDocumentRegions: async () => true,
    reserveDocumentHighlightFocus: () => ({ isCurrent: () => true }),
  };
  const first: AssistantChatMessage = {
    id: "assistant-expanded-before-replacement",
    role: "assistant",
    metadata: { activity_segment_durations_ms: [6_000] },
    parts: [
      {
        type: "reasoning",
        text: "First expanded thought",
        state: "done",
        providerMetadata: { mathReader: { durationMs: 2_000 } },
      },
    ],
  };
  const replacement: AssistantChatMessage = {
    id: "assistant-collapsed-after-replacement",
    role: "assistant",
    metadata: { activity_segment_durations_ms: [7_000] },
    parts: [
      {
        type: "reasoning",
        text: "Fresh replacement thought",
        state: "done",
        providerMetadata: { mathReader: { durationMs: 3_000 } },
      },
    ],
  };
  const view = render(
    assistantMessageSlotElement(highlightContext, { message: first }),
  );
  const user = userEvent.setup();

  await user.click(view.getByText("Worked for 6 s"));
  await user.click(view.getByText("Thought for 2 s"));
  assert.ok(view.getByText("First expanded thought"));

  view.rerender(
    assistantMessageSlotElement(highlightContext, { message: replacement }),
  );

  const replacementActivity = view
    .getByText("Worked for 7 s")
    .closest("details");
  assert.ok(replacementActivity instanceof HTMLElement);
  assert.equal((replacementActivity as HTMLDetailsElement).open, false);
  assert.equal(view.queryByText("First expanded thought"), null);
  assert.equal(view.queryByText("Fresh replacement thought"), null);

  await user.click(view.getByText("Worked for 7 s"));
  assert.equal(view.queryByText("Fresh replacement thought"), null);
  await user.click(view.getByText("Thought for 3 s"));
  assert.ok(view.getByText("Fresh replacement thought"));
});

test("streaming reasoning remains active after final text begins until metadata settles", () => {
  const message: AssistantChatMessage = {
    id: "assistant-final-text-before-metadata",
    role: "assistant",
    parts: [
      { type: "reasoning", text: "Still settling", state: "streaming" },
      { type: "text", text: "Visible answer", state: "streaming" },
    ],
  };
  const view = renderAssistantMessages(
    {
      clearTransientHighlightOwner: () => true,
      navigateBackendDocumentRegions: async () => ({
        status: "applied" as const,
        viewerDocumentId: "viewer-test",
      }),
      highlightBackendDocumentRegions: async () => true,
      reserveDocumentHighlightFocus: () => ({ isCurrent: () => true }),
    },
    [{ isLoading: true, message }],
  );
  assert.ok(view.getByText("Working…"));
  assert.ok(view.getByText("Thinking"));
  assert.ok(view.getByText("Visible answer"));
});

test("stopped streaming reasoning is labeled interrupted", () => {
  const message: AssistantChatMessage = {
    id: "assistant-interrupted-thought",
    role: "assistant",
    parts: [
      {
        type: "reasoning",
        text: "Incomplete reasoning",
        state: "streaming",
        providerMetadata: { mathReader: { durationMs: 2_000 } },
      },
    ],
  };
  const view = renderAssistantMessages(
    {
      clearTransientHighlightOwner: () => true,
      navigateBackendDocumentRegions: async () => ({
        status: "applied" as const,
        viewerDocumentId: "viewer-test",
      }),
      highlightBackendDocumentRegions: async () => true,
      reserveDocumentHighlightFocus: () => ({ isCurrent: () => true }),
    },
    [{ isLoading: false, message }],
  );
  assert.ok(view.getByText("Thinking interrupted"));
  assert.equal(view.queryByText("Thought for 2 s"), null);
});

test("three persisted reasoning blocks retain independent durations around tools", () => {
  const message: AssistantChatMessage = {
    id: "assistant-three-thoughts",
    role: "assistant",
    metadata: { activity_segment_durations_ms: [12_000] },
    parts: [
      {
        type: "reasoning",
        text: "Repeated thought",
        state: "done",
        providerMetadata: { mathReader: { durationMs: 1_000 } },
      },
      {
        type: "tool-list_project_documents",
        toolCallId: "list-three-thoughts",
        state: "output-available",
        input: { summary: "List documents" },
        output: null,
      },
      {
        type: "reasoning",
        text: "Repeated thought",
        state: "done",
        providerMetadata: { mathReader: { durationMs: 2_000 } },
      },
      {
        type: "tool-read_source",
        toolCallId: "read-three-thoughts",
        state: "output-available",
        input: { summary: "Read source" },
        output: null,
      },
      {
        type: "reasoning",
        text: "Repeated thought",
        state: "done",
        providerMetadata: { mathReader: { durationMs: 3_000 } },
      },
    ],
  };
  const view = renderAssistantMessages(
    {
      clearTransientHighlightOwner: () => true,
      navigateBackendDocumentRegions: async () => ({
        status: "applied" as const,
        viewerDocumentId: "viewer-test",
      }),
      highlightBackendDocumentRegions: async () => true,
      reserveDocumentHighlightFocus: () => ({ isCurrent: () => true }),
    },
    [{ message }],
  );
  assert.ok(view.getByText("Worked for 12 s"));
  assert.ok(view.getByText("Thought for 1 s"));
  assert.ok(view.getByText("Thought for 2 s"));
  assert.ok(view.getByText("Thought for 3 s"));
});

test("structured tool results do not split one completed activity disclosure", () => {
  const message: AssistantChatMessage = {
    id: "assistant-ordered-parts",
    role: "assistant",
    metadata: {
      activity_segment_durations_ms: [12_000],
    },
    parts: [
      {
        type: "reasoning",
        text: "Inspect the documents",
        state: "done",
        providerMetadata: { mathReader: { durationMs: 2_000 } },
      },
      {
        type: "tool-list_project_documents",
        toolCallId: "list-ordered-parts",
        state: "output-available",
        input: { summary: "List documents in order" },
        output: null,
      },
      {
        type: "data-project-documents-result",
        id: "list-ordered-parts-result",
        data: {
          document_count: 1,
          documents: [{ title: "Notes", status: "fully_indexed" }],
          omitted_count: 0,
          truncated: false,
        },
      },
      {
        type: "reasoning",
        text: "Read the relevant source",
        state: "done",
        providerMetadata: { mathReader: { durationMs: 3_000 } },
      },
      {
        type: "tool-read_source",
        toolCallId: "read-ordered-parts",
        state: "output-available",
        input: { summary: "Read the relevant source" },
        output: null,
      },
      {
        type: "data-read-file-result",
        id: "read-ordered-parts-result",
        data: {
          document_title: "Notes",
          show_document_label: false,
          requested_offset: 1,
          effective_limit: 5,
          start_line: 1,
          end_line: 5,
          total_lines: 5,
          preview: "00001 | Relevant source text",
        },
      },
    ],
  };
  const view = renderAssistantMessages(
    {
      clearTransientHighlightOwner: () => true,
      navigateBackendDocumentRegions: async () => ({
        status: "applied" as const,
        viewerDocumentId: "viewer-test",
      }),
      highlightBackendDocumentRegions: async () => true,
      reserveDocumentHighlightFocus: () => ({ isCurrent: () => true }),
    },
    [{ message }],
  );

  const activity = view.getByText("Worked for 12 s").closest("details");
  assert.ok(activity instanceof HTMLElement);
  assert.equal(view.queryByText("Work details"), null);
  assert.ok(view.getByText("Thought for 2 s"));
  assert.ok(view.getByText("Thought for 3 s"));
  const listStatus = view.getByRole("status", {
    name: "list project documents: Completed",
  });
  const readStatus = view.getByRole("status", {
    name: "Reading source: Completed",
  });
  assert.equal(activity.contains(listStatus), true);
  assert.equal(activity.contains(readStatus), true);
});

test("user-visible assistant text is the only activity segment boundary", () => {
  const message: AssistantChatMessage = {
    id: "assistant-interleaved-response",
    role: "assistant",
    metadata: {
      activity_segment_durations_ms: [4_000, 6_000],
    },
    parts: [
      {
        type: "reasoning",
        text: "Inspect the documents",
        state: "done",
        providerMetadata: { mathReader: { durationMs: 2_000 } },
      },
      {
        type: "tool-list_project_documents",
        toolCallId: "list-before-response",
        state: "output-available",
        input: { summary: "List documents" },
        output: null,
      },
      {
        type: "data-project-documents-result",
        id: "list-before-response-result",
        data: {
          document_count: 0,
          documents: [],
          omitted_count: 0,
          truncated: false,
        },
      },
      { type: "text", text: "I found the relevant document.", state: "done" },
      {
        type: "reasoning",
        text: "Inspect the source",
        state: "done",
        providerMetadata: { mathReader: { durationMs: 3_000 } },
      },
      {
        type: "tool-read_source",
        toolCallId: "read-after-response",
        state: "output-available",
        input: { summary: "Read the source" },
        output: null,
      },
    ],
  };
  const view = renderAssistantMessages(
    {
      clearTransientHighlightOwner: () => true,
      navigateBackendDocumentRegions: async () => ({
        status: "applied" as const,
        viewerDocumentId: "viewer-test",
      }),
      highlightBackendDocumentRegions: async () => true,
      reserveDocumentHighlightFocus: () => ({ isCurrent: () => true }),
    },
    [{ message }],
  );

  const firstActivity = view.getByText("Worked for 4 s").closest("details");
  const response = view.getByText("I found the relevant document.");
  const secondActivity = view.getByText("Worked for 6 s").closest("details");
  assert.ok(firstActivity instanceof HTMLElement);
  assert.ok(secondActivity instanceof HTMLElement);
  assert.notEqual(
    firstActivity.compareDocumentPosition(response) &
      Node.DOCUMENT_POSITION_FOLLOWING,
    0,
  );
  assert.notEqual(
    response.compareDocumentPosition(secondActivity) &
      Node.DOCUMENT_POSITION_FOLLOWING,
    0,
  );
});

function expandableSummary(status: HTMLElement): HTMLElement {
  const summary = status.querySelector("summary");
  assert.ok(summary instanceof HTMLElement);
  const chevron = summary.querySelector(".lucide-chevron-down");
  assert.ok(chevron);
  assert.ok(chevron.classList.contains("group-open:rotate-180"));
  return summary;
}

test("tool summaries expose their current state and relevant context", () => {
  const message: AssistantChatMessage = {
    id: "assistant-tool",
    role: "assistant",
    parts: [
      {
        type: "tool-list_project_documents",
        toolCallId: "list-1",
        state: "output-available",
        input: { summary: "Listed project documents" },
        output: null,
        title: "Listing documents",
      },
      {
        type: "tool-search_project",
        toolCallId: "retrieve-1",
        state: "input-available",
        input: { summary: "Searching the project" },
        title: "Retrieving context",
      },
      {
        type: "tool-search_statements",
        toolCallId: "statement-1",
        state: "output-error",
        input: { summary: "Query: unknown statement" },
        errorText: "Statement search failed.",
        title: "Searching statements",
      },
    ],
  };
  const view = renderAssistantMessages(
    {
      clearTransientHighlightOwner: () => true,
      navigateBackendDocumentRegions: async () => ({
        status: "applied" as const,
        viewerDocumentId: "viewer-test",
      }),
      highlightBackendDocumentRegions: async () => true,
      reserveDocumentHighlightFocus: () => ({ isCurrent: () => true }),
    },
    [{ isLoading: true, message }],
  );

  assert.match(view.container.textContent ?? "", /Listing documents/);
  assert.ok(view.getByRole("status", { name: "Listing documents: Completed" }));
  assert.ok(
    view.getByRole("status", { name: "Retrieving context: In progress" }),
  );
  assert.ok(view.getByRole("status", { name: "Searching statements: Failed" }));
  assert.match(view.container.textContent ?? "", /Searching the project/);
  assert.match(view.container.textContent ?? "", /Query: unknown statement/);
  assert.match(view.container.textContent ?? "", /Statement search failed\./);
});

test("completed retrieval cards keep the query and navigate tool-local sources", async () => {
  const highlighted: Array<{
    documentId: string;
    pageIndices: readonly number[] | undefined;
  }> = [];
  const message: AssistantChatMessage = {
    id: "assistant-tool-retrieval",
    role: "assistant",
    parts: [
      {
        type: "tool-search_project",
        toolCallId: "retrieve-1",
        state: "output-available",
        input: { summary: "Query: locally small category" },
        output: null,
        title: "Retrieving context",
      },
      {
        type: "data-rag-sources",
        id: "retrieve-1",
        data: {
          sources: [
            {
              citationId: "doc-1:chunk:chunk-1",
              sourceRef: "chunk-1",
              documentId: "doc-1",
              title: "Category Notes",
              chunkId: "chunk-1",
              regions: [
                { page_index: 3, rect: { x0: 1, y0: 2, x1: 3, y1: 4 } },
              ],
              snippet:
                "A category is locally small when each hom-class is a set.",
              companions: [],
            },
          ],
        },
      },
    ],
  };
  const view = renderAssistantMessages(
    {
      clearTransientHighlightOwner: () => true,
      navigateBackendDocumentRegions: async () => ({
        status: "applied" as const,
        viewerDocumentId: "viewer-test",
      }),
      highlightBackendDocumentRegions: async (
        documentId,
        _regions,
        options,
      ) => {
        highlighted.push({ documentId, pageIndices: options?.pageIndices });
        return true;
      },
      reserveDocumentHighlightFocus: () => ({ isCurrent: () => true }),
    },
    [{ message }],
  );
  const user = userEvent.setup();
  const status = view.getByRole("status", {
    name: "Retrieving context: Completed",
  });
  const summary = expandableSummary(status);
  assert.equal((status as HTMLDetailsElement).open, false);
  assert.match(status.textContent ?? "", /Query: locally small category/);

  await user.click(summary);
  assert.equal((status as HTMLDetailsElement).open, true);
  await user.click(summary);
  assert.equal((status as HTMLDetailsElement).open, false);
  summary.focus();
  assert.equal(document.activeElement, summary);
  assert.equal(summary.tabIndex, 0);
  // JSDOM does not implement the browser's native summary key activation.
  // Chromium keyboard coverage lives in resumable-chat-lifecycle.spec.ts.
  await user.click(summary);
  assert.match(
    status.textContent ?? "",
    /A category is locally small when each hom-class is a set\./,
  );
  const sourceList = view.getByRole("region", {
    name: "Retrieved context sources",
  });
  assert.ok(sourceList.classList.contains("overflow-y-auto"));
  assert.ok(sourceList.classList.contains("overscroll-contain"));
  assert.ok(sourceList.classList.contains("max-h-[min(32rem,60dvh)]"));
  assert.equal(sourceList.tabIndex, 0);
  await user.click(view.getByRole("button", { name: "Source 1" }));

  await waitFor(() =>
    assert.deepEqual(highlighted, [{ documentId: "doc-1", pageIndices: [3] }]),
  );
});

test("one RAG source click highlights companions while navigating to the primary", async () => {
  const highlightCalls: Array<{
    regions: CitationTarget["regions"];
    pageIndices: readonly number[] | undefined;
    navigationRegions: CitationTarget["regions"] | undefined;
    navigationPageIndices: readonly number[] | undefined;
  }> = [];
  const message: AssistantChatMessage = {
    id: "assistant-rag-companion-click",
    role: "assistant",
    parts: [
      {
        type: "data-rag-sources",
        id: "retrieve-companions",
        data: {
          sources: [
            {
              citationId: "doc-1:chunk:chunk-45",
              sourceRef: "chunk-45",
              documentId: "doc-1",
              title: "Category Notes",
              chunkId: "chunk-45",
              regions: [
                { page_index: 3, rect: { x0: 1, y0: 2, x1: 3, y1: 4 } },
              ],
              snippet: "Theorem 4.5 statement",
              companions: [
                {
                  statementIndex: 45,
                  name: "Theorem 4.5",
                  partKind: "proof",
                  regions: [
                    { page_index: 9, rect: { x0: 5, y0: 6, x1: 7, y1: 8 } },
                  ],
                },
                {
                  statementIndex: 46,
                  name: "Lemma 4.6",
                  partKind: "statement",
                  regions: [],
                },
              ],
            },
          ],
        },
      },
      { type: "text", text: "Use [source:chunk-45].", state: "done" },
    ],
  };
  const view = renderAssistantMessages(
    {
      clearTransientHighlightOwner: () => true,
      navigateBackendDocumentRegions: async () => ({
        status: "applied" as const,
        viewerDocumentId: "viewer-test",
      }),
      highlightBackendDocumentRegions: async (
        _documentId,
        regions,
        options,
      ) => {
        highlightCalls.push({
          regions,
          pageIndices: options?.pageIndices,
          navigationRegions: options?.navigationRegions,
          navigationPageIndices: options?.navigationPageIndices,
        });
        return true;
      },
      reserveDocumentHighlightFocus: () => ({ isCurrent: () => true }),
    },
    [{ message }],
  );
  const user = userEvent.setup();

  await user.click(
    view.getByRole("button", { name: "Category Notes (chunk-45)" }),
  );

  await waitFor(() =>
    assert.deepEqual(highlightCalls, [
      {
        regions: [
          { page_index: 3, bbox_2d: [1, 2, 3, 4] },
          { page_index: 9, bbox_2d: [5, 6, 7, 8] },
        ],
        pageIndices: [3, 9],
        navigationRegions: [{ page_index: 3, bbox_2d: [1, 2, 3, 4] }],
        navigationPageIndices: [3],
      },
    ]),
  );
});

test("statement tool markers hydrate missing geometry before navigation", async () => {
  const highlighted: string[] = [];
  let hydratedTargetId: string | null = null;
  const message: AssistantChatMessage = {
    id: "assistant-tool-statement",
    role: "assistant",
    parts: [
      {
        type: "tool-search_statements",
        toolCallId: "statement-1",
        state: "output-available",
        input: { summary: "Query: theorem 4.5" },
        output: null,
        title: "Using statement search",
      },
      {
        type: "data-statement-search-source",
        id: "statement-1",
        data: {
          citationId: "doc-1:statement:4",
          documentId: "doc-1",
          title: "Category Notes",
          statementIndex: 4,
          name: "Theorem 4.5",
          regions: [],
          snippet: "Every locally small category has the stated property.",
        },
      },
    ],
  };
  const view = renderAssistantMessages(
    {
      clearTransientHighlightOwner: () => true,
      navigateBackendDocumentRegions: async () => ({
        status: "applied" as const,
        viewerDocumentId: "viewer-test",
      }),
      highlightBackendDocumentRegions: async (documentId) => {
        highlighted.push(documentId);
        return true;
      },
      reserveDocumentHighlightFocus: () => ({ isCurrent: () => true }),
    },
    [
      {
        message,
        hydrateCitationTarget: async (target) => {
          hydratedTargetId = target.id;
          if (target.kind === "external-source") return target;
          return {
            ...target,
            pageIndices: [4],
            regions: [{ page_index: 4, bbox_2d: [1, 2, 3, 4] }],
          };
        },
      },
    ],
  );
  const user = userEvent.setup();

  const statementStatus = view.getByRole("status", {
    name: "Using statement search: Completed",
  });
  await user.click(expandableSummary(statementStatus));
  await user.click(view.getByRole("button", { name: "Theorem 4.5" }));

  await waitFor(() => assert.equal(hydratedTargetId, "doc-1:statement:4"));
  await waitFor(() => assert.deepEqual(highlighted, ["doc-1"]));
});

test("read and document-list cards render bounded result summaries", async () => {
  const message: AssistantChatMessage = {
    id: "assistant-tool-summaries",
    role: "assistant",
    parts: [
      {
        type: "tool-read_source",
        toolCallId: "read-1",
        state: "output-available",
        input: { summary: "Starting at line 9, up to 20 lines" },
        output: null,
        title: "Reading PDF markdown",
      },
      {
        type: "data-read-file-result",
        id: "read-1",
        data: {
          document_title: "Notes",
          show_document_label: false,
          requested_offset: 9,
          effective_limit: 20,
          start_line: 9,
          end_line: 12,
          total_lines: 12,
          preview: "00009 | Actual returned text",
        },
      },
      {
        type: "tool-read_source",
        toolCallId: "read-no-target",
        state: "output-available",
        input: { summary: "Starting at line 1, up to 5 lines" },
        output: null,
        title: "Reading PDF markdown without geometry",
      },
      {
        type: "data-read-file-result",
        id: "read-no-target",
        data: {
          document_title: "Notes",
          show_document_label: false,
          requested_offset: 1,
          effective_limit: 5,
          start_line: 1,
          end_line: 5,
          total_lines: 10,
          preview: "00001 | Returned text",
        },
      },
      {
        type: "tool-list_project_documents",
        toolCallId: "list-1",
        state: "output-available",
        input: { summary: "All project documents" },
        output: null,
        title: "Listing documents",
      },
      {
        type: "data-project-documents-result",
        id: "list-1",
        data: {
          document_count: 7,
          documents: [{ title: "Notes", status: "fully_indexed" }],
          omitted_count: 6,
          truncated: true,
        },
      },
    ],
  };
  const view = renderAssistantMessages(
    {
      clearTransientHighlightOwner: () => true,
      navigateBackendDocumentRegions: async () => ({
        status: "applied" as const,
        viewerDocumentId: "viewer-test",
      }),
      highlightBackendDocumentRegions: async () => true,
      reserveDocumentHighlightFocus: () => ({ isCurrent: () => true }),
    },
    [{ message }],
  );
  const user = userEvent.setup();

  const readStatus = view.getByRole("status", {
    name: "Reading PDF markdown: Completed",
  });
  await user.click(expandableSummary(readStatus));
  assert.match(
    view.getByRole("status", { name: "Reading PDF markdown: Completed" })
      .textContent ?? "",
    /Requested lines 9–28; read lines 9–12 of 12\./,
  );
  assert.ok(view.getByText("00009 | Actual returned text"));
  assert.match(
    readStatus.textContent ?? "",
    /No navigable highlight is available for this line range\./,
  );
  assert.equal(
    view.queryByText(/Source marks the exact returned line range/),
    null,
  );

  const listCard = view.getByRole("status", {
    name: "Listing documents: Completed",
  });
  await user.click(expandableSummary(listCard));
  assert.match(
    listCard.textContent ?? "",
    /7 documents returned; more are available/,
  );
  assert.match(listCard.textContent ?? "", /and 6 more/);
  assert.match(listCard.textContent ?? "", /Notes/);
  assert.match(listCard.textContent ?? "", /Indexed/);

  const noTargetCard = view.getByRole("status", {
    name: "Reading PDF markdown without geometry: Completed",
  });
  await user.click(expandableSummary(noTargetCard));
  assert.ok(
    view.getAllByText(
      "No navigable highlight is available for this line range.",
    ).length >= 1,
  );
  assert.equal(
    noTargetCard.textContent?.includes(
      "Source marks the exact returned line range",
    ),
    false,
  );
});

test("unified project read renders one exact-range marker and navigates all regions", async () => {
  const highlighted: unknown[] = [];
  const message: AssistantChatMessage = {
    id: "assistant-read-source",
    role: "assistant",
    parts: [
      {
        type: "tool-read_source",
        toolCallId: "read-source-1",
        state: "output-available",
        input: { summary: "Starting at line 20, up to 10 lines" },
        output: null,
        title: "Reading PDF markdown",
      },
      {
        type: "data-read-file-result",
        id: "read-source-1",
        data: {
          document_title: "Other Notes",
          show_document_label: true,
          requested_offset: 20,
          effective_limit: 10,
          start_line: 20,
          end_line: 29,
          total_lines: 40,
          preview: "00020 | Actual returned text",
          source: {
            citationId: "doc-other:read:20-29",
            documentId: "doc-other",
            title: "Other Notes",
            startLine: 20,
            endLine: 29,
            regions: [
              { page_index: 4, rect: { x0: 1, y0: 2, x1: 3, y1: 4 } },
              { page_index: 5, rect: { x0: 5, y0: 6, x1: 7, y1: 8 } },
            ],
          },
        },
      },
    ],
  };
  const view = renderAssistantMessages(
    {
      clearTransientHighlightOwner: () => true,
      navigateBackendDocumentRegions: async () => ({
        status: "applied" as const,
        viewerDocumentId: "viewer-test",
      }),
      highlightBackendDocumentRegions: async (documentId, regions, options) => {
        highlighted.push({
          documentId,
          regions,
          pageIndices: options?.pageIndices,
        });
        return true;
      },
      reserveDocumentHighlightFocus: () => ({ isCurrent: () => true }),
    },
    [{ message }],
  );
  const user = userEvent.setup();

  const status = view.getByRole("status", {
    name: "Reading PDF markdown: Completed",
  });
  await user.click(expandableSummary(status));
  assert.ok(view.getByText("Other Notes"));
  assert.equal(
    view.getAllByText("Source marks the exact returned line range.").length,
    1,
  );
  assert.equal(view.getAllByRole("button", { name: /^Source \d+$/ }).length, 1);
  await user.click(view.getByRole("button", { name: "Source 1" }));

  await waitFor(() =>
    assert.deepEqual(highlighted, [
      {
        documentId: "doc-other",
        regions: [
          { page_index: 4, bbox_2d: [1, 2, 3, 4] },
          { page_index: 5, bbox_2d: [5, 6, 7, 8] },
        ],
        pageIndices: [4, 5],
      },
    ]),
  );
});

test("malformed source parts are rejected at stream ingestion", async () => {
  const stream = [
    'data: {"type":"start","messageId":"assistant-malformed"}',
    'data: {"type":"text-start","id":"text-malformed"}',
    'data: {"type":"text-delta","id":"text-malformed","delta":"Safe answer"}',
    'data: {"type":"text-end","id":"text-malformed"}',
    'data: {"type":"data-rag-sources","id":"sources-malformed","data":{"toolCallId":7,"sources":[{"sourceId":false,"documentId":3}]}}',
    'data: {"type":"finish","finishReason":"stop"}',
    "data: [DONE]",
    "",
  ].join("\n\n");
  const chat = new Chat<PdfChatMessage>({
    dataPartSchemas: aiSdkPdfChatDataPartSchemas,
    id: "thread-malformed",
    transport: new DefaultChatTransport<PdfChatMessage>({
      api: "/unused",
      fetch: async () =>
        new Response(stream, {
          headers: {
            "content-type": "text/event-stream",
            "x-vercel-ai-ui-message-stream": "v1",
          },
        }),
    }),
  });

  await chat.sendMessage({
    id: "human-malformed",
    parts: [{ type: "text", text: "Question" }],
    role: "user",
  });
  const parsedAssistant = chat.messages.at(-1);
  assert.ok(parsedAssistant?.role === "assistant");
  assert.equal(chat.status, "error");
  assert.match(
    chat.error?.message ?? "",
    /validation failed[\s\S]*data-rag-sources/i,
  );
  assert.equal(
    parsedAssistant.parts.some((part) => part.type === "data-rag-sources"),
    false,
  );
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
  const highlightContext: HighlightContextValue = {
    clearTransientHighlightOwner: () => true,
    navigateBackendDocumentRegions: async () => ({
      status: "applied" as const,
      viewerDocumentId: "viewer-test",
    }),
    highlightBackendDocumentRegions: async () => true,
    reserveDocumentHighlightFocus: () => ({ isCurrent: () => true }),
  };
  const messageAt = (text: string, settled: boolean): AssistantChatMessage => {
    const message = messageWithRagSources(text, [chunkTarget]);
    const mentionStart = text.indexOf("Theorem 4.5");
    return {
      ...message,
      metadata: {
        citation_context: { current_pdf_document_id: "doc-1" },
      },
      parts:
        settled && mentionStart >= 0
          ? [
              ...message.parts,
              {
                type: "data-statement-mention-annotations",
                data: {
                  occurrences: [
                    {
                      text_part_index: 1,
                      start_utf16: mentionStart,
                      end_utf16: mentionStart + "Theorem 4.5".length,
                      overlap_group: null,
                      statement_index: 4,
                      statement_name: "Theorem 4.5",
                      snippet: null,
                    },
                  ],
                },
              },
            ]
          : message.parts,
    };
  };
  const propsAt = (
    text: string,
    isLoading: boolean,
  ): AssistantMessageTestProps => ({
    isLoading,
    message: messageAt(text, !isLoading),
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
    assert.equal(view.queryByRole("button", { name: "Theorem 4.5" }), null);
  }

  assert.ok(await view.findByRole("button", { name: "[1]" }));
  assert.match(view.container.textContent ?? "", /\[source:chunk_001\]/);

  view.rerender(
    assistantMessagesElement(highlightContext, [
      propsAt("Use Theorem 4.5 with [source:chunk_001].", false),
    ]),
  );

  assert.ok(await view.findByRole("button", { name: "Theorem 4.5" }));
  assert.ok(await view.findByRole("button", { name: /Alpha Notes/ }));
  await waitFor(() => {
    assert.doesNotMatch(
      view.container.textContent ?? "",
      /\[source:chunk_001\]/,
    );
  });
});

test("an incomplete current-document projection stays message-local and converges when annotations arrive", async () => {
  const highlightContext: HighlightContextValue = {
    clearTransientHighlightOwner: () => true,
    navigateBackendDocumentRegions: async () => ({
      status: "applied" as const,
      viewerDocumentId: "viewer-test",
    }),
    highlightBackendDocumentRegions: async () => true,
    reserveDocumentHighlightFocus: () => ({ isCurrent: () => true }),
  };
  const incompleteMessage: AssistantChatMessage = {
    id: "assistant-incomplete-current-document",
    role: "assistant",
    metadata: {
      citation_context: { current_pdf_document_id: "doc-current" },
    },
    parts: [
      {
        type: "text",
        text: "Temporary Theorem 4.5 projection.",
        state: "done",
      },
    ],
  };
  const unrelatedCompleteMessage: AssistantChatMessage = {
    id: "assistant-complete-current-document",
    role: "assistant",
    metadata: {
      citation_context: { current_pdf_document_id: "doc-other" },
    },
    parts: [
      { type: "text", text: "Stable Lemma 2.1 projection.", state: "done" },
      {
        type: "data-statement-mention-annotations",
        data: {
          occurrences: [
            {
              text_part_index: 0,
              start_utf16: 7,
              end_utf16: 16,
              overlap_group: null,
              statement_index: 2,
              statement_name: "Lemma 2.1",
              snippet: null,
            },
          ],
        },
      },
    ],
  };
  const propsFor = (
    message: AssistantChatMessage,
  ): AssistantMessageTestProps => ({ message });
  const view = render(
    assistantMessagesElement(highlightContext, [
      propsFor(incompleteMessage),
      propsFor(unrelatedCompleteMessage),
    ]),
  );

  assert.ok(await view.findByText("Temporary Theorem 4.5 projection."));
  assert.equal(view.queryByRole("button", { name: "Theorem 4.5" }), null);
  assert.ok(await view.findByRole("button", { name: "Lemma 2.1" }));

  view.rerender(
    assistantMessagesElement(highlightContext, [
      propsFor({
        ...incompleteMessage,
        parts: [
          ...incompleteMessage.parts,
          {
            type: "data-statement-mention-annotations",
            data: { occurrences: [] },
          },
        ],
      }),
      propsFor(unrelatedCompleteMessage),
    ]),
  );
  assert.ok(await view.findByText("Temporary Theorem 4.5 projection."));
  assert.equal(view.queryByRole("button", { name: "Theorem 4.5" }), null);

  view.rerender(
    assistantMessagesElement(highlightContext, [
      propsFor({
        ...incompleteMessage,
        parts: [
          ...incompleteMessage.parts,
          {
            type: "data-statement-mention-annotations",
            data: {
              occurrences: [
                {
                  text_part_index: 0,
                  start_utf16: 10,
                  end_utf16: 21,
                  overlap_group: null,
                  statement_index: 4,
                  statement_name: "Theorem 4.5",
                  snippet: null,
                },
              ],
            },
          },
        ],
      }),
      propsFor(unrelatedCompleteMessage),
    ]),
  );
  assert.ok(await view.findByRole("button", { name: "Theorem 4.5" }));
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
      navigateBackendDocumentRegions: async () => ({
        status: "applied" as const,
        viewerDocumentId: "viewer-test",
      }),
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
  const buttonA = await view.findByRole("button", {
    name: "Document A (chunk-a)",
  });

  await user.click(buttonA);
  const buttonB = await view.findByRole("button", {
    name: "Document B (chunk-b)",
  });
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
    (
      await view.findByRole("button", { name: "Document A (chunk-a)" })
    ).getAttribute("aria-pressed"),
    "false",
  );
  assert.equal(
    (
      await view.findByRole("button", { name: "Document B (chunk-b)" })
    ).getAttribute("aria-pressed"),
    "true",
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
    navigateBackendDocumentRegions: async () => ({
      status: "applied" as const,
      viewerDocumentId: "viewer-test",
    }),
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

  await user.click(
    await view.findByRole("button", { name: "Document A (chunk-a)" }),
  );
  await user.click(
    await view.findByRole("button", { name: "Document B (chunk-b)" }),
  );
  await waitFor(() => assert.deepEqual(highlightCalls, ["document-b"]));

  await act(async () => {
    hydratedA.resolve(citationA);
    await hydratedA.promise;
  });

  assert.deepEqual(highlightCalls, ["document-b"]);
});

test("a citation hydration failure can be retried by clicking the same consumer", async () => {
  const target = chunkCitationTarget({
    documentId: "document-retry",
    documentTitle: "Retry Document",
    chunkId: "chunk-retry",
    pageIndices: [2],
    snippet: "Retry citation",
  });
  let hydrationAttempts = 0;
  const highlightedDocuments: string[] = [];
  const view = renderAssistantMessages(
    {
      clearTransientHighlightOwner: () => true,
      navigateBackendDocumentRegions: async () => ({
        status: "applied" as const,
        viewerDocumentId: "viewer-test",
      }),
      highlightBackendDocumentRegions: async (documentId) => {
        highlightedDocuments.push(documentId);
        return true;
      },
      reserveDocumentHighlightFocus: () => ({ isCurrent: () => true }),
    },
    [
      {
        hydrateCitationTarget: async (candidate) => {
          hydrationAttempts += 1;
          if (hydrationAttempts === 1) {
            throw new Error("Citation detail is temporarily unavailable.");
          }
          return candidate;
        },
        message: messageWithRagSources("Use [source:chunk-retry].", [target]),
      },
    ],
  );
  const user = userEvent.setup();

  await user.click(
    await view.findByRole("button", {
      name: "Retry Document (chunk-retry)",
    }),
  );
  await waitFor(() => assert.equal(hydrationAttempts, 1));
  assert.deepEqual(highlightedDocuments, []);

  await user.click(
    await view.findByRole("button", {
      name: "Retry Document (chunk-retry)",
    }),
  );
  await waitFor(() => assert.equal(hydrationAttempts, 2));
  await waitFor(() =>
    assert.deepEqual(highlightedDocuments, ["document-retry"]),
  );
});

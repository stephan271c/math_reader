import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";
import { DefaultChatTransport, type UIMessageChunk } from "ai";
import type { PdfChatMessage } from "./types";

const fixtureRoot = new URL(
  "../../../../backend/tests/fixtures/chat_ui_stream/",
  import.meta.url,
);

async function fixtureBytes(name: "success" | "error") {
  return new Uint8Array(await readFile(new URL(`${name}.sse`, fixtureRoot)));
}

function transportFor(body: Uint8Array) {
  return new DefaultChatTransport<PdfChatMessage>({
    api: "/unused",
    fetch: async () =>
      new Response(new Uint8Array(body).buffer, {
        headers: {
          "content-type": "text/event-stream",
          "x-vercel-ai-ui-message-stream": "v1",
        },
      }),
  });
}

async function parsedChunks(fixture: "success" | "error") {
  const bytes = await fixtureBytes(fixture);
  const stream = await transportFor(bytes).sendMessages({
    chatId: "thread-1",
    trigger: "submit-message",
    messageId: undefined,
    messages: [
      {
        id: "human-1",
        role: "user",
        parts: [{ type: "text", text: "Question" }],
      },
    ],
    abortSignal: new AbortController().signal,
  });
  const chunks: UIMessageChunk[] = [];
  const reader = stream.getReader();
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
  }
  return { bytes, chunks };
}

test("pinned AI SDK parser accepts the Python success stream bytes", async () => {
  const { bytes, chunks } = await parsedChunks("success");

  assert.equal(
    new TextDecoder().decode(bytes).endsWith("data: [DONE]\n\n"),
    true,
  );
  assert.equal(chunks[0]?.type, "start");
  assert.equal(
    chunks[0]?.type === "start" ? chunks[0].messageId : undefined,
    "assistant-stable",
  );
  assert.deepEqual(
    chunks[0]?.type === "start" ? chunks[0].messageMetadata : undefined,
    { backend_message_id: "assistant-stable" },
  );
  assert.deepEqual(chunks.slice(1, 7), [
    { type: "text-start", id: "text-assistant-stable" },
    {
      type: "text-delta",
      id: "text-assistant-stable",
      delta: "Answer",
    },
    { type: "text-end", id: "text-assistant-stable" },
    { type: "reasoning-start", id: "reasoning-assistant-stable" },
    {
      type: "reasoning-delta",
      id: "reasoning-assistant-stable",
      delta: "Checking",
    },
    { type: "reasoning-end", id: "reasoning-assistant-stable" },
  ]);
  assert.deepEqual(
    chunks.filter(
      (chunk) =>
        chunk.type === "tool-input-available" ||
        chunk.type === "tool-output-available",
    ),
    [
      {
        type: "tool-input-available",
        toolCallId: "tool-1",
        toolName: "statement_search",
        input: { query: "lemma" },
        title: "Search statements",
      },
      {
        type: "tool-output-available",
        toolCallId: "tool-1",
        output: { name: "Lemma 1" },
      },
    ],
  );
  const citation = chunks.find((chunk) => chunk.type === "data-rag-sources");
  assert.deepEqual(citation, {
    type: "data-rag-sources",
    id: "sources-1",
    data: {
      toolCallId: "tool-1",
      sources: [
        {
          sourceId: "doc-1:chunk:chunk-1",
          sourceRef: "chunk-1",
          documentId: "doc-1",
          documentRef: "D1",
          documentTitle: "Notes",
          chunkId: "chunk-1",
          citationId: "doc-1:chunk:chunk-1",
          title: "Notes",
          pageIndices: [0],
          markdownStartLine: 10,
          markdownEndLine: 12,
          line_regions: [{ page_index: 0, bbox_2d: [1, 2, 3, 4] }],
          pdf_regions: [{ page_index: 0, bbox_2d: [5, 6, 7, 8] }],
          snippet: "Lemma source",
        },
      ],
    },
  });
  assert.deepEqual(chunks.at(-1), { type: "finish", finishReason: "stop" });
  assert.deepEqual(
    chunks.find((chunk) => chunk.type === "message-metadata"),
    {
      type: "message-metadata",
      messageMetadata: { backend_message_id: "assistant-stable" },
    },
  );
});

test("pinned AI SDK parser accepts the Python sanitized error stream bytes", async () => {
  const { bytes, chunks } = await parsedChunks("error");

  assert.equal(
    new TextDecoder().decode(bytes).endsWith("data: [DONE]\n\n"),
    true,
  );
  assert.deepEqual(chunks, [
    { type: "start", messageId: "assistant-failed" },
    { type: "error", errorText: "The assistant response failed." },
  ]);
  assert.equal(
    chunks.some((part) => part.type === "finish"),
    false,
  );
});

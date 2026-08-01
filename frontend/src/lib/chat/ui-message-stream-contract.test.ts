import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";
import {
  DefaultChatTransport,
  type InferUIMessageChunk,
  type UIMessageChunk,
} from "ai";
import type { PdfChatMessage } from "./types";
import { apiRoutes, buildApiPath } from "../../../tests/fixtures/api-routes";

const fixtureRoot = new URL(
  "../../../../backend/tests/fixtures/chat_ui_stream/",
  import.meta.url,
);

type FixtureName =
  "success" | "error" | "replayed-success" | "statement-annotations";

type StreamContract = Readonly<{
  headers: Readonly<{
    stream_id: string;
    ui_message_stream: string;
    ui_message_stream_version: string;
  }>;
  replayed_success_split_offsets: number[];
  statement_annotation_split_offsets: number[];
  resume: Readonly<{ method: string; path: string }>;
}>;

type StatementAnnotationChunk = Extract<
  InferUIMessageChunk<PdfChatMessage>,
  { type: "data-statement-mention-annotations" }
>;

function isStatementAnnotationChunk(
  chunk: UIMessageChunk,
): chunk is StatementAnnotationChunk {
  return chunk.type === "data-statement-mention-annotations";
}

async function fixtureBytes(name: FixtureName) {
  return new Uint8Array(await readFile(new URL(`${name}.sse`, fixtureRoot)));
}

async function streamContract(): Promise<StreamContract> {
  return JSON.parse(
    await readFile(new URL("contract.json", fixtureRoot), "utf8"),
  ) as StreamContract;
}

function transportFor(bodyChunks: Uint8Array[]) {
  return new DefaultChatTransport<PdfChatMessage>({
    api: "/unused",
    fetch: async () =>
      new Response(
        new ReadableStream<Uint8Array>({
          start(controller) {
            for (const chunk of bodyChunks) controller.enqueue(chunk);
            controller.close();
          },
        }),
        {
          headers: {
            "content-type": "text/event-stream",
            "x-vercel-ai-ui-message-stream": "v1",
          },
        },
      ),
  });
}

async function parsedChunks(fixture: FixtureName) {
  const bytes = await fixtureBytes(fixture);
  const contract = await streamContract();
  const splitOffsets =
    fixture === "replayed-success"
      ? contract.replayed_success_split_offsets
      : fixture === "statement-annotations"
        ? contract.statement_annotation_split_offsets
        : [];
  const bodyChunks = splitBytes(bytes, splitOffsets);
  const stream = await transportFor(bodyChunks).sendMessages({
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
  return { bodyChunks, bytes, chunks };
}

function splitBytes(bytes: Uint8Array, splitOffsets: number[]): Uint8Array[] {
  const offsets = [0, ...splitOffsets, bytes.byteLength];
  return offsets.slice(0, -1).map((start, index) => {
    const end = offsets[index + 1]!;
    return bytes.slice(start, end);
  });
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

test("pinned AI SDK parser accepts replay split inside UTF-8 and finish", async () => {
  const { bodyChunks, chunks } = await parsedChunks("replayed-success");

  assert.equal(bodyChunks.length, 3);
  assert.equal(bodyChunks[0]?.at(-1), 0xcf);
  assert.equal(bodyChunks[1]?.at(0), 0x80);
  assert.equal(bodyChunks[1]?.at(-1), "O".charCodeAt(0));
  assert.equal(bodyChunks[2]?.at(0), "N".charCodeAt(0));
  assert.deepEqual(chunks, [
    {
      type: "start",
      messageId: "assistant-replayed",
      messageMetadata: { backend_message_id: "assistant-replayed" },
    },
    { type: "text-start", id: "text-assistant-replayed" },
    {
      type: "text-delta",
      id: "text-assistant-replayed",
      delta: "Replay π",
    },
    { type: "text-end", id: "text-assistant-replayed" },
    {
      type: "message-metadata",
      messageMetadata: { backend_message_id: "assistant-replayed" },
    },
    { type: "finish", finishReason: "stop" },
  ]);
});

test("pinned AI SDK parser accepts the Python statement annotation stream", async () => {
  const { bodyChunks, chunks } = await parsedChunks("statement-annotations");
  const annotationChunks = chunks.filter(isStatementAnnotationChunk);
  const textEndIndex = chunks.findIndex((chunk) => chunk.type === "text-end");
  const annotationIndex = chunks.findIndex(
    (chunk) => chunk.type === "data-statement-mention-annotations",
  );
  const metadataIndex = chunks.findIndex(
    (chunk) => chunk.type === "message-metadata",
  );
  const finishIndex = chunks.findIndex((chunk) => chunk.type === "finish");

  assert.equal(bodyChunks.length, 4);
  assert.equal(bodyChunks[0]?.at(-1), 0xf0);
  assert.equal(bodyChunks[1]?.at(0), 0x9f);
  assert.equal(annotationChunks.length, 1);
  assert.ok(textEndIndex < annotationIndex);
  assert.ok(annotationIndex < metadataIndex);
  assert.ok(metadataIndex < finishIndex);
  assert.deepEqual(annotationChunks[0], {
    type: "data-statement-mention-annotations",
    data: {
      occurrences: [
        {
          text_part_index: 0,
          start_utf16: 7,
          end_utf16: 18,
          overlap_group: null,
          statement_index: 4,
          statement_name: "Theorem 4.5",
          resolution: {
            method: "exact",
            matched_label_kind: "author_label",
            label_normalization_tier: "exact",
            canonical_type: "theorem",
            matched_alias: null,
            type_edit_distance: null,
            type_match_method: "exact",
            candidate_count: 1,
            tied_candidate_count: 1,
            ambiguous: false,
            tie_breaker: "none",
            alternatives: [],
          },
        },
      ],
    },
  });
  const text = chunks.find((chunk) => chunk.type === "text-delta");
  const occurrence = annotationChunks[0]?.data.occurrences[0];
  assert.equal(text?.type, "text-delta");
  assert.ok(occurrence);
  assert.equal(
    text?.delta.slice(occurrence.start_utf16, occurrence.end_utf16),
    occurrence.statement_name,
  );
});

test("shared resume contract matches generated frontend routes and headers", async () => {
  const contract = await streamContract();

  assert.equal(
    apiRoutes.resumeChatResponseStream.method,
    contract.resume.method,
  );
  assert.equal(
    buildApiPath(apiRoutes.resumeChatResponseStream, {
      thread_id: "thread-contract",
      stream_id: "stream-contract",
    }),
    contract.resume.path,
  );
  assert.deepEqual(contract.headers, {
    stream_id: "x-resumable-stream-id",
    ui_message_stream: "x-vercel-ai-ui-message-stream",
    ui_message_stream_version: "v1",
  });
});

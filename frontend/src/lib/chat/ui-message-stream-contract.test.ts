import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";
import { Chat } from "@ai-sdk/react";
import {
  DefaultChatTransport,
  readUIMessageStream,
  type InferUIMessageChunk,
  type UIMessageChunk,
} from "ai";
import { chatHistoryPageIngressSchema } from "./history-ingress";
import { validatedAssistantHistoryToPdfChatParts } from "./metadata";
import type { PdfChatMessage } from "./types";
import { aiSdkPdfChatDataPartSchemas } from "./ai-sdk-data-part-schemas";
import { buildAssistantCitationProjection } from "@/sections/chat/citations/projection";
import {
  chunkCitationTarget,
  messageWithRagSources,
} from "@/sections/chat/citations/test-fixtures";
import { apiRoutes, buildApiPath } from "../../../tests/fixtures/api-routes";

const fixtureRoot = new URL(
  "../../../../backend/tests/fixtures/chat_ui_stream/",
  import.meta.url,
);

type FixtureName =
  | "success"
  | "error"
  | "replayed-success"
  | "statement-annotations"
  | "tool-statement-annotations";

type StreamContract = Readonly<{
  headers: Readonly<{
    stream_id: string;
    ui_message_stream: string;
    ui_message_stream_version: string;
  }>;
  success_split_offsets: number[];
  replayed_success_split_offsets: number[];
  statement_annotation_split_offsets: number[];
  tool_statement_annotation_split_offsets: number[];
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

test("live citation exclusions preserve canonical targets and block conflicted aliases", async () => {
  const message = messageWithRagSources(
    "Shared [source:shared], canonical [source:doc-2:chunk:chunk_001].",
    [
      chunkCitationTarget({
        documentId: "doc-2",
        chunkId: "chunk_001",
        sourceRef: "shared",
        pageIndices: [2],
      }),
    ],
  );
  const bytes = new TextEncoder().encode(
    [
      { type: "start", messageId: message.id },
      message.parts[0],
      { type: "text-start", id: "answer" },
      {
        type: "text-delta",
        id: "answer",
        delta:
          "Shared [source:shared], canonical [source:doc-2:chunk:chunk_001].",
      },
      { type: "text-end", id: "answer" },
      {
        type: "data-citation-exclusions",
        id: "restored-note-conflict",
        data: {
          canonicalIds: ["doc-1:chunk:chunk_001"],
          aliases: ["shared", "chunk_001"],
        },
      },
      { type: "finish", finishReason: "stop" },
    ]
      .map((chunk) => `data: ${JSON.stringify(chunk)}\n\n`)
      .join("") + "data: [DONE]\n\n",
  );
  const chat = new Chat<PdfChatMessage>({
    id: "thread-citation-exclusions",
    dataPartSchemas: aiSdkPdfChatDataPartSchemas,
    transport: transportFor([bytes]),
  });
  await chat.sendMessage({ text: "Read the saved note." });

  assert.equal(chat.status, "ready");
  assert.equal(chat.error, undefined);
  const assistant = chat.messages.at(-1);
  assert.ok(assistant?.role === "assistant");
  assert.equal(
    assistant.parts.some((part) => part.type === "data-citation-exclusions"),
    true,
  );
  const projection = buildAssistantCitationProjection(assistant);
  assert.equal(projection.citationTargets[0]?.id, "doc-2:chunk:chunk_001");
  assert.equal(
    projection.annotations.find((annotation) => annotation)?.markdown,
    "Shared [source:shared], canonical [D1 (chunk 1)](citation:doc-2%3Achunk%3Achunk_001).",
  );
});

async function parsedChunks(fixture: FixtureName) {
  const bytes = await fixtureBytes(fixture);
  const contract = await streamContract();
  const splitOffsets =
    fixture === "success"
      ? contract.success_split_offsets
      : fixture === "replayed-success"
        ? contract.replayed_success_split_offsets
        : fixture === "statement-annotations"
          ? contract.statement_annotation_split_offsets
          : fixture === "tool-statement-annotations"
            ? contract.tool_statement_annotation_split_offsets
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

async function reconstructedMessage(fixture: FixtureName) {
  const bytes = await fixtureBytes(fixture);
  const contract = await streamContract();
  const splitOffsets =
    fixture === "success"
      ? contract.success_split_offsets
      : fixture === "replayed-success"
        ? contract.replayed_success_split_offsets
        : fixture === "statement-annotations"
          ? contract.statement_annotation_split_offsets
          : fixture === "tool-statement-annotations"
            ? contract.tool_statement_annotation_split_offsets
            : [];
  const stream = await transportFor(
    splitBytes(bytes, splitOffsets),
  ).sendMessages({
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
  let reconstructed: PdfChatMessage | undefined;
  for await (const message of readUIMessageStream<PdfChatMessage>({
    stream,
    terminateOnError: true,
  })) {
    reconstructed = message;
  }
  assert.ok(reconstructed);
  return reconstructed;
}

function splitBytes(bytes: Uint8Array, splitOffsets: number[]): Uint8Array[] {
  const offsets = [0, ...splitOffsets, bytes.byteLength];
  return offsets.slice(0, -1).map((start, index) => {
    const end = offsets[index + 1]!;
    return bytes.slice(start, end);
  });
}

test("pinned AI SDK parser accepts de-duplicated tool and finalization splits", async () => {
  const { bodyChunks, bytes, chunks } = await parsedChunks("success");

  assert.match(new TextDecoder().decode(bytes), /data: \[DONE\]\n+$/);
  assert.equal(bodyChunks.length, 3);
  assert.equal(
    new TextDecoder().decode(bodyChunks[0]).endsWith("tool-output"),
    true,
  );
  assert.equal(
    new TextDecoder().decode(bodyChunks[1]).endsWith('"finishReason":"'),
    true,
  );
  assert.equal(
    new TextDecoder().decode(bodyChunks[2]).startsWith("stop"),
    true,
  );
  assert.equal(chunks[0]?.type, "start");
  assert.equal(
    chunks[0]?.type === "start" ? chunks[0].messageId : undefined,
    "assistant-stable",
  );
  assert.equal(
    chunks[0]?.type === "start" ? chunks[0].messageMetadata : undefined,
    undefined,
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
    {
      type: "reasoning-end",
      id: "reasoning-assistant-stable",
      providerMetadata: { mathReader: { durationMs: 17 } },
    },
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
        toolName: "search_statements",
        input: { summary: "Search statements" },
        title: "Search statements",
      },
      {
        type: "tool-output-available",
        toolCallId: "tool-1",
        output: null,
      },
    ],
  );
  assert.equal(
    chunks.some(
      (chunk) => chunk.type === "start-step" || chunk.type === "finish-step",
    ),
    false,
  );
  const citation = chunks.find((chunk) => chunk.type === "data-rag-sources");
  assert.deepEqual(citation, {
    type: "data-rag-sources",
    id: "tool-1",
    data: {
      sources: [
        {
          citationId: "doc-1:chunk:chunk-1",
          sourceRef: "chunk-1",
          documentId: "doc-1",
          title: "Notes",
          chunkId: "chunk-1",
          regions: [{ page_index: 0, rect: { x0: 1, y0: 2, x1: 3, y1: 4 } }],
          companions: [],
          snippet: "Lemma source",
        },
      ],
    },
  });
  assert.equal(citation?.id, "tool-1");
  assert.deepEqual(chunks.at(-1), { type: "finish", finishReason: "stop" });
  assert.deepEqual(
    chunks.find((chunk) => chunk.type === "message-metadata"),
    {
      type: "message-metadata",
      messageMetadata: { activity_segment_durations_ms: [31] },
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
    },
    { type: "text-start", id: "text-assistant-replayed" },
    {
      type: "text-delta",
      id: "text-assistant-replayed",
      delta: "Replay π",
    },
    { type: "text-end", id: "text-assistant-replayed" },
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
  const finishIndex = chunks.findIndex((chunk) => chunk.type === "finish");

  assert.equal(bodyChunks.length, 4);
  assert.equal(bodyChunks[0]?.at(-1), 0xf0);
  assert.equal(bodyChunks[1]?.at(0), 0x9f);
  assert.equal(annotationChunks.length, 1);
  assert.ok(textEndIndex < annotationIndex);
  assert.ok(annotationIndex < finishIndex);
  assert.deepEqual(chunks[0], {
    type: "start",
    messageId: "assistant-statement-annotations",
    messageMetadata: {
      citation_context: { current_pdf_document_id: "doc-1" },
    },
  });
  assert.equal(
    chunks.some((chunk) => chunk.type === "message-metadata"),
    false,
  );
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
          snippet: null,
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

test("tool-rich live and history messages share citation-bearing part indices", async () => {
  const liveMessage = await reconstructedMessage("tool-statement-annotations");
  assert.equal(liveMessage.role, "assistant");
  if (liveMessage.role !== "assistant") return;

  assert.deepEqual(
    liveMessage.parts.map((part) => part.type),
    [
      "reasoning",
      "text",
      "tool-search_project",
      "tool-list_project_documents",
      "data-project-documents-result",
      "data-rag-sources",
      "text",
      "data-statement-mention-annotations",
    ],
  );
  assert.equal(
    liveMessage.parts.some((part) => part.type === "step-start"),
    false,
  );
  const annotationPart = liveMessage.parts.at(-1);
  assert.equal(annotationPart?.type, "data-statement-mention-annotations");
  if (annotationPart?.type !== "data-statement-mention-annotations") return;
  const occurrence = annotationPart.data.occurrences[0];
  assert.ok(occurrence);
  assert.equal(occurrence.text_part_index, 6);
  assert.equal(liveMessage.parts[occurrence.text_part_index]?.type, "text");

  const page = chatHistoryPageIngressSchema.parse({
    canonical_revision: 1,
    has_more: false,
    messages: [
      {
        id: liveMessage.id,
        role: "ai",
        citation_context: { current_pdf_document_id: "doc-1" },
        parts: [
          {
            id: "reasoning-0",
            type: "reasoning",
            text: "Checking sources",
            state: "done",
            duration_ms: 17,
          },
          {
            id: "text-1",
            type: "text",
            text: "I will check.",
            state: "done",
          },
          {
            id: "tool-part-2",
            type: "tool-search_project",
            toolCallId: "tool-rag",
            state: "output-available",
            input: { summary: "Retrieve context" },
            title: "Retrieve context",
          },
          {
            id: "tool-part-3",
            type: "tool-list_project_documents",
            toolCallId: "tool-list",
            state: "output-available",
            input: { summary: "List documents" },
            title: "List documents",
          },
          {
            type: "data-project-documents-result",
            id: "tool-list",
            data: {
              document_count: 0,
              documents: [],
              omitted_count: 0,
              truncated: false,
            },
          },
          {
            type: "data-rag-sources",
            id: "tool-rag",
            data: {
              sources: [
                {
                  citationId: "doc-1:chunk:chunk-1",
                  sourceRef: "chunk-1",
                  documentId: "doc-1",
                  title: "Notes",
                  chunkId: "chunk-1",
                  regions: [
                    {
                      page_index: 0,
                      rect: { x0: 1, y0: 2, x1: 3, y1: 4 },
                    },
                  ],
                  companions: [],
                  snippet: "Theorem 4.5 source",
                },
              ],
            },
          },
          {
            id: "text-6",
            type: "text",
            text: "😀 See Theorem 4.5.",
            state: "done",
          },
          {
            id: "annotations-7",
            type: "data-statement-mention-annotations",
            data: {
              occurrences: annotationPart.data.occurrences.map(
                ({ text_part_index: _index, ...item }) => ({
                  ...item,
                  text_part_id: "text-6",
                }),
              ),
            },
          },
        ],
      },
    ],
    next_cursor: null,
  });
  const history = page.messages[0];
  assert.equal(history?.role, "ai");
  if (history?.role !== "ai") return;
  const historyMessage: PdfChatMessage = {
    id: history.id,
    role: "assistant",
    metadata: {
      citation_context: history.citation_context,
    },
    parts: validatedAssistantHistoryToPdfChatParts(history),
  };
  const normalizedLiveParts = JSON.parse(JSON.stringify(liveMessage.parts));
  const normalizedHistoryParts = JSON.parse(
    JSON.stringify(historyMessage.parts),
  );
  assert.deepEqual(normalizedHistoryParts, normalizedLiveParts);

  const liveProjection = buildAssistantCitationProjection(liveMessage);
  const historyProjection = buildAssistantCitationProjection(historyMessage);
  assert.equal(
    liveProjection.annotations[6]?.markdown,
    "😀 See Theorem 4.5 [2](citation:doc-1%3Astatement%3A4).",
  );
  assert.deepEqual(historyProjection, liveProjection);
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

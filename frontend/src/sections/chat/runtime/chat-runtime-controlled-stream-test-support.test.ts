import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";

import {
  createControlledStream,
  type ControlledStream,
} from "./chat-runtime-controlled-stream-test-support";

const fixtureRoot = new URL(
  "../../../../../backend/tests/fixtures/chat_ui_stream/",
  import.meta.url,
);
const STREAM_ID = "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa";

type StreamContract = Readonly<{
  headers: Readonly<{
    stream_id: string;
    ui_message_stream: string;
    ui_message_stream_version: string;
  }>;
}>;

function streamEvents(body: string): unknown[] {
  return body
    .split("\n\n")
    .filter((event) => event.startsWith("data: "))
    .map((event) => event.slice("data: ".length))
    .filter((data) => data.trim() !== "[DONE]")
    .map((data) => JSON.parse(data.trim()) as unknown);
}

test("controlled runtime streams match the shared Python success wire contract", async () => {
  const [fixtureBody, contractBody] = await Promise.all([
    readFile(new URL("success.sse", fixtureRoot), "utf8"),
    readFile(new URL("contract.json", fixtureRoot), "utf8"),
  ]);
  const contract = JSON.parse(contractBody) as StreamContract;
  const streams = new Map<string, ControlledStream>();
  const activeStreams = new Set<ControlledStream>();
  const controller = new AbortController();
  const finishedText: string[] = [];
  const controlled = createControlledStream(
    "thread-1",
    "assistant-stable",
    controller.signal,
    streams,
    activeStreams,
    () => assert.fail("success fake must not abort"),
    (text) => finishedText.push(text),
    { streamId: STREAM_ID },
  );

  controlled.stream.pushText("Answer");
  controlled.stream.finish();
  const body = await controlled.response.text();
  const fixtureEvents = streamEvents(fixtureBody).filter(
    (event) =>
      typeof event === "object" &&
      event !== null &&
      ["start", "text-start", "text-delta", "text-end", "finish"].includes(
        String(Reflect.get(event, "type")),
      ),
  );

  assert.deepEqual(streamEvents(body), fixtureEvents);
  assert.equal(fixtureBody.endsWith("data: [DONE]\n\n"), true);
  assert.equal(body.endsWith("data: [DONE]\n\n"), true);
  assert.equal(
    controlled.response.headers.get(contract.headers.ui_message_stream),
    contract.headers.ui_message_stream_version,
  );
  assert.equal(
    controlled.response.headers.get(contract.headers.stream_id),
    STREAM_ID,
  );
  assert.deepEqual(finishedText, ["Answer"]);
  assert.equal(streams.size, 0);
  assert.equal(activeStreams.size, 0);
  assert.equal(controlled.stream.streamId, STREAM_ID);
});

test("disposing a response reader does not settle the modeled producer", async () => {
  const streams = new Map<string, ControlledStream>();
  const activeStreams = new Set<ControlledStream>();
  let aborts = 0;
  const finishedText: string[] = [];
  const controlled = createControlledStream(
    "thread-1",
    "assistant-stable",
    new AbortController().signal,
    streams,
    activeStreams,
    () => {
      aborts += 1;
    },
    (text) => finishedText.push(text),
  );
  const reader = controlled.response.body?.getReader();
  assert.ok(reader);
  await reader.read();

  await reader.cancel();
  controlled.stream.pushText("committed after disconnect");
  controlled.stream.finish();

  assert.equal(aborts, 0);
  assert.deepEqual(finishedText, ["committed after disconnect"]);
  assert.equal(streams.size, 0);
  assert.equal(activeStreams.size, 0);
});

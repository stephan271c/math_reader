import assert from "node:assert/strict";

type ObservationRecord = Readonly<{
  activity: "idle" | "running";
  canonicalRevision: number;
}>;

export function createObservationTestServer(
  readCurrent: (threadId: string) => ObservationRecord,
) {
  const controllers = new Map<
    string,
    Set<ReadableStreamDefaultController<Uint8Array>>
  >();
  const heldEvents = new Map<string, Uint8Array[]>();
  const requestsByThread = new Map<string, number>();
  const encoder = new TextEncoder();

  const emit = (threadId: string, override?: ObservationRecord) => {
    const observation = override ?? readCurrent(threadId);
    const encoded = encoder.encode(
      `data: ${JSON.stringify({
        activity: observation.activity,
        canonical_revision: observation.canonicalRevision,
        thread_id: threadId,
      })}\n\n`,
    );
    const held = heldEvents.get(threadId);
    if (held) {
      held.push(encoded);
      return;
    }
    for (const controller of controllers.get(threadId) ?? []) {
      try {
        controller.enqueue(encoded);
      } catch {
        controllers.get(threadId)?.delete(controller);
      }
    }
  };

  return {
    disconnect(threadId: string) {
      const current = controllers.get(threadId);
      controllers.delete(threadId);
      for (const controller of current ?? []) controller.close();
    },
    emit,
    handle(request: Request, threadId: string): Response {
      requestsByThread.set(threadId, (requestsByThread.get(threadId) ?? 0) + 1);
      return new Response(
        new ReadableStream<Uint8Array>({
          start(controller) {
            let current = controllers.get(threadId);
            if (!current) {
              current = new Set();
              controllers.set(threadId, current);
            }
            current.add(controller);
            emit(threadId);
            request.signal.addEventListener(
              "abort",
              () => current?.delete(controller),
              { once: true },
            );
          },
          cancel() {
            // The request abort listener removes this disposable reader.
          },
        }),
        { headers: { "content-type": "text/event-stream" }, status: 200 },
      );
    },
    hold(threadId: string) {
      assert.equal(heldEvents.has(threadId), false);
      heldEvents.set(threadId, []);
    },
    release(threadId: string) {
      const chunks = heldEvents.get(threadId);
      assert.ok(chunks);
      heldEvents.delete(threadId);
      const byteLength = chunks.reduce(
        (total, chunk) => total + chunk.byteLength,
        0,
      );
      const encoded = new Uint8Array(byteLength);
      let offset = 0;
      for (const chunk of chunks) {
        encoded.set(chunk, offset);
        offset += chunk.byteLength;
      }
      for (const controller of controllers.get(threadId) ?? []) {
        controller.enqueue(encoded);
      }
    },
    requestCount(threadId: string) {
      return requestsByThread.get(threadId) ?? 0;
    },
  };
}

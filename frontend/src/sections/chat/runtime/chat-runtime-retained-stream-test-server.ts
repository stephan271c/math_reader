type ConfiguredResponse = Readonly<{
  body?: BodyInit | null;
  headers?: HeadersInit;
  simulateNetworkEmptyBody?: boolean;
  status: number;
}>;

type RetainedStreamTestServerOptions = Readonly<{
  abortActive: (threadId: string) => void;
  abortActiveOnStop?: boolean;
  events: string[];
  onResumeRequest?: (threadId: string, streamId: string) => void;
  readMessages: (
    threadId: string,
  ) => Array<Readonly<{ id: string; role: string }>>;
  resumeResponse?: ConfiguredResponse;
  stopResponse?: Omit<ConfiguredResponse, "simulateNetworkEmptyBody">;
}>;

export function createRetainedStreamTestServer(
  options: RetainedStreamTestServerOptions,
) {
  const resumeRequests: Array<
    Readonly<{ streamId: string; threadId: string }>
  > = [];
  const resumeSnapshots: Array<
    Readonly<{
      messages: Array<Readonly<{ id: string; role: string }>>;
      streamId: string;
      threadId: string;
    }>
  > = [];
  const resumeCursors: number[] = [];
  const stopRequests: Array<Readonly<{ threadId: string }>> = [];

  return {
    handleResume(
      threadId: string,
      streamId: string,
      cursorValue: string | null,
    ): Response {
      const cursor = Number(cursorValue);
      if (cursorValue === null || !Number.isSafeInteger(cursor) || cursor < 0) {
        return Response.json(
          {
            error: {
              code: "chat_stream_cursor_invalid",
              message: "Chat stream cursor is invalid.",
            },
          },
          { status: 422 },
        );
      }
      resumeCursors.push(cursor);
      resumeRequests.push({ streamId, threadId });
      resumeSnapshots.push({
        messages: options.readMessages(threadId),
        streamId,
        threadId,
      });
      options.events.push(`resume:${threadId}:${streamId}`);
      options.onResumeRequest?.(threadId, streamId);
      const configured = options.resumeResponse ?? { status: 204 };
      const response = new Response(configured.body ?? null, {
        headers:
          configured.headers ??
          (configured.status === 200
            ? {
                "content-type": "text/event-stream",
                "x-vercel-ai-ui-message-stream": "v1",
              }
            : undefined),
        status: configured.status,
      });
      if (configured.simulateNetworkEmptyBody) {
        Object.defineProperty(response, "body", {
          configurable: true,
          value: new ReadableStream<Uint8Array>({
            start(controller) {
              controller.close();
            },
          }),
        });
      }
      return response;
    },
    handleStop(threadId: string): Response {
      stopRequests.push({ threadId });
      options.events.push(`stop:${threadId}`);
      if (options.abortActiveOnStop !== false) options.abortActive(threadId);
      const configured = options.stopResponse ?? { status: 204 };
      return new Response(configured.body ?? null, {
        headers: configured.headers,
        status: configured.status,
      });
    },
    resumeRequests,
    resumeCursors,
    resumeSnapshots,
    stopRequests,
  };
}

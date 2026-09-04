type StreamEvent = Record<string, unknown> & { type: string };

export type OrderedToolAttempt = Readonly<{
  inputIndex: number;
  name: string;
  status: "error" | "success";
  terminalIndex: number;
  toolCallId: string;
}>;

export function validateOrderedToolAttempts(
  events: readonly StreamEvent[],
): OrderedToolAttempt[] {
  const calls = new Map<
    string,
    { inputIndex: number; name: string; terminal?: OrderedToolAttempt }
  >();
  events.forEach((event, index) => {
    if (event.type === "tool-input-available") {
      const toolCallId = String(event.toolCallId ?? "");
      const name = String(event.toolName ?? "");
      if (!toolCallId || !name) {
        throw new Error("Tool input is missing its ID or name.");
      }
      if (calls.has(toolCallId)) {
        throw new Error(`Tool call ID ${toolCallId} is not unique.`);
      }
      calls.set(toolCallId, { inputIndex: index, name });
      return;
    }
    if (
      event.type !== "tool-output-available" &&
      event.type !== "tool-output-error"
    ) {
      return;
    }
    const toolCallId = String(event.toolCallId ?? "");
    const call = calls.get(toolCallId);
    if (!call)
      throw new Error(`Tool result ${toolCallId} has no preceding call.`);
    if (call.terminal) {
      throw new Error(`Tool call ${toolCallId} has duplicate results.`);
    }
    call.terminal = {
      inputIndex: call.inputIndex,
      name: call.name,
      status: event.type === "tool-output-error" ? "error" : "success",
      terminalIndex: index,
      toolCallId,
    };
  });
  if (calls.size === 0) throw new Error("The stream contains no tool calls.");
  return [...calls].map(([toolCallId, call]) => {
    if (!call.terminal) {
      throw new Error(`Tool call ${toolCallId} has no terminal result.`);
    }
    return call.terminal;
  });
}

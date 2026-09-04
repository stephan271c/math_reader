export type LiveScenarioActivity = "idle" | "running";

type SettlementPorts = Readonly<{
  forceStop?: boolean;
  now?: () => number;
  observe: (threadId: string) => Promise<LiveScenarioActivity>;
  pollIntervalMs?: number;
  stop: (threadId: string) => Promise<void>;
  timeoutMs?: number;
  wait?: (milliseconds: number) => Promise<void>;
}>;

const waitFor = (milliseconds: number) =>
  new Promise<void>((resolve) => setTimeout(resolve, milliseconds));

export async function settleLiveScenarioThread(
  threadId: string,
  ports: SettlementPorts,
): Promise<"already_idle" | "stopped"> {
  const now = ports.now ?? Date.now;
  const wait = ports.wait ?? waitFor;
  const timeoutMs = ports.timeoutMs ?? 30_000;
  const pollIntervalMs = ports.pollIntervalMs ?? 250;
  const deadline = now() + timeoutMs;

  let initialActivity: LiveScenarioActivity | undefined;
  try {
    initialActivity = await ports.observe(threadId);
  } catch {
    // Observation failure cannot prove settlement, so Stop remains mandatory.
  }
  if (initialActivity === "idle" && !ports.forceStop) return "already_idle";

  await ports.stop(threadId);
  while (now() < deadline) {
    try {
      if ((await ports.observe(threadId)) === "idle") return "stopped";
    } catch {
      // Stop established the cleanup boundary. A transient observation read
      // cannot release ownership or prevent a later read from proving idle.
    }
    const remainingMs = deadline - now();
    if (remainingMs <= 0) break;
    await wait(Math.min(pollIntervalMs, remainingMs));
  }
  throw new Error(
    `Timed out waiting for live scenario thread ${threadId} to idle.`,
  );
}

export function formatAssistantDuration(durationMs: number): string {
  const wholeSeconds = Math.floor(Math.max(0, durationMs) / 1_000);
  if (wholeSeconds < 1) return "<1 s";
  if (wholeSeconds < 60) return `${wholeSeconds} s`;
  return `${Math.floor(wholeSeconds / 60)} m ${wholeSeconds % 60} s`;
}

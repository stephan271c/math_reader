type ThreadActionStateSource = Readonly<{
  getState: () => Readonly<{ isRunning: boolean }>;
}>;

export function runThreadActionIfIdle(
  thread: ThreadActionStateSource,
  action: () => void,
): void {
  if (thread.getState().isRunning) return;
  action();
}

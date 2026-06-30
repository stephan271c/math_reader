export const PAGE_RESTORE_STALE_EVENT_WINDOW_MS = 1000;

export type StalePageOneReportGuard = {
  restoredPageNumber: number;
  expiresAtMs: number;
};

export function stalePageOneReportGuardForRestoredPage({
  armGuard,
  nowMs,
  pageNumber,
}: {
  armGuard: boolean;
  nowMs: number;
  pageNumber: number;
}): StalePageOneReportGuard | null {
  if (!armGuard || pageNumber <= 1) {
    return null;
  }
  return {
    restoredPageNumber: pageNumber,
    expiresAtMs: nowMs + PAGE_RESTORE_STALE_EVENT_WINDOW_MS,
  };
}

export function isStalePageOneReport({
  guard,
  nowMs,
  pageNumber,
}: {
  guard: StalePageOneReportGuard | null;
  nowMs: number;
  pageNumber: number;
}): boolean {
  return (
    guard !== null &&
    nowMs < guard.expiresAtMs &&
    pageNumber === 1 &&
    guard.restoredPageNumber > 1
  );
}

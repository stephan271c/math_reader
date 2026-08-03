export type CanonicalHistoryFixtureLedger = {
  canonicalRevisionsByThread: Partial<Record<string, number>>;
};

export function initializeCanonicalHistoryFixture(
  ledger: CanonicalHistoryFixtureLedger,
  threadId: string,
  revision: number,
): void {
  ledger.canonicalRevisionsByThread[threadId] ??= revision;
}

export function canonicalHistoryFixtureRevision(
  ledger: CanonicalHistoryFixtureLedger,
  threadId: string,
): number {
  initializeCanonicalHistoryFixture(ledger, threadId, 0);
  return ledger.canonicalRevisionsByThread[threadId] ?? 0;
}

export function recordCanonicalHistoryFixtureReplacement(
  ledger: CanonicalHistoryFixtureLedger,
  threadId: string,
): void {
  const revision = canonicalHistoryFixtureRevision(ledger, threadId) + 1;
  ledger.canonicalRevisionsByThread[threadId] = revision;
}

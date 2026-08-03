export type CanonicalHistoryFixtureRow = Readonly<{ id: string }>;

export type CanonicalHistoryFixtureLedger = {
  canonicalChangesByThread: Partial<
    Record<
      string,
      Array<{ prefixLastMessageId: string | null; revision: number }>
    >
  >;
  canonicalRevisionsByThread: Partial<Record<string, number>>;
};

export function initializeCanonicalHistoryFixture(
  ledger: CanonicalHistoryFixtureLedger,
  threadId: string,
  revision: number,
): void {
  ledger.canonicalRevisionsByThread[threadId] ??= revision;
  ledger.canonicalChangesByThread[threadId] ??= [];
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
  prefixLastMessageId: string | null,
): void {
  const revision = canonicalHistoryFixtureRevision(ledger, threadId) + 1;
  ledger.canonicalRevisionsByThread[threadId] = revision;
  ledger.canonicalChangesByThread[threadId] = [
    ...(ledger.canonicalChangesByThread[threadId] ?? []),
    { prefixLastMessageId, revision },
  ];
}

export function canonicalHistoryFixtureSynchronization<
  TMessage extends CanonicalHistoryFixtureRow,
>(
  ledger: CanonicalHistoryFixtureLedger,
  threadId: string,
  messages: readonly TMessage[],
  afterRevision: number,
): Readonly<{
  canonical_revision: number;
  messages: TMessage[];
  prefix_last_message_id: string | null;
}> | null {
  const revision = canonicalHistoryFixtureRevision(ledger, threadId);
  const changes = (ledger.canonicalChangesByThread[threadId] ?? []).filter(
    (change) =>
      change.revision > afterRevision && change.revision <= revision,
  );
  if (afterRevision === revision) {
    return {
      canonical_revision: revision,
      messages: [],
      prefix_last_message_id: messages.at(-1)?.id ?? null,
    };
  }
  if (afterRevision > revision || changes.length !== revision - afterRevision) {
    return null;
  }
  const hasReplaceAllMarker = changes.some(
    ({ prefixLastMessageId }) => prefixLastMessageId === null,
  );
  const survivingPrefixIndices = changes.flatMap(({ prefixLastMessageId }) => {
    if (prefixLastMessageId === null) return [];
    const index = messages.findIndex(
      (message) => message.id === prefixLastMessageId,
    );
    return index < 0 ? [] : [index];
  });
  const prefixIndex =
    hasReplaceAllMarker || survivingPrefixIndices.length === 0
      ? -1
      : Math.min(...survivingPrefixIndices);
  return {
    canonical_revision: revision,
    messages: messages.slice(prefixIndex + 1),
    prefix_last_message_id:
      prefixIndex < 0 ? null : (messages[prefixIndex]?.id ?? null),
  };
}

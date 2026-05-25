export type StatementReferenceTarget = {
  id: string;
  name?: string;
  statementType?: string | null;
  authorLabel?: string | null;
  systemNumber?: string | null;
  aliases?: string[];
  statementIndex?: number;
};

export type StatementReferenceMatch<T extends StatementReferenceTarget> = {
  target: T;
  start: number;
  end: number;
};

type TypedStatementCandidate<T extends StatementReferenceTarget> = {
  target: T;
  kind: "typed";
  type: string;
  label: string;
  labelOrder: number;
  nameLength: number;
  statementIndex: number;
};

type NameStatementCandidate<T extends StatementReferenceTarget> = {
  target: T;
  kind: "name";
  name: string;
  labelOrder: number;
  nameLength: number;
  statementIndex: number;
};

type PreparedStatementCandidate<T extends StatementReferenceTarget> =
  | TypedStatementCandidate<T>
  | NameStatementCandidate<T>;

function isWordChar(value: string | undefined): boolean {
  return value !== undefined && /[A-Za-z0-9_]/.test(value);
}

function escapeRegExp(value: string): string {
  return value.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

function normalizeWhitespace(value: string): string {
  return value.trim().replace(/\s+/g, " ");
}

function normalizeType(value: string): string {
  return normalizeWhitespace(value).toLowerCase();
}

function normalizeLabel(value: string): string {
  return normalizeWhitespace(value).toLowerCase();
}

function candidateLabels(
  target: StatementReferenceTarget,
): Array<{ label: string; order: number }> {
  const values = [
    target.authorLabel,
    target.systemNumber,
    ...(target.aliases ?? []),
  ];
  const seen = new Set<string>();
  return values.flatMap((value, order) => {
    if (!value?.trim()) return [];
    const label = normalizeLabel(value);
    if (!label || seen.has(label)) return [];
    seen.add(label);
    return [{ label, order }];
  });
}

function preparedCandidates<T extends StatementReferenceTarget>(
  targets: T[],
  excludedTargetIds: ReadonlySet<string>,
): PreparedStatementCandidate<T>[] {
  return targets
    .flatMap((target) => {
      if (excludedTargetIds.has(target.id)) return [];
      const statementType = target.statementType?.trim();
      const statementIndex = target.statementIndex ?? Number.MAX_SAFE_INTEGER;
      const name = target.name?.trim();
      if (!statementType) {
        return name
          ? [
              {
                target,
                kind: "name" as const,
                name: normalizeLabel(name),
                labelOrder: 0,
                nameLength: name.length,
                statementIndex,
              },
            ]
          : [];
      }
      const type = normalizeType(statementType);
      const nameLength = name?.length ?? 0;
      return candidateLabels(target).map(({ label, order }) => ({
        target,
        kind: "typed" as const,
        type,
        label,
        labelOrder: order,
        nameLength,
        statementIndex,
      }));
    })
    .sort(
      (left, right) =>
        right.nameLength - left.nameLength ||
        left.statementIndex - right.statementIndex ||
        left.labelOrder - right.labelOrder,
    );
}

function editDistanceAtMost(
  left: string,
  right: string,
  maxDistance: number,
): boolean {
  if (Math.abs(left.length - right.length) > maxDistance) return false;
  if (left === right) return true;

  let previous = Array.from({ length: right.length + 1 }, (_, index) => index);
  for (let leftIndex = 1; leftIndex <= left.length; leftIndex += 1) {
    const current = [leftIndex];
    let rowMinimum = current[0];
    for (let rightIndex = 1; rightIndex <= right.length; rightIndex += 1) {
      const cost = left[leftIndex - 1] === right[rightIndex - 1] ? 0 : 1;
      const value = Math.min(
        previous[rightIndex] + 1,
        current[rightIndex - 1] + 1,
        previous[rightIndex - 1] + cost,
      );
      current[rightIndex] = value;
      rowMinimum = Math.min(rowMinimum, value);
    }
    if (rowMinimum > maxDistance) return false;
    previous = current;
  }
  return previous[right.length] <= maxDistance;
}

function statementTypeMatches(candidate: string, expected: string): boolean {
  const normalizedCandidate = normalizeType(candidate);
  if (!normalizedCandidate || normalizedCandidate[0] !== expected[0])
    return false;
  const compactCandidate = normalizedCandidate.replace(/\s+/g, "");
  const compactExpected = expected.replace(/\s+/g, "");
  const maxDistance = compactExpected.length <= 7 ? 1 : 2;
  return editDistanceAtMost(compactCandidate, compactExpected, maxDistance);
}

function labelRegex(label: string): RegExp {
  const pattern = label.split(/\s+/).map(escapeRegExp).join("\\s+");
  return new RegExp(pattern, "gi");
}

function candidateTypeBefore(
  text: string,
  labelStart: number,
  expectedType: string,
) {
  const prefix = text.slice(0, labelStart);
  const match = /([A-Za-z][A-Za-z-]*(?:\s+[A-Za-z][A-Za-z-]*)*)\s*$/.exec(
    prefix,
  );
  if (!match?.[1]) return null;

  const words = Array.from(match[1].matchAll(/[A-Za-z][A-Za-z-]*/g));
  const expectedWordCount = expectedType.split(/\s+/).length;
  if (words.length < expectedWordCount) return null;

  const selectedWords = words.slice(words.length - expectedWordCount);
  const firstWord = selectedWords[0];
  const lastWord = selectedWords[selectedWords.length - 1];
  if (firstWord.index === undefined || lastWord.index === undefined)
    return null;

  const matchStart = labelStart - match[0].length;
  const start = matchStart + firstWord.index;
  const end = matchStart + lastWord.index + lastWord[0].length;
  return {
    text: text.slice(start, end),
    start,
    end,
  };
}

function hasLabelBoundary(text: string, start: number, end: number): boolean {
  const before = text[start - 1];
  const after = text[end];
  if (isWordChar(before) || isWordChar(after)) return false;
  if (before && /[.:-]/.test(before) && isWordChar(text[start - 2]))
    return false;
  if (after && /[.:-]/.test(after) && isWordChar(text[end + 1])) return false;
  return true;
}

function overlapsExisting(
  start: number,
  end: number,
  occupied: ReadonlyArray<readonly [number, number]>,
): boolean {
  return occupied.some(([left, right]) => start < right && end > left);
}

function matchNameCandidate<T extends StatementReferenceTarget>(
  text: string,
  candidate: NameStatementCandidate<T>,
  occupied: ReadonlyArray<readonly [number, number]>,
): StatementReferenceMatch<T> | null {
  const regex = labelRegex(candidate.name);
  let nameMatch: RegExpExecArray | null;
  while ((nameMatch = regex.exec(text)) !== null) {
    const start = nameMatch.index;
    const end = start + nameMatch[0].length;
    if (!hasLabelBoundary(text, start, end)) continue;
    if (overlapsExisting(start, end, occupied)) continue;
    return {
      target: candidate.target,
      start,
      end,
    };
  }
  return null;
}

function matchTypedCandidate<T extends StatementReferenceTarget>(
  text: string,
  candidate: TypedStatementCandidate<T>,
  occupied: ReadonlyArray<readonly [number, number]>,
): StatementReferenceMatch<T> | null {
  const regex = labelRegex(candidate.label);
  let labelMatch: RegExpExecArray | null;
  while ((labelMatch = regex.exec(text)) !== null) {
    const labelStart = labelMatch.index;
    const labelEnd = labelStart + labelMatch[0].length;
    if (!hasLabelBoundary(text, labelStart, labelEnd)) continue;

    const candidateType = candidateTypeBefore(text, labelStart, candidate.type);
    if (!candidateType) continue;
    const start = candidateType.start;
    const end = labelEnd;
    if (overlapsExisting(start, end, occupied)) continue;
    if (!statementTypeMatches(candidateType.text, candidate.type)) continue;

    return {
      target: candidate.target,
      start,
      end,
    };
  }
  return null;
}

function matchCandidate<T extends StatementReferenceTarget>(
  text: string,
  candidate: PreparedStatementCandidate<T>,
  occupied: ReadonlyArray<readonly [number, number]>,
): StatementReferenceMatch<T> | null {
  return candidate.kind === "typed"
    ? matchTypedCandidate(text, candidate, occupied)
    : matchNameCandidate(text, candidate, occupied);
}

export function findStatementReferenceMatches<
  T extends StatementReferenceTarget,
>(
  text: string,
  targets: T[],
  options: { excludedTargetIds?: ReadonlySet<string> } = {},
): StatementReferenceMatch<T>[] {
  const statements = preparedCandidates(
    targets,
    options.excludedTargetIds ?? new Set<string>(),
  );
  if (!text || !statements.length) return [];

  const matches: StatementReferenceMatch<T>[] = [];
  const occupied: Array<[number, number]> = [];
  const matchedTargetIds = new Set<string>();

  for (const statement of statements) {
    if (matchedTargetIds.has(statement.target.id)) continue;
    const match = matchCandidate(text, statement, occupied);
    if (!match) continue;

    occupied.push([match.start, match.end]);
    matchedTargetIds.add(match.target.id);
    matches.push(match);
  }

  return matches;
}

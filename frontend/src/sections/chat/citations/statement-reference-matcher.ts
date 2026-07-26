import statementTypeVocabulary from "@/sections/chat/citations/statement-types.generated.json";

import type {
  StatementCitationTarget,
  StatementNameIdentifier,
} from "@/sections/chat/citations/targets";
import type { StatementNameIdentifierKind } from "@/sections/chat/citations/statement-name-identifier.generated";

export type StatementReferenceTarget = Pick<
  StatementCitationTarget,
  | "id"
  | "name"
  | "statementType"
  | "authorLabel"
  | "systemNumber"
  | "aliases"
  | "identifiers"
  | "statementIndex"
>;

export type StatementNameResolutionMethod =
  | "exact"
  | "exact_alias"
  | "exact_plural"
  | "type_typo"
  | "unique_label_fallback"
  | "parent_label_fallback"
  | "duplicate_fallback"
  | "exact_untyped_name";

export type StatementNameResolutionMetadata = Readonly<{
  method: StatementNameResolutionMethod;
  matchedLabelKind: string;
  labelNormalizationTier: string;
  canonicalType: string | null;
  matchedAlias: string | null;
  typeEditDistance: number | null;
  typeMatchMethod:
    "exact" | "exact_alias" | "exact_plural" | "type_typo" | null;
  candidateCount: number;
  tiedCandidateCount: number;
  ambiguous: boolean;
  tieBreaker: "none" | "statement_index";
  alternatives: readonly number[];
}>;

export type StatementReferenceMatch<T extends StatementReferenceTarget> = {
  target: T;
  start: number;
  end: number;
  resolution: StatementNameResolutionMetadata;
};

type RegistryEntry<T extends StatementReferenceTarget> = Readonly<{
  target: T;
  statementIndex: number;
  canonicalType: string | null;
  displayName: string | null;
  identifiers: readonly StatementNameIdentifier[];
}>;

type ParsedOccurrence = Readonly<{
  rawType: string;
  rawLabel: string;
  rawName: string;
  start: number;
  end: number;
  terminalPunctuationLength: number;
  groupKey: string | null;
}>;

type TypeMatch = Readonly<{
  canonicalType: string;
  method: "exact" | "exact_alias" | "exact_plural" | "type_typo";
  matchedAlias: string | null;
  editDistance: number | null;
}>;

type Resolution<T extends StatementReferenceTarget> = Readonly<{
  target: T;
  statementIndex: number;
  method: StatementNameResolutionMethod;
  matchedLabelKind: StatementNameIdentifierKind | "name";
  labelNormalizationTier: string;
  canonicalType: string | null;
  typeMatch: TypeMatch | null;
  candidateStatementIndices: readonly number[];
  rankedCandidateIndices: readonly number[];
}>;

const typeRows = statementTypeVocabulary.types;
const canonicalTypes = new Set(typeRows.map((row) => row.canonical));
const typeAliases = new Map<string, string>();
for (const row of typeRows) {
  typeAliases.set(row.canonical, row.canonical);
  for (const alias of row.aliases) typeAliases.set(alias, row.canonical);
}

const labelKindOrder: Readonly<Record<StatementNameIdentifierKind, number>> = {
  author_label: 0,
  system_number: 1,
  declared_alias: 2,
};

function normalizeDisplayName(value: string | null | undefined): string {
  return value?.trim().replace(/\s+/g, " ").toLowerCase() ?? "";
}

function escapeRegExp(value: string): string {
  return value.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

function compactType(value: string): string {
  return value.toLowerCase().replace(/[^a-z]/g, "");
}

function exactOrPluralType(value: string): TypeMatch | null {
  const compact = compactType(value);
  if (!compact) return null;
  if (canonicalTypes.has(compact)) {
    return {
      canonicalType: compact,
      method: "exact",
      matchedAlias: null,
      editDistance: null,
    };
  }
  const aliasCanonical = typeAliases.get(compact);
  if (aliasCanonical) {
    return {
      canonicalType: aliasCanonical,
      method: "exact_alias",
      matchedAlias: compact,
      editDistance: null,
    };
  }
  const singular = compact.endsWith("ies")
    ? `${compact.slice(0, -3)}y`
    : compact.endsWith("s")
      ? compact.slice(0, -1)
      : "";
  const pluralCanonical = typeAliases.get(singular);
  return pluralCanonical
    ? {
        canonicalType: pluralCanonical,
        method: "exact_plural",
        matchedAlias: compact,
        editDistance: null,
      }
    : null;
}

function editDistance(left: string, right: string): number {
  if (left === right) return 0;
  let previous = Array.from({ length: right.length + 1 }, (_, index) => index);
  for (let leftIndex = 1; leftIndex <= left.length; leftIndex += 1) {
    const current = [leftIndex];
    for (let rightIndex = 1; rightIndex <= right.length; rightIndex += 1) {
      const cost = left[leftIndex - 1] === right[rightIndex - 1] ? 0 : 1;
      current[rightIndex] = Math.min(
        previous[rightIndex] + 1,
        current[rightIndex - 1] + 1,
        previous[rightIndex - 1] + cost,
      );
    }
    previous = current;
  }
  return previous[right.length];
}

function typeEditBudget(canonical: string): number {
  const policy = statementTypeVocabulary.edit_distance;
  return canonical.length <= policy.short_canonical_max_length
    ? policy.short_canonical_max_distance
    : policy.long_canonical_max_distance;
}

function matchType(
  rawType: string,
  eligibleCanonicalTypes: ReadonlySet<string>,
): TypeMatch | null {
  const exact = exactOrPluralType(rawType);
  if (exact && eligibleCanonicalTypes.has(exact.canonicalType)) return exact;

  const compact = compactType(rawType);
  const eligible = Array.from(eligibleCanonicalTypes)
    .filter((candidate) => canonicalTypes.has(candidate))
    .map((candidate) => ({
      candidate,
      distance: editDistance(compact, candidate),
    }))
    .filter(({ candidate, distance }) => distance <= typeEditBudget(candidate));
  if (!eligible.length) return null;
  const minimum = Math.min(...eligible.map(({ distance }) => distance));
  const nearest = eligible.filter(({ distance }) => distance === minimum);
  if (nearest.length !== 1) return null;
  return {
    canonicalType: nearest[0].candidate,
    method: "type_typo",
    matchedAlias: null,
    editDistance: minimum,
  };
}

function isPlausibleOccurrenceType(rawType: string, rawLabel: string): boolean {
  if (NON_LOCATOR_WORDS.has(rawLabel.toLowerCase().replace(/\.$/, "")))
    return false;
  const compact = compactType(rawType);
  if (compact === "statement" || matchType(rawType, canonicalTypes) !== null)
    return true;
  if (!/\d/.test(rawLabel)) return false;
  if (
    compact.length >= 3 &&
    Array.from(typeAliases.keys()).some(
      (alias) => editDistance(compact, alias) <= 1,
    )
  ) {
    return true;
  }
  return typeRows.some(
    ({ canonical }) =>
      editDistance(compact, canonical) <= typeEditBudget(canonical) + 1,
  );
}

function stripBalancedOuterDelimiters(value: string): string {
  const pairs: Readonly<Record<string, string>> = {
    "(": ")",
    "[": "]",
    "{": "}",
  };
  let current = value.trim();
  while (
    current.length >= 2 &&
    pairs[current[0]] === current[current.length - 1]
  ) {
    current = current.slice(1, -1).trim();
  }
  return current;
}

function normalizeLabel(value: string): string {
  return stripBalancedOuterDelimiters(value).replace(/\s+/g, "").toLowerCase();
}

export function normalizeStatementLabelVariants(
  rawLabel: string,
  parentLabel?: string | null,
) {
  const exact = normalizeLabel(rawLabel);
  if (!exact) return [];
  const variants = [{ kind: "exact", value: exact }];
  const terminal = exact.replace(/\.+$/, "");
  if (terminal && terminal !== exact) {
    variants.push({ kind: "terminal_punctuation", value: terminal });
  }
  const parentSource = terminal || exact;
  const parent =
    parentLabel === undefined
      ? parentSource.replace(/\.?\((?:\d+|[a-z]|[ivxlcdm]+)\)$/i, "")
      : parentLabel
        ? normalizeLabel(parentLabel)
        : "";
  if (parent && !variants.some((variant) => variant.value === parent)) {
    variants.push({ kind: "parent_subitem", value: parent });
  }
  return variants;
}

function compatibilityIdentifiers(
  target: StatementReferenceTarget,
): StatementNameIdentifier[] {
  const identifiers: StatementNameIdentifier[] = [];
  const seen = new Set<string>();
  const add = (
    kind: StatementNameIdentifierKind,
    rawValue: string | null | undefined,
  ) => {
    if (!rawValue?.trim()) return;
    const normalizedLabel = normalizeLabel(rawValue);
    const key = `${kind}\0${normalizedLabel}`;
    if (!normalizedLabel || seen.has(key)) return;
    seen.add(key);
    identifiers.push({
      kind,
      normalizedLabel,
    });
  };
  add("author_label", target.authorLabel);
  add("system_number", target.systemNumber);
  for (const alias of target.aliases) {
    if (normalizeDisplayName(alias) === normalizeDisplayName(target.name))
      continue;
    if (/^[A-Za-z]+\.?\s+/.test(alias)) continue;
    add("declared_alias", alias);
  }
  return identifiers;
}

function preparedRegistry<T extends StatementReferenceTarget>(
  targets: readonly T[],
  excludedTargetIds: ReadonlySet<string>,
): RegistryEntry<T>[] {
  return targets.flatMap((target) => {
    if (excludedTargetIds.has(target.id)) return [];
    const exactType = target.statementType
      ? exactOrPluralType(target.statementType)
      : null;
    const canonicalType = exactType?.canonicalType ?? null;
    const structuredIdentifiers = (target.identifiers ?? [])
      .map((identifier) => ({
        kind: identifier.kind,
        normalizedLabel: normalizeLabel(identifier.normalizedLabel),
      }))
      .filter((identifier) => identifier.normalizedLabel);
    const compatibility = compatibilityIdentifiers(target);
    const identifiers = structuredIdentifiers.length
      ? structuredIdentifiers.filter(
          (identifier, index, values) =>
            values.findIndex(
              (candidate) =>
                candidate.kind === identifier.kind &&
                candidate.normalizedLabel === identifier.normalizedLabel,
            ) === index,
        )
      : compatibility;
    return [
      {
        target,
        statementIndex: target.statementIndex,
        canonicalType,
        displayName: target.name ?? null,
        identifiers,
      },
    ];
  });
}

const LABEL_PATTERN =
  "(?:[A-Za-z]{1,8}\\s+(?=\\d))?[A-Za-z0-9]+" +
  "(?:\\s*[.:-]\\s*[A-Za-z0-9]+)*" +
  "(?:\\s*\\(\\s*[A-Za-z0-9]+\\s*\\))?";

const MAX_STATEMENT_RANGE_EXPANSION = 8;
const NUMERIC_LOCATOR_PATTERN = "\\d+(?:\\.\\d+)*";
const ARTICLE_PREFIXES = new Set(["a", "an", "the"]);
const NON_LOCATOR_WORDS = new Set([
  "a",
  "an",
  "and",
  "for",
  "from",
  "in",
  "of",
  "or",
  "the",
]);

function articlePrefixedSurface(
  text: string,
  start: number,
  rawType: string,
): boolean {
  if (ARTICLE_PREFIXES.has(rawType.toLowerCase())) return true;
  const previous = text
    .slice(0, start)
    .trimEnd()
    .match(/([A-Za-z]+)$/);
  return Boolean(previous && ARTICLE_PREFIXES.has(previous[1].toLowerCase()));
}

function expandedSimpleRange(
  start: string,
  end: string,
): readonly string[] | null {
  if (!/^\d+$/.test(start) || !/^\d+$/.test(end)) return null;
  const first = Number(start);
  const last = Number(end);
  const count = last - first + 1;
  if (count < 2 || count > MAX_STATEMENT_RANGE_EXPANSION) return null;
  return Array.from({ length: count }, (_, index) => String(first + index));
}

function groupedNumericOccurrences(text: string): {
  occurrences: ParsedOccurrence[];
  occupied: Array<readonly [number, number]>;
} {
  const startRegex = new RegExp(
    `(^|[^A-Za-z0-9_])([A-Za-z]{2,24})\\.?\\s+(${NUMERIC_LOCATOR_PATTERN})`,
    "gi",
  );
  const rangeRegex = new RegExp(
    `^\\s*[-–—]\\s*(${NUMERIC_LOCATOR_PATTERN})`,
    "i",
  );
  const listRegex = new RegExp(
    `^(?:\\s*,\\s*(?:and\\s+)?|\\s+and\\s+)(?:([A-Za-z]{2,24})\\.?\\s+)?(${NUMERIC_LOCATOR_PATTERN})`,
    "i",
  );
  const occurrences: ParsedOccurrence[] = [];
  const occupied: Array<readonly [number, number]> = [];
  let cursorFloor = 0;
  let startMatch: RegExpExecArray | null;
  while ((startMatch = startRegex.exec(text)) !== null) {
    const prefixLength = startMatch[1]?.length ?? 0;
    const start = startMatch.index + prefixLength;
    if (start < cursorFloor) continue;
    const rawType = startMatch[2];
    const firstLabel = startMatch[3];
    const typeMatch = exactOrPluralType(rawType);
    if (!typeMatch || articlePrefixedSurface(text, start, rawType)) {
      continue;
    }
    const firstLabelStart =
      startMatch.index + startMatch[0].lastIndexOf(firstLabel);
    const firstLabelEnd = firstLabelStart + firstLabel.length;
    const rangeMatch = rangeRegex.exec(text.slice(firstLabelEnd));
    if (rangeMatch) {
      const end = firstLabelEnd + rangeMatch[0].length;
      const expanded = expandedSimpleRange(firstLabel, rangeMatch[1]);
      occupied.push([start, end]);
      cursorFloor = end;
      if (!expanded) continue;
      const groupKey = `${start}:${end}`;
      occurrences.push(
        ...expanded.map((rawLabel) => ({
          rawType,
          rawLabel,
          rawName: text.slice(start, end),
          start,
          end,
          terminalPunctuationLength: 0,
          groupKey,
        })),
      );
      continue;
    }

    const atoms: ParsedOccurrence[] = [
      {
        rawType,
        rawLabel: firstLabel,
        rawName: text.slice(start, firstLabelEnd),
        start,
        end: firstLabelEnd,
        terminalPunctuationLength: 0,
        groupKey: null,
      },
    ];
    let cursor = firstLabelEnd;
    let continuation: RegExpExecArray | null;
    while ((continuation = listRegex.exec(text.slice(cursor))) !== null) {
      const repeatedType = continuation[1];
      const atomType = repeatedType || rawType;
      if (repeatedType) {
        const repeatedMatch = exactOrPluralType(repeatedType);
        if (
          !repeatedMatch ||
          repeatedMatch.canonicalType !== typeMatch.canonicalType
        )
          break;
      }
      const rawLabel = continuation[2];
      const relativeStart = continuation[0].lastIndexOf(
        repeatedType || rawLabel,
      );
      const atomStart = cursor + relativeStart;
      const atomEnd =
        cursor + continuation[0].lastIndexOf(rawLabel) + rawLabel.length;
      atoms.push({
        rawType: atomType,
        rawLabel,
        rawName: text.slice(atomStart, atomEnd),
        start: atomStart,
        end: atomEnd,
        terminalPunctuationLength: 0,
        groupKey: null,
      });
      cursor += continuation[0].length;
    }
    if (atoms.length < 2) continue;
    const groupKey = `${start}:${cursor}`;
    occurrences.push(...atoms.map((atom) => ({ ...atom, groupKey })));
    occupied.push([start, cursor]);
    cursorFloor = cursor;
  }
  return { occurrences, occupied };
}

export function parseStatementNameMentions(text: string): ParsedOccurrence[] {
  const grouped = groupedNumericOccurrences(text);
  const regex = new RegExp(
    `(?=(^|[^A-Za-z0-9_])(([A-Za-z]{2,24})\\.?\\s+(${LABEL_PATTERN})(\\.)?)(?![A-Za-z0-9_]|[.:-][A-Za-z0-9]))`,
    "gi",
  );
  const occurrences: ParsedOccurrence[] = [...grouped.occurrences];
  let match: RegExpExecArray | null;
  while ((match = regex.exec(text)) !== null) {
    const prefixLength = match[1]?.length ?? 0;
    const rawName = match[2];
    const rawType = match[3];
    const rawLabel = `${match[4]}${match[5] ?? ""}`;
    const start = match.index + prefixLength;
    if (
      rawName &&
      rawType &&
      rawLabel &&
      !grouped.occupied.some(
        ([left, right]) => left <= start && start < right,
      ) &&
      !articlePrefixedSurface(text, start, rawType) &&
      !/^[-–—]/.test(text.slice(start + rawName.length)) &&
      isPlausibleOccurrenceType(rawType, rawLabel)
    ) {
      occurrences.push({
        rawType,
        rawLabel,
        rawName,
        start,
        end: start + rawName.length,
        terminalPunctuationLength: match[5]?.length ?? 0,
        groupKey: null,
      });
    }
    regex.lastIndex = match.index + 1;
  }
  return occurrences.toSorted(
    (left, right) =>
      left.start - right.start ||
      left.end - right.end ||
      left.rawLabel.localeCompare(right.rawLabel),
  );
}

function exactUnrecognizedDisplayNameOccurrences<
  T extends StatementReferenceTarget,
>(text: string, registry: readonly RegistryEntry<T>[]): ParsedOccurrence[] {
  const seenNames = new Set<string>();
  return registry.flatMap((entry) => {
    const name = normalizeDisplayName(entry.displayName);
    if (entry.canonicalType !== null || !name || seenNames.has(name)) return [];
    seenNames.add(name);

    const pattern = name.split(" ").map(escapeRegExp).join("\\s+");
    const regex = new RegExp(pattern, "gi");
    const occurrences: ParsedOccurrence[] = [];
    let match: RegExpExecArray | null;
    while ((match = regex.exec(text)) !== null) {
      const start = match.index;
      const end = start + match[0].length;
      if (/[A-Za-z0-9_]/.test(text[start - 1] ?? "")) continue;
      if (/[A-Za-z0-9_]/.test(text[end] ?? "")) continue;
      occurrences.push({
        rawType: "",
        rawLabel: "",
        rawName: match[0],
        start,
        end,
        terminalPunctuationLength: 0,
        groupKey: null,
      });
    }
    return occurrences;
  });
}

function bestIdentifier<T extends StatementReferenceTarget>(
  entry: RegistryEntry<T>,
  normalizedLabel: string,
): StatementNameIdentifier | null {
  const matches = entry.identifiers.filter(
    (identifier) => identifier.normalizedLabel === normalizedLabel,
  );
  matches.sort(
    (left, right) =>
      labelKindOrder[left.kind] - labelKindOrder[right.kind] ||
      left.kind.localeCompare(right.kind),
  );
  return matches[0] ?? null;
}

function resolutionMetadata<T extends StatementReferenceTarget>(
  resolution: Resolution<T>,
): StatementNameResolutionMetadata {
  const ambiguous = resolution.rankedCandidateIndices.length > 1;
  return {
    method: resolution.method,
    matchedLabelKind: resolution.matchedLabelKind,
    labelNormalizationTier: resolution.labelNormalizationTier,
    canonicalType: resolution.canonicalType,
    matchedAlias: resolution.typeMatch?.matchedAlias ?? null,
    typeEditDistance: resolution.typeMatch?.editDistance ?? null,
    typeMatchMethod: resolution.typeMatch?.method ?? null,
    candidateCount: resolution.candidateStatementIndices.length,
    tiedCandidateCount: resolution.rankedCandidateIndices.length,
    ambiguous,
    tieBreaker: ambiguous ? "statement_index" : "none",
    alternatives: ambiguous ? resolution.rankedCandidateIndices : [],
  };
}

function resolveOccurrence<T extends StatementReferenceTarget>(
  occurrence: ParsedOccurrence,
  registry: readonly RegistryEntry<T>[],
): Resolution<T> | null {
  const exactNameCandidates = registry.filter(
    (entry) =>
      entry.canonicalType === null &&
      normalizeDisplayName(entry.displayName) ===
        normalizeDisplayName(occurrence.rawName),
  );
  if (exactNameCandidates.length) {
    const tied = exactNameCandidates.toSorted(
      (left, right) => left.statementIndex - right.statementIndex,
    );
    const candidateIndices = tied.map((candidate) => candidate.statementIndex);
    return {
      target: tied[0].target,
      statementIndex: tied[0].statementIndex,
      method: tied.length > 1 ? "duplicate_fallback" : "exact_untyped_name",
      matchedLabelKind: "name",
      labelNormalizationTier: "exact",
      canonicalType: null,
      typeMatch: null,
      candidateStatementIndices: candidateIndices,
      rankedCandidateIndices: candidateIndices,
    };
  }

  for (const variant of normalizeStatementLabelVariants(occurrence.rawLabel)) {
    const labelCandidates = registry.flatMap((entry) => {
      const identifier = bestIdentifier(entry, variant.value);
      return identifier ? [{ entry, identifier }] : [];
    });
    if (!labelCandidates.length) continue;

    const eligibleTypes = new Set(
      labelCandidates.flatMap(({ entry }) =>
        entry.canonicalType ? [entry.canonicalType] : [],
      ),
    );
    const typeMatch = matchType(occurrence.rawType, eligibleTypes);
    const globallyRecognizedType = matchType(
      occurrence.rawType,
      canonicalTypes,
    );
    const typedCandidates = typeMatch
      ? labelCandidates.filter(
          ({ entry }) => entry.canonicalType === typeMatch.canonicalType,
        )
      : [];
    const tied = typedCandidates.length
      ? typedCandidates
      : labelCandidates.length === 1 &&
          variant.kind !== "parent_subitem" &&
          globallyRecognizedType === null
        ? labelCandidates
        : [];
    if (!tied.length) continue;

    tied.sort(
      (left, right) => left.entry.statementIndex - right.entry.statementIndex,
    );
    const selected = tied[0];
    const duplicate = tied.length > 1;
    const baseMethod = typedCandidates.length
      ? (typeMatch?.method ?? "exact")
      : "unique_label_fallback";
    const method: StatementNameResolutionMethod = duplicate
      ? "duplicate_fallback"
      : variant.kind === "parent_subitem"
        ? "parent_label_fallback"
        : baseMethod;
    return {
      target: selected.entry.target,
      statementIndex: selected.entry.statementIndex,
      method,
      matchedLabelKind: selected.identifier.kind,
      labelNormalizationTier: variant.kind,
      canonicalType: selected.entry.canonicalType,
      typeMatch,
      candidateStatementIndices: labelCandidates
        .map(({ entry }) => entry.statementIndex)
        .toSorted((left, right) => left - right),
      rankedCandidateIndices: tied.map(({ entry }) => entry.statementIndex),
    };
  }
  return null;
}

function overlapsExisting(
  start: number,
  end: number,
  groupKey: string | null,
  occupied: ReadonlyArray<
    Readonly<{ start: number; end: number; groupKey: string | null }>
  >,
): boolean {
  return occupied.some(
    (item) =>
      start < item.end &&
      end > item.start &&
      !(groupKey && item.groupKey === groupKey),
  );
}

export function findStatementReferenceMatches<
  T extends StatementReferenceTarget,
>(
  text: string,
  targets: readonly T[],
  options: { excludedTargetIds?: ReadonlySet<string> } = {},
): StatementReferenceMatch<T>[] {
  const registry = preparedRegistry(
    targets,
    options.excludedTargetIds ?? new Set<string>(),
  );
  if (!text || !registry.length) return [];

  const matches: StatementReferenceMatch<T>[] = [];
  const occupied: Array<{
    start: number;
    end: number;
    groupKey: string | null;
  }> = [];
  const matchedTargetIds = new Set<string>();
  const occurrences = [
    ...parseStatementNameMentions(text),
    ...exactUnrecognizedDisplayNameOccurrences(text, registry),
  ].toSorted(
    (left, right) =>
      left.start - right.start ||
      right.end - left.end ||
      left.rawLabel.localeCompare(right.rawLabel),
  );
  for (const occurrence of occurrences) {
    const resolution = resolveOccurrence(occurrence, registry);
    if (!resolution || matchedTargetIds.has(resolution.target.id)) continue;
    const end =
      resolution.labelNormalizationTier === "terminal_punctuation"
        ? occurrence.end - occurrence.terminalPunctuationLength
        : occurrence.end;
    if (overlapsExisting(occurrence.start, end, occurrence.groupKey, occupied))
      continue;
    occupied.push({
      start: occurrence.start,
      end,
      groupKey: occurrence.groupKey,
    });
    matchedTargetIds.add(resolution.target.id);
    matches.push({
      target: resolution.target,
      start: occurrence.start,
      end,
      resolution: resolutionMetadata(resolution),
    });
  }
  return matches;
}

declare const canonicalThreadIdBrand: unique symbol;

export type CanonicalThreadId = string & {
  readonly [canonicalThreadIdBrand]: "CanonicalThreadId";
};

function assertCanonicalThreadId(
  value: string,
): asserts value is CanonicalThreadId {
  if (!value.trim() || value.startsWith("__LOCALID_")) {
    throw new Error("Chat thread initialization did not settle.");
  }
}

export function canonicalThreadId(value: string): CanonicalThreadId {
  assertCanonicalThreadId(value);
  return value;
}

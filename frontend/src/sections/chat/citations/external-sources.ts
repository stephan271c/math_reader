/** Indexed corpora share citation identity and trusted source-link handling. */
export const CITABLE_EXTERNAL_SOURCE_HOSTS = {
  nlab: "ncatlab.org",
  stacks: "stacks.math.columbia.edu",
  wikipedia: "en.wikipedia.org",
} as const;

export type CitableExternalSource = keyof typeof CITABLE_EXTERNAL_SOURCE_HOSTS;

export function isCitableExternalSource(
  source: string,
): source is CitableExternalSource {
  return Object.hasOwn(CITABLE_EXTERNAL_SOURCE_HOSTS, source);
}

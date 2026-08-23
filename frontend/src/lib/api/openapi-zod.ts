import { z } from "zod";

/**
 * OpenAPI maxLength counts Unicode code points; JavaScript's String.length,
 * used by generated Zod `.max()`, counts UTF-16 code units.
 */
export function codePointBoundedString(maximum: number) {
  return z
    .string()
    .refine(
      (value) => Array.from(value).length <= maximum,
      `Expected at most ${maximum} Unicode code points`,
    );
}

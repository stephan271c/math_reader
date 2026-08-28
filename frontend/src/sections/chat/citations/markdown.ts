import { defaultUrlTransform } from "react-markdown";

import { CitationIndex } from "@/sections/chat/citations/citation-index";
import type { CitationTarget } from "@/sections/chat/citations/targets";
import {
  annotateMarkdownWithCitationIndexForProjection,
  type AnnotatedCitationMarkdown,
  type CitationAnnotationOptions,
} from "@/sections/chat/citations/markdown-internal";

export type { AnnotatedCitationMarkdown };

export type InternalCitationUri = Readonly<{ encodedIdentifier: string }>;

export function parseInternalCitationUri(
  url: string | undefined,
): InternalCitationUri | null {
  if (url === undefined || !/^citation:/i.test(url)) return null;
  return { encodedIdentifier: url.slice(url.indexOf(":") + 1) };
}

export function citationUrlTransform(url: string, key: string): string {
  if (key === "href" && parseInternalCitationUri(url)) {
    return url;
  }
  return defaultUrlTransform(url);
}

export function annotateMarkdownWithCitations(
  markdown: string,
  targets: CitationTarget[],
  options: CitationAnnotationOptions = {},
): AnnotatedCitationMarkdown {
  return annotateMarkdownWithCitationIndexForProjection(
    markdown,
    new CitationIndex(targets),
    options,
  ).annotation;
}

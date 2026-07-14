import { defaultUrlTransform } from "react-markdown";

import { CitationIndex } from "@/sections/chat/citations/citation-index";
import type { CitationTarget } from "@/sections/chat/citations/targets";
import {
  annotateMarkdownWithCitationIndexForProjection,
  type AnnotatedCitationMarkdown,
} from "@/sections/chat/citations/markdown-internal";

export type { AnnotatedCitationMarkdown };

type CitationAnnotationOptions = {
  currentStatementDocumentId?: string | null;
};

export function citationUrlTransform(url: string, key: string): string {
  if (key === "href" && url.startsWith("citation:")) {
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

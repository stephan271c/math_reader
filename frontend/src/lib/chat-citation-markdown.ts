import { defaultUrlTransform } from "react-markdown";

import { CitationIndex } from "@/lib/chat-citation-index";
import type { CitationTarget } from "@/lib/chat-citation-targets";
import {
  annotateMarkdownWithCitationIndexForProjection,
  type AnnotatedCitationMarkdown,
} from "@/lib/chat-citation-markdown-internal";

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

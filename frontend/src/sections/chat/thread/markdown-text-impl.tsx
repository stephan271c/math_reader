"use client";

import "./markdown-styles.css";

import ReactMarkdown, { type Components } from "react-markdown";
import remarkGfm from "remark-gfm";
import rehypeKatex from "rehype-katex";
import remarkMath from "remark-math";
import { lazy, Suspense, useMemo, type ComponentProps, type FC } from "react";
import { CheckIcon, CopyIcon } from "lucide-react";

import { CitationButton } from "@/sections/chat/citations/citation-button";
import { ExternalSourceCitationMarker } from "@/sections/chat/citations/external-source-citation-preview";
import { TooltipIconButton } from "@/sections/chat/thread/tooltip-icon-button";
import {
  citationUrlTransform,
  parseInternalCitationUri,
} from "@/sections/chat/citations/markdown";
import type { CitationTarget } from "@/sections/chat/citations/targets";
import { useCopyFeedback } from "@/sections/chat/thread/use-copy-feedback";
import { cn } from "@/lib/utils";

import "katex/dist/katex.min.css";

interface CodeHeaderProps {
  language?: string;
  code: string;
}

interface SyntaxHighlighterProps {
  children: string;
  language: string;
  className?: string;
}

const LazySyntaxHighlighter = lazy(async () => {
  const { SyntaxHighlighter } =
    await import("@/sections/chat/thread/syntax-highlighter");
  return { default: SyntaxHighlighter };
});

const EMPTY_CITATION_TARGETS: CitationTarget[] = [];
const REMARK_PLUGINS = [remarkGfm, remarkMath] satisfies NonNullable<
  ComponentProps<typeof ReactMarkdown>["remarkPlugins"]
>;
const REHYPE_PLUGINS = [rehypeKatex] satisfies NonNullable<
  ComponentProps<typeof ReactMarkdown>["rehypePlugins"]
>;

const CodeHeader: FC<CodeHeaderProps> = ({ language, code }) => {
  const { copy, isCopied } = useCopyFeedback(3000);
  const onCopy = () => {
    if (!code || isCopied) return;
    void copy(code);
  };

  return (
    <div
      data-annotation-exclude
      className="flex items-center justify-between gap-4 rounded-t-lg bg-zinc-900 px-4 py-2 text-sm font-semibold text-white"
    >
      <span className="lowercase [&>span]:text-xs">{language}</span>
      <TooltipIconButton tooltip="Copy" onClick={onCopy}>
        {!isCopied && <CopyIcon />}
        {isCopied && <CheckIcon />}
      </TooltipIconButton>
    </div>
  );
};

const SyntaxHighlighterFallback: FC<SyntaxHighlighterProps> = ({
  children,
  className,
}) => {
  return (
    <code
      className={cn(
        "block whitespace-pre px-4 py-6 font-mono text-sm font-normal leading-6 text-zinc-100",
        className,
      )}
    >
      {children}
    </code>
  );
};

const FencedCodeBlock: FC<SyntaxHighlighterProps> = ({
  children,
  language,
  className,
}) => {
  return (
    <>
      <CodeHeader language={language} code={children} />
      <Suspense
        fallback={
          <SyntaxHighlighterFallback language={language} className={className}>
            {children}
          </SyntaxHighlighterFallback>
        }
      >
        <LazySyntaxHighlighter language={language} className={className}>
          {children}
        </LazySyntaxHighlighter>
      </Suspense>
    </>
  );
};

export interface MarkdownTextImplProps {
  children: string;
  className?: string;
  citationTargets?: CitationTarget[];
  presentation?: "default" | "citation-preview";
  suppressLinksAndImages?: boolean;
  selectedCitationId?: string | null;
  onCitationClick?: (target: CitationTarget) => void;
}

function uniqueCitationTargetsById(
  citationTargets: CitationTarget[],
): Map<string, CitationTarget> {
  const targets = new Map<string, CitationTarget>();
  const ambiguousIds = new Set<string>();
  for (const target of citationTargets) {
    if (targets.has(target.id)) {
      targets.delete(target.id);
      ambiguousIds.add(target.id);
    } else if (!ambiguousIds.has(target.id)) {
      targets.set(target.id, target);
    }
  }
  return targets;
}

function decodeCitationHref(href: string | undefined): string | null {
  const citation = parseInternalCitationUri(href);
  if (!citation) return null;
  try {
    return decodeURIComponent(citation.encodedIdentifier);
  } catch {
    return null;
  }
}

const codeRenderer = (({ className, children, node: _node, ...props }) => {
  const match = /language-(\w+)/.exec(className || "");

  if (match) {
    const language = match[1];
    const code = String(children).replace(/\n$/, "");

    return (
      <FencedCodeBlock language={language} className={className}>
        {code}
      </FencedCodeBlock>
    );
  }

  return (
    <code className={cn("rounded font-semibold", className)} {...props}>
      {children}
    </code>
  );
}) satisfies Components["code"];

const plainCodeRenderer = (({ className, children, node: _node, ...props }) => {
  const fenced = /language-(\w+)/.test(className || "");
  return (
    <code
      className={cn(
        fenced
          ? "block whitespace-pre px-4 py-4 font-mono text-xs font-normal leading-5 text-zinc-100"
          : "rounded font-semibold",
        className,
      )}
      {...props}
    >
      {children}
    </code>
  );
}) satisfies Components["code"];

const defaultComponents = {
  h1: ({ className, node: _node, ...props }) => (
    <h1
      className={cn(
        "mb-8 scroll-m-20 text-4xl font-extrabold tracking-tight last:mb-0",
        className,
      )}
      {...props}
    />
  ),
  h2: ({ className, node: _node, ...props }) => (
    <h2
      className={cn(
        "mb-4 mt-8 scroll-m-20 text-3xl font-semibold tracking-tight first:mt-0 last:mb-0",
        className,
      )}
      {...props}
    />
  ),
  h3: ({ className, node: _node, ...props }) => (
    <h3
      className={cn(
        "mb-4 mt-6 scroll-m-20 text-2xl font-semibold tracking-tight first:mt-0 last:mb-0",
        className,
      )}
      {...props}
    />
  ),
  h4: ({ className, node: _node, ...props }) => (
    <h4
      className={cn(
        "mb-4 mt-6 scroll-m-20 text-xl font-semibold tracking-tight first:mt-0 last:mb-0",
        className,
      )}
      {...props}
    />
  ),
  h5: ({ className, node: _node, ...props }) => (
    <h5
      className={cn(
        "my-4 text-lg font-semibold first:mt-0 last:mb-0",
        className,
      )}
      {...props}
    />
  ),
  h6: ({ className, node: _node, ...props }) => (
    <h6
      className={cn("my-4 font-semibold first:mt-0 last:mb-0", className)}
      {...props}
    />
  ),
  p: ({ className, node: _node, ...props }) => (
    <p
      className={cn("mb-5 mt-5 leading-7 first:mt-0 last:mb-0", className)}
      {...props}
    />
  ),
  blockquote: ({ className, node: _node, ...props }) => (
    <blockquote
      className={cn("max-w-full border-l-2 pl-6 italic", className)}
      {...props}
    />
  ),
  ul: ({ className, node: _node, ...props }) => (
    <ul
      className={cn("my-5 ml-6 list-disc [&>li]:mt-2", className)}
      {...props}
    />
  ),
  ol: ({ className, node: _node, ...props }) => (
    <ol
      className={cn("my-5 ml-6 list-decimal [&>li]:mt-2", className)}
      {...props}
    />
  ),
  hr: ({ className, node: _node, ...props }) => (
    <hr className={cn("my-5 border-b", className)} {...props} />
  ),
  table: ({ className, node: _node, ...props }) => (
    <table
      className={cn(
        "my-5 w-full max-w-full border-separate border-spacing-0 overflow-y-auto",
        className,
      )}
      {...props}
    />
  ),
  th: ({ className, node: _node, ...props }) => (
    <th
      className={cn(
        "bg-muted px-4 py-2 text-left font-bold first:rounded-tl-lg last:rounded-tr-lg [&[align=center]]:text-center [&[align=right]]:text-right",
        className,
      )}
      {...props}
    />
  ),
  td: ({ className, node: _node, ...props }) => (
    <td
      className={cn(
        "border-b border-l px-4 py-2 text-left last:border-r [&[align=center]]:text-center [&[align=right]]:text-right",
        className,
      )}
      {...props}
    />
  ),
  tr: ({ className, node: _node, ...props }) => (
    <tr
      className={cn(
        "m-0 border-b p-0 first:border-t [&:last-child>td:first-child]:rounded-bl-lg [&:last-child>td:last-child]:rounded-br-lg",
        className,
      )}
      {...props}
    />
  ),
  sup: ({ className, node: _node, ...props }) => (
    <sup
      className={cn("[&>a]:text-xs [&>a]:no-underline", className)}
      {...props}
    />
  ),
  pre: ({ className, node: _node, ...props }) => (
    <pre
      className={cn(
        "max-w-full overflow-x-auto rounded-lg bg-black text-white",
        className,
      )}
      {...props}
    />
  ),
  code: codeRenderer,
} satisfies Components;

export function MarkdownTextImpl({
  children,
  className,
  citationTargets = EMPTY_CITATION_TARGETS,
  presentation = "default",
  suppressLinksAndImages = false,
  selectedCitationId,
  onCitationClick,
}: MarkdownTextImplProps) {
  const citationTargetById = useMemo(
    () => uniqueCitationTargetsById(citationTargets),
    [citationTargets],
  );
  const components = useMemo<Components>(() => {
    const dynamicComponents = {
      ...defaultComponents,
      code:
        presentation === "citation-preview" ? plainCodeRenderer : codeRenderer,
      a: ({
        className,
        href,
        children: linkChildren,
        node: _node,
        ...props
      }) => {
        if (suppressLinksAndImages) {
          return <span className={className}>{linkChildren}</span>;
        }
        const citationId = decodeCitationHref(href);
        const target = citationId
          ? citationTargetById.get(citationId)
          : undefined;
        if (target?.kind === "external-source") {
          return (
            <ExternalSourceCitationMarker className={className} target={target}>
              {linkChildren}
            </ExternalSourceCitationMarker>
          );
        }
        if (
          target?.kind === "chunk" ||
          target?.kind === "statement" ||
          target?.kind === "read"
        ) {
          const selected = selectedCitationId === target.id;
          return (
            <CitationButton
              className={cn("mx-0.5 align-baseline", className)}
              selected={selected}
              target={target}
              onClick={() => onCitationClick?.(target)}
            >
              {linkChildren}
            </CitationButton>
          );
        }
        if (parseInternalCitationUri(href)) {
          return <span className={className}>{linkChildren}</span>;
        }
        return (
          <a
            className={cn(
              "text-primary font-medium underline underline-offset-4",
              className,
            )}
            href={href}
            {...props}
          >
            {linkChildren}
          </a>
        );
      },
    } satisfies Components;

    if (!suppressLinksAndImages) {
      return dynamicComponents;
    }

    return {
      ...dynamicComponents,
      img: ({ alt, node: _node }) => (alt ? <span>{alt}</span> : null),
    } satisfies Components;
  }, [
    citationTargetById,
    onCitationClick,
    presentation,
    selectedCitationId,
    suppressLinksAndImages,
  ]);

  return (
    <div className={cn("markdown-content min-w-0 max-w-full", className)}>
      <ReactMarkdown
        remarkPlugins={REMARK_PLUGINS}
        rehypePlugins={REHYPE_PLUGINS}
        components={components}
        urlTransform={citationUrlTransform}
      >
        {children}
      </ReactMarkdown>
    </div>
  );
}

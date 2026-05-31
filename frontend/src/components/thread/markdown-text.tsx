"use client";

import "./markdown-styles.css";

import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import rehypeKatex from "rehype-katex";
import remarkMath from "remark-math";
import { FC, lazy, memo, Suspense, useMemo, useState } from "react";
import { CheckIcon, CopyIcon } from "lucide-react";

import { TooltipIconButton } from "@/components/thread/tooltip-icon-button";
import {
  citationUrlTransform,
  type CitationTarget,
} from "@/lib/chat-citations";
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
    await import("@/components/thread/syntax-highlighter");
  return { default: SyntaxHighlighter };
});

const useCopyToClipboard = ({
  copiedDuration = 3000,
}: {
  copiedDuration?: number;
} = {}) => {
  const [isCopied, setIsCopied] = useState<boolean>(false);

  const copyToClipboard = (value: string) => {
    if (!value) return;

    navigator.clipboard.writeText(value).then(() => {
      setIsCopied(true);
      setTimeout(() => setIsCopied(false), copiedDuration);
    });
  };

  return { isCopied, copyToClipboard };
};

const CodeHeader: FC<CodeHeaderProps> = ({ language, code }) => {
  const { isCopied, copyToClipboard } = useCopyToClipboard();
  const onCopy = () => {
    if (!code || isCopied) return;
    copyToClipboard(code);
  };

  return (
    <div className="flex items-center justify-between gap-4 rounded-t-lg bg-zinc-900 px-4 py-2 text-sm font-semibold text-white">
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

interface MarkdownTextProps {
  children: string;
  className?: string;
  citationTargets?: CitationTarget[];
  suppressLinksAndImages?: boolean;
  selectedCitationId?: string | null;
  onCitationClick?: (target: CitationTarget) => void;
}

const citationHrefPrefix = "citation:";

function decodeCitationHref(href: string | undefined): string | null {
  if (!href?.startsWith(citationHrefPrefix)) return null;
  try {
    return decodeURIComponent(href.slice(citationHrefPrefix.length));
  } catch {
    return null;
  }
}

const defaultComponents: any = {
  h1: ({ className, ...props }: { className?: string }) => (
    <h1
      className={cn(
        "mb-8 scroll-m-20 text-4xl font-extrabold tracking-tight last:mb-0",
        className,
      )}
      {...props}
    />
  ),
  h2: ({ className, ...props }: { className?: string }) => (
    <h2
      className={cn(
        "mb-4 mt-8 scroll-m-20 text-3xl font-semibold tracking-tight first:mt-0 last:mb-0",
        className,
      )}
      {...props}
    />
  ),
  h3: ({ className, ...props }: { className?: string }) => (
    <h3
      className={cn(
        "mb-4 mt-6 scroll-m-20 text-2xl font-semibold tracking-tight first:mt-0 last:mb-0",
        className,
      )}
      {...props}
    />
  ),
  h4: ({ className, ...props }: { className?: string }) => (
    <h4
      className={cn(
        "mb-4 mt-6 scroll-m-20 text-xl font-semibold tracking-tight first:mt-0 last:mb-0",
        className,
      )}
      {...props}
    />
  ),
  h5: ({ className, ...props }: { className?: string }) => (
    <h5
      className={cn(
        "my-4 text-lg font-semibold first:mt-0 last:mb-0",
        className,
      )}
      {...props}
    />
  ),
  h6: ({ className, ...props }: { className?: string }) => (
    <h6
      className={cn("my-4 font-semibold first:mt-0 last:mb-0", className)}
      {...props}
    />
  ),
  p: ({ className, ...props }: { className?: string }) => (
    <p
      className={cn("mb-5 mt-5 leading-7 first:mt-0 last:mb-0", className)}
      {...props}
    />
  ),
  a: ({ className, ...props }: { className?: string }) => (
    <a
      className={cn(
        "text-primary font-medium underline underline-offset-4",
        className,
      )}
      {...props}
    />
  ),
  blockquote: ({ className, ...props }: { className?: string }) => (
    <blockquote
      className={cn("max-w-full border-l-2 pl-6 italic", className)}
      {...props}
    />
  ),
  ul: ({ className, ...props }: { className?: string }) => (
    <ul
      className={cn("my-5 ml-6 list-disc [&>li]:mt-2", className)}
      {...props}
    />
  ),
  ol: ({ className, ...props }: { className?: string }) => (
    <ol
      className={cn("my-5 ml-6 list-decimal [&>li]:mt-2", className)}
      {...props}
    />
  ),
  hr: ({ className, ...props }: { className?: string }) => (
    <hr className={cn("my-5 border-b", className)} {...props} />
  ),
  table: ({ className, ...props }: { className?: string }) => (
    <table
      className={cn(
        "my-5 w-full max-w-full border-separate border-spacing-0 overflow-y-auto",
        className,
      )}
      {...props}
    />
  ),
  th: ({ className, ...props }: { className?: string }) => (
    <th
      className={cn(
        "bg-muted px-4 py-2 text-left font-bold first:rounded-tl-lg last:rounded-tr-lg [&[align=center]]:text-center [&[align=right]]:text-right",
        className,
      )}
      {...props}
    />
  ),
  td: ({ className, ...props }: { className?: string }) => (
    <td
      className={cn(
        "border-b border-l px-4 py-2 text-left last:border-r [&[align=center]]:text-center [&[align=right]]:text-right",
        className,
      )}
      {...props}
    />
  ),
  tr: ({ className, ...props }: { className?: string }) => (
    <tr
      className={cn(
        "m-0 border-b p-0 first:border-t [&:last-child>td:first-child]:rounded-bl-lg [&:last-child>td:last-child]:rounded-br-lg",
        className,
      )}
      {...props}
    />
  ),
  sup: ({ className, ...props }: { className?: string }) => (
    <sup
      className={cn("[&>a]:text-xs [&>a]:no-underline", className)}
      {...props}
    />
  ),
  pre: ({ className, ...props }: { className?: string }) => (
    <pre
      className={cn(
        "max-w-full overflow-x-auto rounded-lg bg-black text-white",
        className,
      )}
      {...props}
    />
  ),
  code: ({
    className,
    children,
    ...props
  }: {
    className?: string;
    children: React.ReactNode;
  }) => {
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
  },
};

const MarkdownTextImpl: FC<MarkdownTextProps> = ({
  children,
  className,
  citationTargets = [],
  suppressLinksAndImages = false,
  selectedCitationId,
  onCitationClick,
}) => {
  const citationTargetById = useMemo(
    () =>
      new Map(citationTargets.map((target) => [target.id, target] as const)),
    [citationTargets],
  );
  const components = useMemo(
    () => ({
      ...defaultComponents,
      a: ({
        className,
        href,
        children: linkChildren,
        ...props
      }: {
        className?: string;
        href?: string;
        children?: React.ReactNode;
      }) => {
        if (suppressLinksAndImages) {
          return <span className={className}>{linkChildren}</span>;
        }
        const citationId = decodeCitationHref(href);
        const target = citationId
          ? citationTargetById.get(citationId)
          : undefined;
        if (target) {
          const selected = selectedCitationId === target.id;
          return (
            <button
              type="button"
              className={cn(
                "mx-0.5 inline-flex h-5 min-w-5 items-center justify-center rounded border px-1 text-[11px] font-semibold leading-none align-baseline transition-colors",
                selected
                  ? "border-amber-600 bg-amber-500 text-white"
                  : "border-amber-300 bg-amber-50 text-amber-900 hover:bg-amber-100",
                className,
              )}
              title={target.snippet ?? target.label}
              onClick={() => onCitationClick?.(target)}
            >
              {linkChildren}
            </button>
          );
        }
        return defaultComponents.a({
          className,
          href,
          children: linkChildren,
          ...props,
        });
      },
      ...(suppressLinksAndImages
        ? {
            img: ({ alt }: { alt?: string }) =>
              alt ? <span>{alt}</span> : null,
          }
        : {}),
    }),
    [
      citationTargetById,
      onCitationClick,
      selectedCitationId,
      suppressLinksAndImages,
    ],
  );

  return (
    <div className={cn("markdown-content min-w-0 max-w-full", className)}>
      <ReactMarkdown
        remarkPlugins={[remarkGfm, remarkMath]}
        rehypePlugins={[rehypeKatex]}
        components={components}
        urlTransform={citationUrlTransform}
      >
        {children}
      </ReactMarkdown>
    </div>
  );
};

export const MarkdownText = memo(MarkdownTextImpl);

export function SyntaxHighlighter({
  children,
  className,
  language,
}: {
  children: string;
  className?: string;
  language: string;
}) {
  return (
    <code
      className={className}
      data-language={language}
      data-syntax-highlighter="loaded"
    >
      {children}
    </code>
  );
}

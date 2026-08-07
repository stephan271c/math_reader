# Chat Thread Presentation

This directory provides the presentation layer for chat-thread content. It
renders typed human and assistant messages, rich Markdown, citations, tool-call
details, and the small interaction controls shared by those views.

Thread traversal, scrolling, edit/retry admission, and run-state orchestration
belong to `../messages/message-list.tsx`. Message persistence and streaming
belong to `../runtime`, citation projection belongs to `../citations`, and PDF
navigation and highlights belong to the PDF viewer subsystem.

## Structure

- `messages/`: role-specific human and assistant renderers, tool-call
  presentation, action bars, and loading/error states. Its README documents
  the message-level contracts in more detail.
- `markdown-text.tsx`: the public Markdown component. It lazy-loads the full
  renderer and shows readable plain text while that bundle is pending.
- `markdown-text-impl.tsx`: GFM, math/KaTeX, citation-aware links, semantic
  element styling, fenced-code presentation, and restricted rendering for PDF
  selection previews.
- `syntax-highlighter.tsx`: the lazily loaded Prism highlighter and the small
  set of registered language grammars.
- `markdown-styles.css`: overflow and layout rules for rich content such as
  tables, code blocks, quotes, links, and display math.
- `tooltip-icon-button.tsx` and `use-copy-feedback.ts`: shared accessible icon
  controls and clipboard feedback lifecycle used by thread actions.

Tests are colocated with the rendering and interaction modules. They cover
citation links, restricted Markdown, lazy highlighting, clipboard races, and
the role-specific message contracts.

## How it works

1. `MessageList` reads typed messages from the assistant runtime and delegates
   each role to `HumanMessage` or `AssistantMessage`.
2. Message renderers preserve part order and pass text to `MarkdownText`.
   Assistant parts may also become citation controls or expandable tool panels.
3. `MarkdownText` immediately provides a plain-text Suspense fallback, then
   loads the GFM/math renderer. Fenced code loads Prism separately so basic
   thread content does not depend on syntax highlighting being ready.
4. Known `citation:` links become buttons and report their normalized target to
   the caller; regular links remain links. The assistant renderer coordinates
   the resulting highlight request with the PDF viewer.
5. The parent message list supplies allowed edit, retry, regenerate, and fork
   actions and renders the single thread-level running indicator.

## Usage

Use `AssistantMessage` and `HumanMessage` through
`../messages/message-list.tsx`, which provides the assistant-ui primitives,
runtime state, project documents, and action admission they require. These
renderers also expect the PDF viewer highlight context when citation or
tool-result highlighting is available.

Use `MarkdownText` directly for trusted application Markdown that should share
the chat presentation, including pending or persisted selection previews. Pass
`suppressLinksAndImages` for those preview surfaces so submitted content cannot
create navigable links or embedded images. Pass normalized `CitationTarget`s
and a click callback when rendering citation-annotated Markdown.

There is no barrel export. Import the narrow component or hook that owns the
needed behavior; `markdown-text-impl.tsx` and the syntax highlighter are lazy
implementation details rather than preferred entry points.

## Key invariants

- Message actions are capabilities granted by the parent runtime. Presentation
  components do not decide whether a thread mutation is safe to start.
- Message parts render in wire order, and a running assistant message with no
  visible content yields no bubble so the parent can own the sole activity UI.
- Citation identity comes from normalized target IDs. Unknown or malformed
  `citation:` destinations degrade to ordinary links rather than guessing a
  target.
- Restricted Markdown preserves readable link text and image alt text while
  removing navigation and image elements.
- Clipboard feedback ignores stale completions, clears replacement timers, and
  does not update state after unmount.
- Rich content must remain within the thread width; tables, display math, and
  fenced code scroll horizontally instead of expanding the conversation.

# Thread Message Renderers

This directory renders individual human and assistant messages inside the chat
thread. It translates typed `PdfChatMessage` content into the message bubbles,
actions, tool-call details, citations, selection summaries, errors, and activity
indicators seen by the user.

Thread traversal, edit/retry admission, scrolling, and run-state orchestration
belong to `sections/chat/messages/message-list.tsx`. Message persistence and
stream assembly belong to the chat runtime, while citation projection and PDF
highlight state remain in their respective `citations` and `pdf-viewer`
subsystems.

## Structure

- `ai.tsx`: assistant-message entry points. Renders text and optional reasoning,
  delegates tool parts, projects citation controls, exposes copy/fork/regenerate
  actions, and provides error and loading fallbacks.
- `human.tsx`: human-message entry point. Renders submitted text, immutable
  summaries of attached PDF selections, and the retry/edit controls supplied by
  the parent runtime.
- `tool-calls.tsx`: compact status presentation for AI SDK tool parts, including
  pending summaries, successful/failed states, typed source previews/read
  results, and optional source highlight actions. Raw inputs and outputs are not
  rendered.
- `tool-presentation.ts`: correlates `tool-read_file` with its project-PDF or
  external-source result data. Result kind selects PDF geometry/navigation or
  source cards; a pending reader uses the generic `Reading source` label.
- `saved-artifact-result.tsx`: renders a committed artifact receipt as an action
  outside the activity disclosure. Opening uses the retained project/artifact
  identity to display the current saved content.
- `*.test.tsx`: rendering and interaction coverage, especially for streaming
  citations, stale asynchronous highlight requests, malformed source data, and
  repeated selections.
- `*.type-test.ts`: compile-time checks that the role-specific renderers accept
  only their corresponding chat-message variants.

The primary integration points are `AssistantMessage` and `HumanMessage`.
`AssistantMessageErrorFallback` handles message conversion/rendering failures,
while `AssistantMessageLoading` supports the thread-level loading/reconnect
status. `AssistantMessageContent` and `ToolResult` are lower-level presentation
pieces used by the assistant renderer and focused tests.

## How it works

1. `MessageList` reads the current external-store message from
   `@assistant-ui/react`, narrows it by role, and passes the typed message and
   allowed actions into the matching renderer.
2. Human messages flatten their text parts and render any persisted selections
   as collapsible, non-editable cards.
3. Assistant messages group reasoning and AI SDK tool parts into an activity
   disclosure that is open while streaming and closed after settlement. Each
   reasoning part is independently expandable, while final text becomes
   `MarkdownText` outside the activity block.
4. The citation subsystem derives annotated markdown, source buttons, and PDF
   highlight targets. A citation click optionally hydrates the target and then
   asks the PDF-viewer highlight context to focus it.
5. The parent message list renders the single thread-level loading or
   reconnecting indicator after the messages.

## Usage

Render these components under an `AssistantRuntimeProvider` and the
`@assistant-ui/react` message primitives used by `MessageList`. A
`PdfViewerHighlightContext` must also be available for assistant citations and
tool-result highlight actions.

Callers should pass actions only when the runtime permits them. In particular,
the parent decides whether retry, regenerate, edit, or fork is currently
admissible; these renderers present those capabilities but do not own thread
mutation or concurrency control.

History carries an optional `checkpoint_actions` capability. Omission retains
normal owned-turn actions; `none` keeps inherited messages readable while hiding
edit, retry, regeneration, and fork controls. `fork` marks the inherited seed
answer: it can start another fork but cannot regenerate its inherited turn.
New turns after that boundary retain normal actions. These capabilities do not
affect copy, citations, or attachment summaries.

Assistant rendering depends on typed message parts from `lib/chat/types`,
`MarkdownText`, citation projection/hydration, and the PDF viewer's highlight
API. Human rendering additionally uses project document metadata to resolve
selection titles.

## Key invariants

- Human and assistant renderers stay role-specific; the type tests protect this
  boundary.
- A running assistant message with no renderable content returns no bubble. The
  thread renderer owns the sole activity indicator, avoiding duplicate loading
  UI for partial responses.
- Citation annotation is conservative while a response streams: explicit
  sources remain available, while the settled projection supplies complete
  inline annotation.
- PDF highlight focus is reserved before asynchronous citation hydration. An
  older request must not steal focus after a newer citation click.
- Reasoning and tool-call visibility are presentation options. Tool execution,
  parsing, and authorization are not handled here.
- Read cards display one-based source lines: `requested_start_line` determines
  the requested range, while `start_line` and `end_line` describe the actual
  returned range. No coordinate conversion is needed for these line labels.
- Sent selection cards reflect persisted message metadata and do not reuse the
  composer's mutable selection state.

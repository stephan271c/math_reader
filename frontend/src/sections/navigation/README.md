# Workspace Navigation

This directory implements the reader workspace's left navigation surface. It
projects workspace state as either the project browser or a selected project's
thread/document pane, and owns the user-facing controls for creating, renaming,
and deleting projects and threads, opening documents, importing documents, and
editing application settings.

Route selection and navigation policy belong to `sections/workspace`; backend
request and shared query primitives belong to `hooks` and `lib`; PDF rendering,
viewer identity, and upload lifecycle belong to `sections/pdf-viewer`. This
directory connects those systems to navigation UI without replacing them.

## Structure

- `navigation-sidebar.tsx` is the feature entry point. It selects the project
  browser or selected-project pane from the workspace navigation presentation
  and owns the controlled search dialogs. The project browser searches chats;
  the selected-project header follows its displayed Chats or Documents section.
- `chat-search-dialog.tsx` renders the bounded command-style search surface.
  Project-browser invocation is global, while selected-project invocation sends
  that project ID and identifies the scope in the input placeholder.
- `document-search-dialog.tsx` independently searches project document titles,
  filenames/identifiers, and first-chunk concepts with bounded cursor pages.
  Results use the existing viewer open/activate flow, including documents outside
  the ordinary loaded list pages. Search state does not change that list's cursor.
- `ProjectFolderSidebar.tsx`, `ProjectFolderRow.tsx`, and
  `ProjectFolderThreadList.tsx` render the project tree, inline project actions,
  and bounded thread previews.
- `SelectedProjectNavigationPane.tsx`, `ProjectThreadHistory.tsx`, and
  `thread-list.tsx` provide the selected project's Chats/Documents switcher,
  paginated history, and thread rename/delete controls.
- `ProjectDocumentsContent.tsx` and the document-list modules combine backend
  documents, pending arXiv imports, and viewer-local uploads into one actionable
  list. Upload and processing-retry modules adapt user actions to their owning
  API and PDF-viewer layers.
- The project-management hooks and controls coordinate inline drafts, dialogs,
  mutations, and navigation completion. `hooks/` contains the corresponding
  thread rename/delete controllers.
- `settings-dialog.tsx` composes language-model settings backed by the browser
  settings store with OCR settings backed by the current API.
- Co-located tests cover navigation behavior, accessibility, scoped mutations,
  cache reconciliation, settings, and document-list contracts.

## How it works

```text
workspace scope + navigation presentation
                 |
                 v
       NavigationSidebar
          /           \
 project tree     selected project
                       |
                chats or documents
                       |
       workspace commands + query/viewer mutations
```

Components read project, route, and thread identity from `useWorkspaceScope`.
Selection commands go through `useWorkspaceNavigation`, which owns route and
presentation transitions. Server-state hooks supply project-scoped lists;
mutations update or invalidate the same TanStack Query caches and report
user-visible failures through toasts.

The document pane additionally combines PDF-viewer contexts with backend
document state. It opens or activates viewer documents, displays local upload
rows until they are represented by backend records, and derives valid retry
actions from each processing state.

## Usage

`NavigationSidebar` is the supported application-level entry point and is
mounted by `ReaderWorkspace`. Pass an `onCollapse` callback and render it inside
the workspace provider stack, including workspace scope/navigation, project
actions, TanStack Query, chat runtime, and PDF-viewer providers. Consumers
should issue navigation through the workspace command hook rather than importing
pane internals or manipulating route parameters directly.

Chat search is intentionally a modal navigation action, not a persistent sidebar
filter or a route. Empty input requests backend-provided recent chats; nonempty
input is briefly debounced and sent verbatim. The backend owns filtering, ranking,
deduplication, and recent ordering, so the modal renders the returned order and
does not search paginated thread-list caches. Search request state is isolated
from those caches, and selecting a result calls `selectProjectThread` with its
project and thread IDs.

The dialog autofocuses its search field, traps focus through the shared Radix
dialog primitive, and restores focus to the invoking header button when closed.
Arrow Up and Arrow Down move the active result, Enter opens it, and Escape closes
the dialog. Global rows show their project name; project-scoped rows omit that
redundant label. Async completions are fenced by open state, scope, and query so an
older request cannot replace current results.

Document search applies the same debounce, cancellation, keyboard selection,
and focus restoration patterns, with **Load more results** for its own pages.
Query and project changes reset results and continuation. Selecting an unloaded
result adds a hydration-only summary to the project cache before opening it, so
workspace capture and persistence retain its backend identity.

Metadata status polling patches titles and extraction state in place across
loaded document pages. Metadata recovery runs in the background on document-worker
startup; it has no user-facing retry action. Statement/OCR/indexing actions remain
available independently.
The open-document navigation above the PDF viewer reads those same titles;
enrichment never reopens PDFs or changes the selected document or page.

Most other exports are feature-internal composition seams or focused contracts
for tests. There is intentionally no barrel export for the directory.

## Key invariants

- The workspace navigation presentation is authoritative for which pane and tab
  are visible. Folder expansion lives above the project-keyed reader so selecting
  a project does not discard its expansion. Drafts, dialogs, and pagination
  visibility remain local to their components.
- Clicking an inactive project folder selects it and expands its chats without
  leaving the Projects pane. Clicking the active folder toggles expansion without
  clearing its current chat. The chat header starts drafts in the active project.
- Every query and mutation is scoped by its backend resource identity, including
  project ID where applicable. Async rename/delete handlers guard against
  applying a completion to a newer visible project or thread scope.
- Thread deletion must reconcile list/detail caches and detach the chat reader;
  deleting the active thread must also clear it through workspace navigation.
- Backend document IDs and viewer document IDs are distinct identities. A
  viewer document is shown as local only until it maps to a backend document in
  the project list, and every open viewer ID must have a viewer snapshot.
- Project-folder previews and full selected-project history use separate
  pagination profiles; preview expansion must not redefine full-history
  loading behavior.
- Main chat and document lists show 50 items initially and use the shared
  `InfiniteScrollArea` to append 20 near the bottom of their own scroll viewport.
  Loading pauses after a pagination error until the user retries. Folder chat
  previews still show 5 initially and expand by 10 through **Show more**.

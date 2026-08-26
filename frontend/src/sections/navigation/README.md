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
  browser or selected-project pane from the workspace navigation presentation.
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

Most other exports are feature-internal composition seams or focused contracts
for tests. There is intentionally no barrel export for the directory.

## Key invariants

- The workspace navigation presentation is authoritative for which pane and tab
  are visible; local components keep only ephemeral UI state such as expanded
  folders, drafts, dialogs, and pagination visibility.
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

# Reader Workspace

This directory owns the application-level reader workspace: the three-column
shell, the shared project/thread/document scope derived from the route, and the
commands that move that scope safely. It is the integration boundary between
the navigation sidebar, PDF viewer, and chat panel.

The feature sections rendered inside the columns own their own UI and business
logic. Route parsing lives in `hooks/use-workspace-route-state`, server queries
and API clients live in `hooks` and `lib`, and the page-level provider stack is
assembled by `views/WorkspacePage`.

## Structure

- `reader-workspace.tsx` is the visual entry point. It composes the navigation,
  dynamically loaded PDF center, chat panel, and workspace overlay portal.
- `open-document-tabs.tsx` keeps PDF and Markdown artifact tabs above the shared
  viewer area. `workspace-artifact-context.tsx` tracks opened notes and the
  selected note for the current project. Switching to a PDF or following a
  citation keeps note tabs open; both viewers stay mounted to preserve reading
  positions. Closing a note removes its tab, and switching projects clears the
  project's open note tabs.
- `reader-workspace-shell.tsx` renders the three columns and their accessible
  resize handles while remaining independent of route and server state.
- `use-resizable-workspace-layout.ts` owns interactive resizing, collapse state,
  fullscreen behavior, persistence, and viewport-change handling.
  `workspace-layout-model.ts` contains the pure sizing and clamping rules.
- `workspace-scope.tsx` projects route state, active-project resolution, project
  documents, and selected-thread queries into the shared `WorkspaceScope`.
- `workspace-navigation.tsx` exposes route-changing commands and the local
  navigation-pane presentation. It also reconciles invalid project/thread
  selections when authoritative data arrives.
- `workspace-navigation-coordinator.ts` implements the command policy and
  guards asynchronous completions against stale user intent. The route adapter
  applies its decisions through the route-state updater.
- Co-located tests exercise layout constraints, shell interaction, route
  commits, navigation races, scope projection, and PDF workspace synchronization.

## How it works

```text
URL route + server queries
          |
          v
 WorkspaceScopeProvider
          |
          v
 WorkspaceNavigationProvider ----> guarded URL transitions
          |
          v
 navigation | PDF viewer | chat
          |
          v
 ReaderWorkspace three-column shell
```

`WorkspaceScopeProvider` canonicalizes the selected thread ID and distinguishes
route identity from loaded, authoritative data. Consumers can therefore tell
whether a thread workspace or project document list is ready instead of
treating an empty result as successfully loaded.

Navigation consumers issue semantic commands such as selecting a project,
starting a thread, or synchronizing document IDs. The coordinator captures the
visible scope and current intent, then commits through the route adapter only
if both are still current. Presentation-only commands switch the sidebar pane
without redefining the URL as the source of project and thread identity.

The shell derives CSS grid columns from the layout model. Pointer movement
updates CSS variables on animation frames; the final widths are committed to
React state and browser storage when resizing ends. Keyboard resizing follows
the same clamping rules.

## Usage

`views/WorkspacePage/WorkspaceRuntime.tsx` is the supported application
composition: mount `WorkspaceScopeProvider` outside
`WorkspaceNavigationProvider`, then place the chat, selection, project-action,
and PDF-viewer providers above `ReaderWorkspace`.

Feature code should read identity and loading state through `useWorkspaceScope`
and request navigation through `useWorkspaceNavigation`. The navigation UI may
also use `useWorkspaceNavigationPresentation`. Consumers should not manipulate
workspace query parameters directly or call the coordinator internals.

`ReaderWorkspaceContent` and `ReaderWorkspaceShell` are useful composition seams
for focused tests or alternate center content; `ReaderWorkspace` is the normal
reader entry point. There is no directory barrel export.

## Key invariants

- Scope and navigation hooks must be rendered under their matching providers,
  with the navigation provider nested inside the scope provider.
- The route is authoritative for visible project, thread, and document IDs.
  Query results become authoritative only for the matching resource identity
  within the configured backend.
- A selected thread contributes saved workspace state only after it has loaded
  and its `project_id` matches the active project.
- Async navigation captures are issuer-, intent-, and visible-scope specific.
  Stale completions must not overwrite a newer route.
- Project-document retries are scoped to the project that failed; a retry
  captured for an older project scope is rejected.
- Panel widths always preserve the minimum center width and panel bounds.
  Collapsing the left panel changes its rendered column width without discarding
  the stored expanded width.

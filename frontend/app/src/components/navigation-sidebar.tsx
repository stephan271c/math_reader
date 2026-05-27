"use client";

import { type FormEvent, useEffect, useMemo, useRef, useState } from "react";
import { useQueryState } from "nuqs";
import {
  ArrowLeft,
  Check,
  CheckCircle2,
  ChevronDown,
  ExternalLink,
  FolderOpen,
  Loader2,
  MessageSquareText,
  Plus,
  RefreshCw,
  SquarePen,
  Trash2,
  X,
} from "lucide-react";
import { toast } from "sonner";

import { Button } from "@/components/ui/button";
import { DocumentUpload } from "@/components/document-upload";
import { Input } from "@/components/ui/input";
import { Skeleton } from "@/components/ui/skeleton";
import {
  Dialog,
  DialogClose,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import { useProject } from "@/providers/Project";
import { useThreads } from "@/providers/Thread";
import { usePdfViewer } from "@/providers/PdfViewer";
import { resumeDocumentStatements, retryDocumentOcr } from "@/lib/backend-api";
import { deleteProjectChatThreadForApi } from "@/lib/chat-api";
import {
  documentStatusLabel,
  documentStatusLabelForDocument,
  isDocumentRetryableFailure,
} from "@/lib/document-status";
import { useExtractionSettings } from "@/hooks/use-extraction-settings";
import { threadPreview } from "@/lib/thread-preview";
import { cn } from "@/lib/utils";

import { SettingsDialog } from "@/components/settings-dialog";

type SidebarMode = "threads" | "projects";

export function NavigationSidebar(props: { onNavigate?: () => void }) {
  const [mode, setMode] = useState<SidebarMode>("threads");
  const [creatingProject, setCreatingProject] = useState(false);
  const [projectName, setProjectName] = useState("");
  const [projectSaving, setProjectSaving] = useState(false);
  const [renamingProject, setRenamingProject] = useState(false);
  const [projectRenameName, setProjectRenameName] = useState("");
  const [projectRenameSaving, setProjectRenameSaving] = useState(false);
  const [retryingOcrIds, setRetryingOcrIds] = useState<Set<string>>(
    () => new Set(),
  );
  const projectNameInputRef = useRef<HTMLInputElement>(null);
  const projectRenameInputRef = useRef<HTMLInputElement>(null);
  const ignoreProjectRenameBlurRef = useRef(false);
  const [threadId, setThreadId] = useQueryState("threadId");
  const [threadPendingDelete, setThreadPendingDelete] = useState<{
    id: string;
    preview: string;
  } | null>(null);
  const [deletingThreadId, setDeletingThreadId] = useState<string | null>(null);
  const {
    apiUrl,
    projectId,
    setProjectId,
    createProject,
    renameProject,
    projects,
    projectDocuments,
    loading,
    refreshProjectDocuments,
  } = useProject();
  const { getThreads, threads, setThreads, threadsLoading, setThreadsLoading } =
    useThreads();
  const {
    viewerState,
    openDocument,
    openLocalDocument,
    retryUpload,
    activateDocument,
    closeDocument,
    isReady,
    resolveDocumentId,
    removeChatAnchorsForThread,
  } = usePdfViewer();
  const extractionSettings = useExtractionSettings();

  useEffect(() => {
    let cancelled = false;
    setThreadsLoading(true);
    getThreads()
      .then((items) => {
        if (!cancelled) {
          setThreads(items);
        }
      })
      .catch(console.error)
      .finally(() => {
        if (!cancelled) {
          setThreadsLoading(false);
        }
      });

    return () => {
      cancelled = true;
    };
  }, [getThreads, setThreads, setThreadsLoading]);

  const threadItems = useMemo(
    () =>
      threads.map((thread) => ({
        id: thread.id,
        preview: threadPreview(thread),
      })),
    [threads],
  );
  const activeProject = useMemo(
    () => projects.find((project) => project.id === projectId) ?? null,
    [projectId, projects],
  );

  const showProjectCreateForm =
    creatingProject || (!loading && projects.length === 0);
  const projectControlId =
    showProjectCreateForm || renamingProject ? "projectName" : "projectTitle";

  useEffect(() => {
    if (!showProjectCreateForm) return;
    projectNameInputRef.current?.focus();
  }, [showProjectCreateForm]);

  useEffect(() => {
    if (!renamingProject) return;
    if (!activeProject) {
      setRenamingProject(false);
      setProjectRenameName("");
      return;
    }
    ignoreProjectRenameBlurRef.current = false;
    setProjectRenameName(activeProject.name);
    window.requestAnimationFrame(() => {
      projectRenameInputRef.current?.focus();
      projectRenameInputRef.current?.select();
    });
  }, [activeProject, renamingProject]);

  const handleCreateProject = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    const name = projectName.trim();
    if (!name || projectSaving) return;

    setProjectSaving(true);
    try {
      await createProject(name);
      setProjectName("");
      setCreatingProject(false);
    } catch (error) {
      const message =
        error instanceof Error ? error.message : "Project creation failed.";
      toast.error("Could not create project", {
        description: message,
      });
    } finally {
      setProjectSaving(false);
    }
  };

  const cancelProjectRename = () => {
    setProjectRenameName("");
    setRenamingProject(false);
  };

  const saveProjectRename = async () => {
    const name = projectRenameName.trim();
    if (
      !activeProject ||
      !name ||
      name === activeProject.name ||
      projectRenameSaving
    ) {
      if (!name || name === activeProject?.name) {
        cancelProjectRename();
      }
      return;
    }

    setProjectRenameSaving(true);
    try {
      await renameProject(activeProject.id, name);
      ignoreProjectRenameBlurRef.current = true;
      setRenamingProject(false);
      setProjectRenameName("");
    } catch (error) {
      const message =
        error instanceof Error ? error.message : "Project rename failed.";
      toast.error("Could not rename project", {
        description: message,
      });
    } finally {
      setProjectRenameSaving(false);
    }
  };

  const handleRenameProject = (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    void saveProjectRename();
  };

  const startProjectRename = () => {
    if (!activeProject || loading) return;
    ignoreProjectRenameBlurRef.current = false;
    setProjectRenameName(activeProject.name);
    setRenamingProject(true);
  };

  const handleRetryProcessing = async (
    document: { id: string; status: string },
    options?: { forceRefresh?: boolean },
  ) => {
    const documentId = document.id;
    if (retryingOcrIds.has(documentId)) return;
    const forceRefresh = options?.forceRefresh === true;

    setRetryingOcrIds((current) => new Set(current).add(documentId));
    try {
      if (document.status === "statement_failed") {
        await resumeDocumentStatements(apiUrl, documentId, extractionSettings, {
          forceRefresh,
        });
      } else {
        await retryDocumentOcr(apiUrl, documentId, extractionSettings);
      }
      refreshProjectDocuments(projectId);
      toast.success(
        document.status === "statement_failed" && forceRefresh
          ? "Statement extraction restarted"
          : document.status === "statement_failed"
            ? "Statement extraction queued"
            : "OCR queued",
        {
          description:
            document.status === "statement_failed" && forceRefresh
              ? "Cached extraction parts were cleared and the document has been queued again."
              : document.status === "statement_failed"
                ? "The document has been queued to resume statement extraction."
                : "The document has been queued for OCR processing.",
        },
      );
    } catch (error) {
      const message =
        error instanceof Error
          ? error.message
          : document.status === "statement_failed" && forceRefresh
            ? "Statement extraction restart failed."
            : document.status === "statement_failed"
              ? "Statement extraction resume failed."
              : "OCR retry failed.";
      toast.error(
        document.status === "statement_failed" && forceRefresh
          ? "Restart extraction failed"
          : document.status === "statement_failed"
            ? "Resume extraction failed"
            : "OCR retry failed",
        {
          description: message,
        },
      );
    } finally {
      setRetryingOcrIds((current) => {
        const next = new Set(current);
        next.delete(documentId);
        return next;
      });
    }
  };

  const handleDeleteThread = async () => {
    if (!threadPendingDelete || deletingThreadId) return;
    const target = threadPendingDelete;

    setDeletingThreadId(target.id);
    try {
      await deleteProjectChatThreadForApi(apiUrl, projectId, target.id);
      setThreads((current) =>
        current.filter((thread) => thread.id !== target.id),
      );
      removeChatAnchorsForThread(target.id);
      if (threadId === target.id) {
        await setThreadId(null);
      }
      setThreadPendingDelete(null);
      toast.success("Thread deleted", {
        description: "The thread and its messages were removed.",
      });
    } catch (error) {
      const message =
        error instanceof Error ? error.message : "Thread deletion failed.";
      toast.error("Could not delete thread", {
        description: message,
      });
      getThreads().then(setThreads).catch(console.error);
    } finally {
      setDeletingThreadId(null);
    }
  };

  return (
    <div className="flex h-full min-h-0 w-full flex-col bg-white/90">
      {mode === "threads" ? (
        <>
          <div className="border-b border-slate-200 px-3 py-4 pr-12">
            <div className="flex items-center justify-between gap-2">
              <div className="min-w-0">
                <p className="truncate text-sm font-semibold uppercase tracking-wider text-slate-500">
                  History
                </p>
                <h2 className="truncate text-xl font-semibold text-slate-900">
                  Threads
                </h2>
              </div>
              <div className="flex shrink-0 items-center gap-1">
                <SettingsDialog />
                <Button
                  variant="ghost"
                  size="icon"
                  title="New Thread"
                  onClick={() => setThreadId(null)}
                >
                  <SquarePen className="size-4" />
                </Button>
                <Button
                  variant="outline"
                  size="sm"
                  onClick={() => setMode("projects")}
                >
                  <FolderOpen className="size-4" />
                  Projects
                </Button>
              </div>
            </div>
          </div>

          <div className="min-h-0 flex-1 overflow-y-auto px-3 py-3">
            <div className="flex flex-col gap-2">
              {threadsLoading &&
                Array.from({ length: 10 }).map((_, index) => (
                  <Skeleton key={index} className="h-16 w-full rounded-2xl" />
                ))}

              {!threadsLoading && threadItems.length === 0 && (
                <div className="rounded-2xl border border-dashed border-slate-300 bg-slate-50 px-4 py-5 text-sm text-slate-600">
                  No threads yet for this project.
                </div>
              )}

              {threadItems.map((thread) => (
                <div
                  key={thread.id}
                  className={cn(
                    "flex items-start gap-2 rounded-2xl border px-4 py-3 text-left transition-colors",
                    thread.id === threadId
                      ? "border-[#2F6868] bg-[#2F6868]/8"
                      : "border-slate-200 bg-white hover:border-slate-300 hover:bg-slate-50",
                  )}
                >
                  <button
                    type="button"
                    onClick={() => {
                      setThreadId(thread.id);
                      props.onNavigate?.();
                    }}
                    className="flex min-w-0 flex-1 items-start gap-3 text-left"
                  >
                    <div className="mt-0.5 rounded-xl bg-slate-100 p-2 text-slate-600">
                      <MessageSquareText className="size-4" />
                    </div>
                    <div className="min-w-0">
                      <p className="line-clamp-2 text-sm font-medium text-slate-900">
                        {thread.preview}
                      </p>
                      <p className="mt-1 text-xs text-slate-500">
                        Thread {thread.id.slice(0, 8)}
                      </p>
                    </div>
                  </button>
                  <Button
                    type="button"
                    variant="ghost"
                    size="icon"
                    className="mt-0.5 size-8 shrink-0 text-slate-400 hover:bg-red-50 hover:text-red-600"
                    title="Delete thread"
                    aria-label={`Delete thread ${thread.preview}`}
                    disabled={deletingThreadId === thread.id}
                    onClick={() => setThreadPendingDelete(thread)}
                  >
                    {deletingThreadId === thread.id ? (
                      <Loader2 className="size-4 animate-spin" />
                    ) : (
                      <Trash2 className="size-4" />
                    )}
                  </Button>
                </div>
              ))}
            </div>
          </div>
        </>
      ) : (
        <>
          <div className="border-b border-slate-200 px-4 py-4 pr-12">
            <div className="flex items-center justify-between gap-3">
              <div className="flex items-center gap-2">
                <Button
                  variant="ghost"
                  size="icon"
                  onClick={() => setMode("threads")}
                >
                  <ArrowLeft className="size-4" />
                </Button>
                <div>
                  <p className="text-sm font-semibold uppercase tracking-[0.24em] text-slate-500">
                    Project Scope
                  </p>
                  <h2 className="text-xl font-semibold text-slate-900">
                    Documents
                  </h2>
                </div>
              </div>
            </div>
          </div>

          <div className="min-h-0 flex-1 overflow-y-auto px-4 py-4">
            <div className="rounded-2xl border border-slate-200 bg-slate-50 p-4">
              <label
                htmlFor={projectControlId}
                className="text-xs font-semibold uppercase tracking-[0.2em] text-slate-500"
              >
                Current Project
              </label>
              {showProjectCreateForm ? (
                <form
                  className="mt-2 flex items-center gap-2"
                  onSubmit={handleCreateProject}
                >
                  <Input
                    id="projectName"
                    ref={projectNameInputRef}
                    value={projectName}
                    maxLength={255}
                    placeholder="Project name"
                    disabled={projectSaving}
                    onChange={(event) => setProjectName(event.target.value)}
                    onKeyDown={(event) => {
                      if (event.key !== "Escape" || projects.length === 0) {
                        return;
                      }
                      event.preventDefault();
                      setProjectName("");
                      setCreatingProject(false);
                    }}
                    className="h-11 rounded-xl bg-white"
                  />
                  <Button
                    type="submit"
                    size="icon"
                    className="h-11 w-11 shrink-0 bg-[#2F6868] text-white hover:bg-[#2F6868]/90"
                    disabled={!projectName.trim() || projectSaving}
                    title="Create project"
                  >
                    {projectSaving ? (
                      <Loader2 className="size-4 animate-spin" />
                    ) : (
                      <Check className="size-4" />
                    )}
                  </Button>
                  {projects.length > 0 && (
                    <Button
                      type="button"
                      variant="ghost"
                      size="icon"
                      className="h-11 w-11 shrink-0"
                      disabled={projectSaving}
                      onClick={() => {
                        setProjectName("");
                        setCreatingProject(false);
                      }}
                      title="Cancel"
                    >
                      <X className="size-4" />
                    </Button>
                  )}
                </form>
              ) : renamingProject ? (
                <form className="relative mt-2" onSubmit={handleRenameProject}>
                  <Input
                    id="projectName"
                    ref={projectRenameInputRef}
                    value={projectRenameName}
                    maxLength={255}
                    placeholder="Project name"
                    disabled={projectRenameSaving}
                    onChange={(event) =>
                      setProjectRenameName(event.target.value)
                    }
                    onKeyDown={(event) => {
                      if (event.key !== "Escape") {
                        return;
                      }
                      event.preventDefault();
                      ignoreProjectRenameBlurRef.current = true;
                      cancelProjectRename();
                    }}
                    onBlur={() => {
                      if (ignoreProjectRenameBlurRef.current) {
                        ignoreProjectRenameBlurRef.current = false;
                        return;
                      }
                      void saveProjectRename();
                    }}
                    className="h-11 rounded-xl bg-white pr-10"
                  />
                  {projectRenameSaving && (
                    <Loader2 className="pointer-events-none absolute right-3 top-1/2 size-4 -translate-y-1/2 animate-spin text-slate-500" />
                  )}
                </form>
              ) : (
                <div className="mt-2 flex items-center gap-2">
                  <div
                    className={cn(
                      "flex h-11 min-w-0 flex-1 overflow-hidden rounded-xl border border-slate-300 bg-white shadow-xs transition-colors",
                      loading
                        ? "opacity-50"
                        : "hover:border-slate-400 has-[button:focus-visible]:border-ring has-[button:focus-visible]:ring-ring/50 has-[button:focus-visible]:ring-[3px] has-[select:focus-visible]:border-ring has-[select:focus-visible]:ring-ring/50 has-[select:focus-visible]:ring-[3px]",
                    )}
                  >
                    <button
                      id="projectTitle"
                      type="button"
                      className="flex min-w-0 flex-1 items-center px-3 text-left text-sm font-medium text-slate-900 transition-colors hover:bg-slate-50 focus-visible:outline-none disabled:pointer-events-none"
                      onClick={startProjectRename}
                      disabled={loading || !activeProject}
                      title="Rename project"
                      aria-label={
                        activeProject
                          ? `Rename project ${activeProject.name}`
                          : "Rename project"
                      }
                    >
                      <span className="truncate">
                        {activeProject?.name ?? "Select a project"}
                      </span>
                    </button>
                    <div className="relative h-full w-12 shrink-0 border-l border-slate-200">
                      <select
                        id="projectId"
                        className="peer absolute inset-0 z-10 h-full w-full cursor-pointer opacity-0 disabled:cursor-not-allowed"
                        value={projectId}
                        onChange={(event) => setProjectId(event.target.value)}
                        disabled={loading}
                        aria-label="Switch project"
                      >
                        {projects.map((project) => (
                          <option key={project.id} value={project.id}>
                            {project.name}
                          </option>
                        ))}
                      </select>
                      <div
                        aria-hidden="true"
                        className="flex h-full w-full items-center justify-center text-slate-700 transition-colors peer-hover:bg-slate-50"
                      >
                        <ChevronDown className="size-4" />
                      </div>
                    </div>
                  </div>
                  <Button
                    type="button"
                    variant="outline"
                    size="icon"
                    className="h-11 w-11 shrink-0 rounded-xl bg-white"
                    onClick={() => setCreatingProject(true)}
                    title="New project"
                  >
                    <Plus className="size-4" />
                  </Button>
                </div>
              )}
            </div>

            <div className="mt-4">
              <DocumentUpload
                onFileSelected={(file) => {
                  void openLocalDocument(file);
                  props.onNavigate?.();
                }}
                disabled={!isReady}
              />
            </div>

            <div className="mt-4 flex flex-col gap-3">
              {projectDocuments.length === 0 &&
                viewerState.openDocumentIds.length === 0 && (
                  <div className="rounded-2xl border border-dashed border-slate-300 bg-white px-4 py-5 text-sm text-slate-600">
                    No documents are linked to this project yet.
                  </div>
                )}

              {projectDocuments.map((document) => {
                const openDocumentViewerId = viewerState.openDocumentIds.find(
                  (id) => resolveDocumentId(id) === document.id,
                );
                const isOpen = !!openDocumentViewerId;
                const isActive =
                  viewerState.activeDocumentId === document.id ||
                  viewerState.activeDocumentId === openDocumentViewerId;
                const viewerDocument = openDocumentViewerId
                  ? viewerState.documents[openDocumentViewerId]
                  : viewerState.documents[document.id];
                const displayStatus =
                  viewerDocument?.status === "loading" ||
                  viewerDocument?.status === "error"
                    ? viewerDocument.status
                    : document.status;
                const statusLabel =
                  viewerDocument?.status === "loading" ||
                  viewerDocument?.status === "error"
                    ? documentStatusLabel(displayStatus)
                    : documentStatusLabelForDocument(document);
                const retryingOcr = retryingOcrIds.has(document.id);

                return (
                  <div
                    key={document.id}
                    className={cn(
                      "rounded-2xl border bg-white p-4 shadow-sm transition-colors",
                      isActive
                        ? "border-[#2F6868]/50 bg-[#2F6868]/6"
                        : "border-slate-200",
                    )}
                  >
                    <div className="flex items-start justify-between gap-3">
                      <div className="min-w-0">
                        <p className="truncate text-sm font-semibold text-slate-900">
                          {document.title}
                        </p>
                        <p className="mt-1 text-xs uppercase tracking-[0.16em] text-slate-500">
                          {statusLabel}
                        </p>
                        {viewerDocument?.error && (
                          <p className="mt-2 text-xs text-rose-600">
                            {viewerDocument.error}
                          </p>
                        )}
                      </div>

                      {isOpen && (
                        <button
                          type="button"
                          className="rounded-full p-1 text-slate-500 transition-colors hover:bg-slate-100 hover:text-slate-900"
                          onClick={() =>
                            void closeDocument(
                              openDocumentViewerId || document.id,
                            )
                          }
                          aria-label={`Close ${document.title}`}
                        >
                          <X className="size-4" />
                        </button>
                      )}
                    </div>

                    <div className="mt-4 flex items-center gap-2">
                      {!isOpen ? (
                        <Button
                          size="sm"
                          className="bg-[#2F6868] text-white hover:bg-[#2F6868]/90"
                          disabled={!isReady}
                          onClick={() => {
                            void openDocument(document);
                            props.onNavigate?.();
                          }}
                        >
                          <ExternalLink className="size-4" />
                          Open
                        </Button>
                      ) : isActive ? (
                        <Button size="sm" variant="secondary" disabled>
                          Active
                        </Button>
                      ) : (
                        <Button
                          size="sm"
                          variant="outline"
                          onClick={() => {
                            activateDocument(
                              openDocumentViewerId || document.id,
                            );
                            props.onNavigate?.();
                          }}
                        >
                          Activate
                        </Button>
                      )}

                      {isOpen && (
                        <p className="text-xs text-slate-500">
                          Open tabs define chat scope.
                        </p>
                      )}

                      {isDocumentRetryableFailure(document) &&
                        (document.status === "statement_failed" ? (
                          <>
                            <Button
                              size="sm"
                              variant="outline"
                              disabled={retryingOcr}
                              onClick={() =>
                                void handleRetryProcessing(document)
                              }
                            >
                              {retryingOcr ? (
                                <Loader2 className="size-4 animate-spin" />
                              ) : (
                                <RefreshCw className="size-4" />
                              )}
                              Resume extraction
                            </Button>
                            <Button
                              size="sm"
                              variant="outline"
                              disabled={retryingOcr}
                              onClick={() =>
                                void handleRetryProcessing(document, {
                                  forceRefresh: true,
                                })
                              }
                            >
                              {retryingOcr ? (
                                <Loader2 className="size-4 animate-spin" />
                              ) : (
                                <RefreshCw className="size-4" />
                              )}
                              Restart extraction
                            </Button>
                          </>
                        ) : (
                          <Button
                            size="sm"
                            variant="outline"
                            disabled={retryingOcr}
                            onClick={() => void handleRetryProcessing(document)}
                          >
                            {retryingOcr ? (
                              <Loader2 className="size-4 animate-spin" />
                            ) : (
                              <RefreshCw className="size-4" />
                            )}
                            {document.status === "failed"
                              ? "Retry OCR"
                              : "Retry processing"}
                          </Button>
                        ))}
                    </div>
                  </div>
                );
              })}

              {viewerState.openDocumentIds
                .filter(
                  (id) =>
                    !projectDocuments.some(
                      (doc) => doc.id === resolveDocumentId(id),
                    ),
                )
                .map((tempId) => {
                  const doc = viewerState.documents[tempId];
                  if (!doc) return null;
                  const isActive = viewerState.activeDocumentId === tempId;

                  return (
                    <div
                      key={tempId}
                      className={cn(
                        "rounded-2xl border bg-white p-4 shadow-sm transition-colors",
                        isActive
                          ? "border-[#2F6868]/50 bg-[#2F6868]/6"
                          : "border-slate-200",
                      )}
                    >
                      <div className="flex items-start justify-between gap-3">
                        <div className="min-w-0">
                          <div className="flex items-center gap-2">
                            <p className="truncate text-sm font-semibold text-slate-900">
                              {doc.name}
                            </p>
                            {doc.uploadStatus === "uploading" && (
                              <Loader2 className="size-3.5 animate-spin text-slate-400" />
                            )}
                            {doc.uploadStatus === "synced" && (
                              <CheckCircle2 className="size-3.5 text-emerald-500" />
                            )}
                            {doc.uploadStatus === "error" && (
                              <button
                                type="button"
                                className="rounded p-0.5 text-amber-500 transition-colors hover:bg-amber-50 hover:text-amber-600"
                                onClick={() => retryUpload(tempId)}
                                title="Retry upload"
                              >
                                <RefreshCw className="size-3.5" />
                              </button>
                            )}
                          </div>
                          <p className="mt-1 text-xs uppercase tracking-[0.16em] text-slate-500">
                            {doc.status === "loading"
                              ? "loading"
                              : doc.uploadStatus === "uploading"
                                ? "uploading…"
                                : doc.uploadStatus === "error"
                                  ? "local only"
                                  : doc.uploadStatus === "synced"
                                    ? "synced"
                                    : doc.status}
                          </p>
                        </div>
                        <button
                          type="button"
                          className="rounded-full p-1 text-slate-500 transition-colors hover:bg-slate-100 hover:text-slate-900"
                          onClick={() => void closeDocument(tempId)}
                          aria-label={`Close ${doc.name}`}
                        >
                          <X className="size-4" />
                        </button>
                      </div>

                      <div className="mt-4 flex items-center gap-2">
                        {isActive ? (
                          <Button size="sm" variant="secondary" disabled>
                            Active
                          </Button>
                        ) : (
                          <Button
                            size="sm"
                            variant="outline"
                            onClick={() => {
                              activateDocument(tempId);
                              props.onNavigate?.();
                            }}
                          >
                            Activate
                          </Button>
                        )}
                      </div>
                    </div>
                  );
                })}
            </div>
          </div>
        </>
      )}
      <Dialog
        open={threadPendingDelete !== null}
        onOpenChange={(open) => {
          if (!open && !deletingThreadId) {
            setThreadPendingDelete(null);
          }
        }}
      >
        <DialogContent>
          <DialogHeader>
            <DialogTitle>Delete thread?</DialogTitle>
            <DialogDescription>
              This will permanently delete "{threadPendingDelete?.preview}" and
              its messages.
            </DialogDescription>
          </DialogHeader>
          <DialogFooter>
            <DialogClose asChild>
              <Button variant="outline" disabled={deletingThreadId !== null}>
                Cancel
              </Button>
            </DialogClose>
            <Button
              variant="destructive"
              disabled={deletingThreadId !== null}
              onClick={handleDeleteThread}
            >
              {deletingThreadId !== null && (
                <Loader2 className="size-4 animate-spin" />
              )}
              Delete
            </Button>
          </DialogFooter>
        </DialogContent>
      </Dialog>
    </div>
  );
}

"use client";

import { useProject, useSelection } from "@/providers/Project";
import { Label } from "@/components/ui/label";
import { Button } from "@/components/ui/button";
import { formatSelectionPages, selectionDocumentTitle } from "@/lib/chat-scope";
import { usePdfViewer } from "@/providers/PdfViewer";
import { MarkdownText } from "@/components/thread/markdown-text";

export function ProjectToolbar() {
  const {
    projectId,
    setProjectId,
    selectedDocumentIds,
    setSelectedDocumentIds,
    projects,
    projectDocuments,
    loading,
  } = useProject();
  const { pendingSelection, setPendingSelection } = useSelection();
  const { clearDocumentHighlights } = usePdfViewer();
  const pendingSelectionTitle = pendingSelection
    ? selectionDocumentTitle(pendingSelection, projectDocuments)
    : null;

  return (
    <div className="border-b bg-slate-50 px-4 py-3">
      <div className="flex flex-wrap items-start gap-6">
        <div className="min-w-64">
          <Label htmlFor="projectId">Project</Label>
          <select
            id="projectId"
            className="mt-1 h-10 w-full rounded-md border border-slate-300 bg-white px-3 text-sm"
            value={projectId}
            onChange={(event) => setProjectId(event.target.value)}
            disabled={loading}
          >
            {projects.map((project) => (
              <option key={project.id} value={project.id}>
                {project.name}
              </option>
            ))}
          </select>
        </div>

        <div className="min-w-80 flex-1">
          <Label>Documents</Label>
          <div className="mt-2 flex flex-wrap gap-3">
            {projectDocuments.map((document) => {
              const checked = selectedDocumentIds.includes(document.id);
              return (
                <label
                  key={document.id}
                  className="flex items-center gap-2 rounded-md border border-slate-300 bg-white px-3 py-2 text-sm"
                >
                  <input
                    type="checkbox"
                    checked={checked}
                    onChange={(event) => {
                      if (event.target.checked) {
                        setSelectedDocumentIds([
                          ...selectedDocumentIds,
                          document.id,
                        ]);
                      } else {
                        setSelectedDocumentIds(
                          selectedDocumentIds.filter(
                            (id) => id !== document.id,
                          ),
                        );
                      }
                    }}
                  />
                  <span>{document.title}</span>
                </label>
              );
            })}
            {projectDocuments.length === 0 && (
              <p className="text-sm text-muted-foreground">
                No documents are linked to this project yet.
              </p>
            )}
          </div>
        </div>

        <div className="min-w-72">
          <Label>Pending Selection</Label>
          <div className="mt-2 rounded-md border border-dashed border-slate-300 bg-white p-3 text-sm">
            {pendingSelection ? (
              <>
                <div className="font-medium">
                  <MarkdownText
                    suppressLinksAndImages
                    className="text-sm leading-6 [&_blockquote]:my-1 [&_blockquote]:pl-3 [&_h1]:my-1 [&_h1]:text-base [&_h2]:my-1 [&_h2]:text-base [&_h3]:my-1 [&_h3]:text-base [&_h4]:my-1 [&_h4]:text-sm [&_li]:mt-0 [&_ol]:my-1 [&_ol]:ml-4 [&_p]:my-0 [&_p]:leading-6 [&_pre]:my-1 [&_table]:my-1 [&_ul]:my-1 [&_ul]:ml-4"
                  >
                    {pendingSelection.text}
                  </MarkdownText>
                </div>
                <p className="mt-1 text-muted-foreground">
                  {pendingSelectionTitle},{" "}
                  {formatSelectionPages(pendingSelection.pages)}
                </p>
                <Button
                  variant="outline"
                  size="sm"
                  className="mt-3"
                  onClick={() => {
                    clearDocumentHighlights(pendingSelection.document_id);
                    setPendingSelection(null);
                  }}
                >
                  Clear selection
                </Button>
              </>
            ) : (
              <p className="text-muted-foreground">
                Select text in the PDF viewer to stage it for your next chat
                message.
              </p>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}

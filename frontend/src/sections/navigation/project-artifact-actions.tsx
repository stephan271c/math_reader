"use client";

import { useState } from "react";
import {
  useMutation,
  useQueryClient,
  type InfiniteData,
  type QueryClient,
} from "@tanstack/react-query";
import { toast } from "sonner";

import { useLatestRef } from "@/hooks/use-latest-ref";
import {
  deleteProjectArtifact,
  updateProjectArtifact,
} from "@/lib/api-client/sdk.gen";
import type {
  ProjectArtifactPageRead,
  ProjectArtifactRead,
  ProjectArtifactSummaryRead,
} from "@/lib/api-client/types.gen";
import { backendClient } from "@/lib/api/client";
import { toApiError } from "@/lib/api/errors";
import { logApiError } from "@/lib/frontend-logger";
import { mutationKeys, queryKeys } from "@/lib/query-keys";

export type ProjectArtifactActionTarget = Pick<
  ProjectArtifactSummaryRead,
  "id" | "title"
>;

type ArtifactRenameDraft = {
  artifactId: string;
  projectId: string;
  title: string;
};

type ArtifactRenameRequest = {
  artifactId: string;
  projectId: string;
  title: string;
};

type ArtifactRemoveRequest = {
  artifact: ProjectArtifactActionTarget;
  projectId: string;
};

function normalizedArtifactTitle(title: string): string {
  return title.trim().replace(/\s+/g, " ");
}

function publishArtifactRename(
  queryClient: QueryClient,
  projectId: string,
  artifact: ProjectArtifactSummaryRead,
) {
  queryClient.setQueryData<InfiniteData<ProjectArtifactPageRead>>(
    queryKeys.projectArtifacts(projectId),
    (current) =>
      current
        ? {
            ...current,
            pages: current.pages.map((page) => ({
              ...page,
              items: page.items.map((item) =>
                item.id === artifact.id
                  ? {
                      ...item,
                      title: artifact.title,
                      updated_at: artifact.updated_at,
                    }
                  : item,
              ),
            })),
          }
        : current,
  );
  queryClient.setQueryData<ProjectArtifactRead | null>(
    queryKeys.projectArtifact(projectId, artifact.id),
    (current) => (current ? { ...current, ...artifact } : current),
  );
}

function publishArtifactRemoval(
  queryClient: QueryClient,
  projectId: string,
  artifactId: string,
) {
  queryClient.setQueryData<InfiniteData<ProjectArtifactPageRead>>(
    queryKeys.projectArtifacts(projectId),
    (current) =>
      current
        ? {
            ...current,
            pages: current.pages.map((page) => ({
              ...page,
              items: page.items.filter((item) => item.id !== artifactId),
            })),
          }
        : current,
  );
  queryClient.setQueryData(
    queryKeys.projectArtifact(projectId, artifactId),
    null,
  );
}

export function useProjectArtifactActions({
  apiUrl,
  onRemoved,
  projectId,
}: {
  apiUrl: string;
  onRemoved: (artifactId: string) => void;
  projectId: string;
}) {
  const queryClient = useQueryClient();
  const latestProjectIdRef = useLatestRef(projectId);
  const [renameDraft, setRenameDraft] = useState<ArtifactRenameDraft | null>(
    null,
  );
  const [pendingRemoval, setPendingRemoval] =
    useState<ArtifactRemoveRequest | null>(null);
  const visibleRenameDraft =
    renameDraft?.projectId === projectId ? renameDraft : null;
  const visiblePendingRemoval =
    pendingRemoval?.projectId === projectId ? pendingRemoval : null;

  const renameMutation = useMutation<
    ProjectArtifactSummaryRead,
    Error,
    ArtifactRenameRequest
  >({
    mutationKey: mutationKeys.updateProjectArtifact(),
    mutationFn: async (request) => {
      try {
        return await updateProjectArtifact({
          client: backendClient(apiUrl),
          body: { title: request.title },
          path: {
            artifact_id: request.artifactId,
            project_id: request.projectId,
          },
        });
      } catch (error) {
        throw toApiError(error, "Artifact rename failed");
      }
    },
    onSuccess: async (artifact, request) => {
      // Reads can start while the PATCH is pending, including a first detail load.
      // Stop them before publishing, then reload the complete artifact snapshot.
      await Promise.all([
        queryClient.cancelQueries({
          exact: true,
          queryKey: queryKeys.projectArtifacts(request.projectId),
        }),
        queryClient.cancelQueries({
          exact: true,
          queryKey: queryKeys.projectArtifact(request.projectId, artifact.id),
        }),
      ]);
      publishArtifactRename(queryClient, request.projectId, artifact);
      setRenameDraft((current) =>
        current?.projectId === request.projectId &&
        current.artifactId === request.artifactId
          ? null
          : current,
      );
      await Promise.all([
        queryClient.invalidateQueries({
          exact: true,
          queryKey: queryKeys.projectArtifacts(request.projectId),
        }),
        queryClient.invalidateQueries({
          exact: true,
          queryKey: queryKeys.projectArtifact(request.projectId, artifact.id),
        }),
      ]);
    },
    onError: (error, request) => {
      logApiError("Failed to rename project artifact", error);
      if (latestProjectIdRef.current === request.projectId) {
        toast.error("Could not rename artifact", {
          description: error.message || "Artifact rename failed.",
        });
      }
    },
  });

  const removeMutation = useMutation<void, Error, ArtifactRemoveRequest>({
    mutationKey: mutationKeys.deleteProjectArtifact(),
    mutationFn: async (request) => {
      try {
        await queryClient.cancelQueries({
          exact: true,
          queryKey: queryKeys.projectArtifacts(request.projectId),
        });
      } catch {
        // Cancellation is advisory; publishing the mutation result remains authoritative.
      }
      try {
        await deleteProjectArtifact({
          client: backendClient(apiUrl),
          path: {
            artifact_id: request.artifact.id,
            project_id: request.projectId,
          },
        });
      } catch (error) {
        throw toApiError(error, "Artifact removal failed");
      }
    },
    onSuccess: async (_result, request) => {
      await queryClient.cancelQueries({
        exact: true,
        queryKey: queryKeys.projectArtifact(
          request.projectId,
          request.artifact.id,
        ),
      });
      publishArtifactRemoval(
        queryClient,
        request.projectId,
        request.artifact.id,
      );
      setPendingRemoval((current) => (current === request ? null : current));
      if (latestProjectIdRef.current === request.projectId) {
        onRemoved(request.artifact.id);
        toast.success("Artifact removed", {
          description: `${request.artifact.title} was permanently deleted.`,
        });
      }
      await queryClient.invalidateQueries({
        exact: true,
        queryKey: queryKeys.projectArtifacts(request.projectId),
      });
    },
    onError: (error, request) => {
      logApiError("Failed to remove project artifact", error);
      if (latestProjectIdRef.current === request.projectId) {
        toast.error("Could not remove artifact", {
          description: error.message || "Artifact removal failed.",
        });
      }
    },
  });

  const cancelRename = () => {
    if (!renameMutation.isPending) setRenameDraft(null);
  };
  const startRename = (artifact: ProjectArtifactActionTarget) => {
    if (renameMutation.isPending || removeMutation.isPending) return;
    setPendingRemoval(null);
    setRenameDraft({
      artifactId: artifact.id,
      projectId,
      title: artifact.title,
    });
  };
  const setRenameTitle = (title: string) => {
    setRenameDraft((current) =>
      current?.projectId === projectId ? { ...current, title } : current,
    );
  };
  const submitRename = (artifact: ProjectArtifactActionTarget) => {
    if (
      renameMutation.isPending ||
      visibleRenameDraft?.artifactId !== artifact.id
    ) {
      return;
    }
    const title = normalizedArtifactTitle(visibleRenameDraft.title);
    if (!title || title === artifact.title) {
      cancelRename();
      return;
    }
    renameMutation.mutate({ artifactId: artifact.id, projectId, title });
  };
  const requestRemoval = (artifact: ProjectArtifactActionTarget) => {
    if (renameMutation.isPending || removeMutation.isPending) return;
    setRenameDraft(null);
    setPendingRemoval({ artifact, projectId });
  };
  const confirmRemoval = () => {
    if (!visiblePendingRemoval || removeMutation.isPending) return;
    removeMutation.mutate(visiblePendingRemoval);
  };
  const dismissRemoval = () => {
    if (!removeMutation.isPending) setPendingRemoval(null);
  };

  return {
    cancelRename,
    confirmRemoval,
    dismissRemoval,
    pendingRemoval: visiblePendingRemoval?.artifact ?? null,
    removePending: removeMutation.isPending,
    renamePending: renameMutation.isPending,
    renameTitle: visibleRenameDraft?.title ?? "",
    renamingArtifactId: visibleRenameDraft?.artifactId ?? null,
    requestRemoval,
    setRenameTitle,
    startRename,
    submitRename,
  };
}

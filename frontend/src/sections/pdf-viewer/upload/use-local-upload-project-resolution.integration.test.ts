import assert from "node:assert/strict";
import { test } from "node:test";
import { createElement, useState } from "react";
import { act } from "@testing-library/react";
import { toast } from "sonner";

import { useProjectActions } from "@/hooks/use-project-actions";
import type {
  ExtractionPipelineSettings,
  ProjectRead,
} from "@/lib/backend-api";
import {
  createLocalUploadViewerDocumentSnapshot,
  createViewerState,
  type ViewerState,
} from "@/lib/pdf-viewer-state";
import { queryKeys } from "@/lib/query-keys";
import {
  captureFetchRequest,
  jsonResponse,
  withMockFetch,
  type RecordedFetchRequest,
} from "@/lib/test-fetch";
import { useWorkspaceStateStore } from "@/lib/workspace-state-store";
import {
  createLocalUploadDraftStore,
  createUploadTestQueryClient,
  isProjectDocumentsQueryInvalidated,
  renderWithQueryClient,
  seedProjectDocumentsQuery,
} from "@/providers/pdf-viewer-local-upload-test-harness";
import {
  createDeferred,
  documentFixture,
  waitFor,
} from "@/providers/pdf-viewer-test-utils";
import type { LocalUploadAdapterPort } from "./use-local-upload-actions";
import { useLocalUploadActions } from "./use-local-upload-actions";
import { useUploadTargetProject } from "./use-upload-target-project";

interface VisibleRoute {
  apiUrl: string;
  projectId: string;
}

function projectFixture(id: string, name = id): ProjectRead {
  return { id, name };
}

function emptyViewerState(): ViewerState {
  return {
    activeDocumentId: null,
    openDocumentIds: [],
    documents: {},
  };
}

function renderProjectResolutionUploadHarness(initialRoute: VisibleRoute) {
  const queryClient = createUploadTestQueryClient();
  const localUploadDraftStore = createLocalUploadDraftStore();
  const selectedDocumentIds: string[][] = [];
  const extractionSettings: ExtractionPipelineSettings = {
    apiKey: "",
    baseUrl: "",
    model: "",
    provider: "",
  };
  let visibleRoute = initialRoute;
  let setVisibleRoute: (route: VisibleRoute) => void = () => undefined;
  let viewerState = createViewerState();
  let controls: ReturnType<typeof useLocalUploadActions> | null = null;

  const localUploadAdapter: LocalUploadAdapterPort = {
    hasPreview: (viewerDocumentId) =>
      viewerState.openDocumentIds.includes(viewerDocumentId),
    openPreview: async ({ fileName, tempId }) => {
      const openDocumentIds = [...viewerState.openDocumentIds, tempId];
      viewerState = {
        activeDocumentId: tempId,
        openDocumentIds,
        documents: {
          ...viewerState.documents,
          [tempId]: createLocalUploadViewerDocumentSnapshot({
            viewerId: tempId,
            name: fileName,
            status: "loaded",
            error: null,
          }),
        },
      };
    },
    resolveSelectedDocumentIds: ({
      backendDocumentIdOverrides = {},
      localUploadBackendDocumentIds,
    }) =>
      viewerState.openDocumentIds.map(
        (viewerDocumentId) =>
          backendDocumentIdOverrides[viewerDocumentId] ??
          localUploadBackendDocumentIds[viewerDocumentId] ??
          viewerDocumentId,
      ),
  };

  function Harness() {
    const [route, setRoute] = useState(initialRoute);
    visibleRoute = route;
    setVisibleRoute = (nextRoute) => {
      useWorkspaceStateStore.setState({
        activeProjectId: nextRoute.projectId || null,
      });
      setRoute(nextRoute);
    };

    const projectActions = useProjectActions({
      activeProjectId: route.projectId,
      apiUrl: route.apiUrl,
      setProjectScopedRouteState: async (routeState) => {
        visibleRoute = {
          ...visibleRoute,
          projectId: routeState.projectId ?? "",
        };
        setRoute((currentRoute) => ({
          ...currentRoute,
          projectId: routeState.projectId ?? "",
        }));
        return new URLSearchParams();
      },
    });
    const getUploadProjectId = useUploadTargetProject({
      apiUrl: route.apiUrl,
      ensureProjectByName: projectActions.ensureProjectByName,
      projectId: route.projectId,
    });
    controls = useLocalUploadActions({
      adapter: localUploadAdapter,
      apiUrl: route.apiUrl,
      extractionSettings,
      forgetLocalUploadDraft: localUploadDraftStore.forgetLocalUploadDraft,
      getUploadProjectId,
      localUploadDraftsRef: localUploadDraftStore.localUploadDraftsRef,
      rememberLocalUploadDraft: localUploadDraftStore.rememberLocalUploadDraft,
      setSelectedDocumentIds: (documentIds) => {
        selectedDocumentIds.push(documentIds);
      },
      updateLocalUploadDraft: localUploadDraftStore.updateLocalUploadDraft,
    });

    return null;
  }

  renderWithQueryClient(queryClient, createElement(Harness));

  return {
    get controls() {
      assert.ok(controls);
      return controls;
    },
    getLocalUploadDrafts: localUploadDraftStore.getLocalUploadDrafts,
    getVisibleRoute: () => visibleRoute,
    getViewerState: () => viewerState,
    queryClient,
    selectedDocumentIds,
    setVisibleRoute: (route: VisibleRoute) => {
      setVisibleRoute(route);
    },
  };
}

function assertNoUploadSideEffects({
  documentUploadRequests,
  harness,
  toastCount,
}: {
  documentUploadRequests: RecordedFetchRequest[];
  harness: ReturnType<typeof renderProjectResolutionUploadHarness>;
  toastCount: number;
}) {
  assert.deepEqual(harness.getViewerState(), emptyViewerState());
  assert.deepEqual(harness.getLocalUploadDrafts(), {});
  assert.deepEqual(harness.selectedDocumentIds, []);
  assert.deepEqual(documentUploadRequests, []);
  assert.equal(toast.getToasts().length, toastCount);
}

test("local upload abandons stale api project resolution without upload side effects", async () => {
  useWorkspaceStateStore.setState({ activeProjectId: null, projects: {} });
  const apiUrlA = "http://api-a.test";
  const apiUrlB = "http://api-b.test";
  const projectA = projectFixture("project-a");
  const projectB = projectFixture("project-b");
  const createdProject = projectFixture("project-created", "Stale Api Upload");
  const createProjectResponse = createDeferred<ProjectRead>();
  const createRequests: RecordedFetchRequest[] = [];
  const documentUploadRequests: RecordedFetchRequest[] = [];
  const toastCount = toast.getToasts().length;
  const harness = renderProjectResolutionUploadHarness({
    apiUrl: apiUrlA,
    projectId: "",
  });
  harness.queryClient.setQueryData(queryKeys.projects(apiUrlA), [projectA]);
  harness.queryClient.setQueryData(queryKeys.projects(apiUrlB), [projectB]);

  await withMockFetch(
    async (input, init) => {
      const request = await captureFetchRequest(input, init);
      const url = new URL(request.url);

      if (request.method === "POST" && url.pathname === "/api/v1/projects") {
        createRequests.push(request);
        return jsonResponse(await createProjectResponse.promise);
      }

      if (
        request.method === "POST" &&
        url.pathname.endsWith("/documents/upload")
      ) {
        documentUploadRequests.push(request);
        return jsonResponse(documentFixture("backend-unexpected"));
      }

      throw new Error(`Unexpected request: ${request.method} ${request.url}`);
    },
    async () => {
      const file = new File(["pdf"], "Stale Api Upload.pdf", {
        type: "application/pdf",
      });
      let uploadPromise!: Promise<void>;

      await act(async () => {
        uploadPromise = harness.controls.openLocalDocument(file);
      });
      await waitFor(() => assert.equal(createRequests.length, 1));
      assert.equal(new URL(createRequests[0].url).origin, apiUrlA);
      assertNoUploadSideEffects({
        documentUploadRequests,
        harness,
        toastCount,
      });

      await act(async () => {
        harness.setVisibleRoute({ apiUrl: apiUrlB, projectId: projectB.id });
      });
      await waitFor(() =>
        assert.deepEqual(harness.getVisibleRoute(), {
          apiUrl: apiUrlB,
          projectId: projectB.id,
        }),
      );
      assertNoUploadSideEffects({
        documentUploadRequests,
        harness,
        toastCount,
      });

      seedProjectDocumentsQuery(
        harness.queryClient,
        apiUrlA,
        createdProject.id,
      );

      await act(async () => {
        createProjectResponse.resolve(createdProject);
        await uploadPromise;
      });
    },
  );

  assertNoUploadSideEffects({
    documentUploadRequests,
    harness,
    toastCount,
  });
  assert.equal(
    isProjectDocumentsQueryInvalidated(
      harness.queryClient,
      apiUrlA,
      createdProject.id,
    ),
    false,
  );
  assert.equal(toast.getToasts().length, toastCount);
  assert.deepEqual(harness.getVisibleRoute(), {
    apiUrl: apiUrlB,
    projectId: projectB.id,
  });
  assert.equal(useWorkspaceStateStore.getState().activeProjectId, projectB.id);
  const apiAProjects =
    harness.queryClient.getQueryData<ProjectRead[]>(
      queryKeys.projects(apiUrlA),
    ) ?? [];
  assert.equal(
    apiAProjects.some((project) => project.id === createdProject.id),
    true,
  );
  assert.equal(
    apiAProjects.some((project) => project.id === projectA.id),
    true,
  );
  assert.deepEqual(
    harness.queryClient.getQueryData(queryKeys.projects(apiUrlB)),
    [projectB],
  );
  assert.deepEqual(
    harness.queryClient.getQueryData(
      queryKeys.projectDocuments(apiUrlA, createdProject.id),
    ),
    [],
  );
});

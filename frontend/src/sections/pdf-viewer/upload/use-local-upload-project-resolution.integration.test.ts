import assert from "node:assert/strict";
import { test } from "node:test";
import { createElement, useState } from "react";
import { act, waitFor } from "@testing-library/react";
import { toast } from "sonner";

import { useProjectActions } from "@/hooks/use-project-actions";
import type {
  ExtractionPipelineSettings,
  ProjectRead,
} from "@/lib/backend-api";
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
  type LocalUploadPreviewState,
  renderWithQueryClient,
  seedProjectDocumentsQuery,
} from "@/sections/pdf-viewer/upload/local-upload-test-harness";
import {
  createDeferred,
  documentFixture,
} from "@/sections/pdf-viewer/test-utils";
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

function emptyPreviewState(): LocalUploadPreviewState {
  return {
    activePreviewId: null,
    previewIds: [],
    previewsById: {},
  };
}

function renderProjectResolutionUploadHarness(initialRoute: VisibleRoute) {
  const queryClient = createUploadTestQueryClient();
  const localUploadDraftStore = createLocalUploadDraftStore();
  const extractionSettings: ExtractionPipelineSettings = {
    apiKey: "",
    baseUrl: "",
    model: "",
    provider: "",
  };
  let visibleRoute = initialRoute;
  let setVisibleRoute: (route: VisibleRoute) => void = () => undefined;
  let previewState = emptyPreviewState();
  let controls: ReturnType<typeof useLocalUploadActions> | null = null;

  const localUploadAdapter: LocalUploadAdapterPort = {
    hasPreview: (viewerDocumentId) =>
      previewState.previewIds.includes(viewerDocumentId),
    openPreview: async ({ file, fileName, tempId }) => {
      previewState = {
        activePreviewId: tempId,
        previewIds: [...previewState.previewIds, tempId],
        previewsById: {
          ...previewState.previewsById,
          [tempId]: { file, fileName },
        },
      };
    },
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
      projectId: route.projectId,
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
    getPreviewState: () => previewState,
    getVisibleRoute: () => visibleRoute,
    queryClient,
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
  assert.deepEqual(harness.getPreviewState(), emptyPreviewState());
  assert.deepEqual(harness.getLocalUploadDrafts(), {});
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

test("local upload abandons same-api stale project resolution without upload side effects", async () => {
  useWorkspaceStateStore.setState({ activeProjectId: null, projects: {} });
  const apiUrl = "http://api.test";
  const projectA = projectFixture("project-a");
  const projectB = projectFixture("project-b");
  const createdProject = projectFixture(
    "project-created",
    "Stale Project Upload",
  );
  const createProjectResponse = createDeferred<ProjectRead>();
  const createRequests: RecordedFetchRequest[] = [];
  const documentUploadRequests: RecordedFetchRequest[] = [];
  const toastCount = toast.getToasts().length;
  const harness = renderProjectResolutionUploadHarness({
    apiUrl,
    projectId: "",
  });
  harness.queryClient.setQueryData(queryKeys.projects(apiUrl), [
    projectA,
    projectB,
  ]);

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
      const file = new File(["pdf"], "Stale Project Upload.pdf", {
        type: "application/pdf",
      });
      let uploadPromise!: Promise<void>;

      await act(async () => {
        uploadPromise = harness.controls.openLocalDocument(file);
      });
      await waitFor(() => assert.equal(createRequests.length, 1));
      assert.equal(new URL(createRequests[0].url).origin, apiUrl);
      assertNoUploadSideEffects({
        documentUploadRequests,
        harness,
        toastCount,
      });

      await act(async () => {
        harness.setVisibleRoute({ apiUrl, projectId: projectB.id });
      });
      await waitFor(() =>
        assert.deepEqual(harness.getVisibleRoute(), {
          apiUrl,
          projectId: projectB.id,
        }),
      );
      assertNoUploadSideEffects({
        documentUploadRequests,
        harness,
        toastCount,
      });

      seedProjectDocumentsQuery(harness.queryClient, apiUrl, createdProject.id);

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
      apiUrl,
      createdProject.id,
    ),
    false,
  );
  assert.equal(toast.getToasts().length, toastCount);
  assert.deepEqual(harness.getVisibleRoute(), {
    apiUrl,
    projectId: projectB.id,
  });
  assert.equal(useWorkspaceStateStore.getState().activeProjectId, projectB.id);
  const projects =
    harness.queryClient.getQueryData<ProjectRead[]>(
      queryKeys.projects(apiUrl),
    ) ?? [];
  assert.equal(
    projects.some((project) => project.id === createdProject.id),
    true,
  );
  assert.equal(
    projects.some((project) => project.id === projectA.id),
    true,
  );
  assert.equal(
    projects.some((project) => project.id === projectB.id),
    true,
  );
  assert.deepEqual(
    harness.queryClient.getQueryData(
      queryKeys.projectDocuments(apiUrl, createdProject.id),
    ),
    [],
  );
});

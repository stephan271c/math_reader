import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import { test } from "node:test";
import { act, renderHook } from "@testing-library/react";

import { createRef } from "@/sections/pdf-viewer/test-utils";
import type {
  DocumentManagerCapability,
  PluginRegistry,
} from "./embedpdf-capabilities";
import { useEmbedPdfViewerStartup } from "./use-embedpdf-viewer-startup";

function createDocumentManager(): DocumentManagerCapability {
  return {
    closeDocument: () => ({ toPromise: async () => undefined }),
    getActiveDocumentId: () => null,
    getDocumentOrder: () => [],
    getOpenDocuments: () => [],
    isDocumentOpen: () => false,
    onActiveDocumentChanged: () => () => {},
    onDocumentClosed: () => () => {},
    onDocumentError: () => () => {},
    onDocumentOpened: () => () => {},
    onDocumentOrderChanged: () => () => {},
    openDocumentBuffer: () => ({ toPromise: async () => undefined }),
    setActiveDocument: () => {},
  };
}

function registryFor(docManager: DocumentManagerCapability): PluginRegistry {
  return {
    getPlugin: (name) =>
      name === "document-manager" ? { provides: () => docManager } : null,
  };
}

function renderStartupHarness(projectId = "project-a") {
  const apiUrl = "http://api.test";
  const docManagerRef = createRef<DocumentManagerCapability | null>(null);
  const installedRegistries: PluginRegistry[] = [];
  let activeToken = 0;

  const initializeViewerRegistry = (registry: PluginRegistry) => {
    installedRegistries.push(registry);
    docManagerRef.current =
      (registry.getPlugin("document-manager")?.provides?.() as
        | DocumentManagerCapability
        | undefined) ?? null;
  };
  const isRunTokenActive = (token: number) => token === activeToken;
  const hook = renderHook(
    (props: { apiUrl: string; projectId: string }) =>
      useEmbedPdfViewerStartup({
        apiUrl: props.apiUrl,
        docManagerRef,
        initializeViewerRegistry,
        isRunTokenActive,
        projectId: props.projectId,
      }),
    { initialProps: { apiUrl, projectId } },
  );

  const replaceScope = (nextProjectId: string, nextToken: number) => {
    activeToken = nextToken;
    hook.rerender({ apiUrl, projectId: nextProjectId });
    act(() => {
      hook.result.current.resetViewerStartup();
      docManagerRef.current = null;
    });
  };

  return {
    hook,
    installedRegistries,
    replaceScope,
  };
}

test("viewer startup stays dormant and shares one first-readiness handoff", async () => {
  const harness = renderStartupHarness();
  const docManager = createDocumentManager();

  assert.equal(harness.hook.result.current.viewerMount.enabled, false);
  assert.equal(
    harness.hook.result.current.viewerMount.mountKey,
    JSON.stringify(["http://api.test", "project-a"]),
  );

  let firstReady!: Promise<DocumentManagerCapability | null>;
  let secondReady!: Promise<DocumentManagerCapability | null>;
  act(() => {
    firstReady = harness.hook.result.current.ensureViewerReady(0);
    secondReady = harness.hook.result.current.ensureViewerReady(0);
  });

  assert.equal(firstReady, secondReady);
  assert.equal(harness.hook.result.current.viewerMount.enabled, true);

  await act(async () => {
    harness.hook.result.current.viewerMount.onViewerReady(
      registryFor(docManager),
    );
    assert.equal(await firstReady, docManager);
  });

  assert.equal(harness.installedRegistries.length, 1);
  assert.equal(harness.hook.result.current.viewerMount.enabled, true);
  assert.equal(
    await harness.hook.result.current.ensureViewerReady(0),
    docManager,
  );
});

test("an abandoned scope ready callback cannot install or satisfy the replacement", async () => {
  const harness = renderStartupHarness();
  const abandonedManager = createDocumentManager();
  const replacementManager = createDocumentManager();

  let abandonedReady!: Promise<DocumentManagerCapability | null>;
  act(() => {
    abandonedReady = harness.hook.result.current.ensureViewerReady(0);
  });
  const abandonedCallback =
    harness.hook.result.current.viewerMount.onViewerReady;

  harness.replaceScope("project-b", 1);
  assert.equal(await abandonedReady, null);

  let replacementReady!: Promise<DocumentManagerCapability | null>;
  let replacementSettled = false;
  act(() => {
    replacementReady = harness.hook.result.current.ensureViewerReady(1);
    void replacementReady.then(() => {
      replacementSettled = true;
    });
  });
  const replacementCallback =
    harness.hook.result.current.viewerMount.onViewerReady;

  await act(async () => {
    abandonedCallback(registryFor(abandonedManager));
    await Promise.resolve();
  });
  assert.equal(harness.installedRegistries.length, 0);
  assert.equal(replacementSettled, false);

  await act(async () => {
    replacementCallback(registryFor(replacementManager));
    assert.equal(await replacementReady, replacementManager);
  });
  assert.equal(harness.installedRegistries.length, 1);
});

test("an A to B to A late callback cannot satisfy the replacement A request", async () => {
  const harness = renderStartupHarness();
  const originalManager = createDocumentManager();
  const replacementManager = createDocumentManager();

  let originalReady!: Promise<DocumentManagerCapability | null>;
  act(() => {
    originalReady = harness.hook.result.current.ensureViewerReady(0);
  });
  const originalCallback =
    harness.hook.result.current.viewerMount.onViewerReady;

  harness.replaceScope("project-b", 1);
  assert.equal(await originalReady, null);
  harness.replaceScope("project-a", 2);

  let replacementReady!: Promise<DocumentManagerCapability | null>;
  let replacementSettled = false;
  act(() => {
    replacementReady = harness.hook.result.current.ensureViewerReady(2);
    void replacementReady.then(() => {
      replacementSettled = true;
    });
  });
  const replacementCallback =
    harness.hook.result.current.viewerMount.onViewerReady;

  await act(async () => {
    originalCallback(registryFor(originalManager));
    await Promise.resolve();
  });
  assert.equal(harness.installedRegistries.length, 0);
  assert.equal(replacementSettled, false);

  await act(async () => {
    replacementCallback(registryFor(replacementManager));
    assert.equal(await replacementReady, replacementManager);
  });
  assert.equal(harness.installedRegistries.length, 1);
});

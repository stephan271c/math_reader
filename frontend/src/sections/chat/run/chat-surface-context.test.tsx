import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import { test } from "node:test";
import { useLayoutEffect } from "react";
import { renderToString } from "react-dom/server";
import { hydrateRoot } from "react-dom/client";
import { act } from "@testing-library/react";

import {
  ChatSurfaceProvider,
  useRegisterWorkspaceCapture,
  useWorkspaceCaptureReadiness,
} from "./chat-surface-context";

function ReadinessButton() {
  const readiness = useWorkspaceCaptureReadiness();
  return <button disabled={readiness !== "ready"}>{readiness}</button>;
}

function RegisterReadyWorkspaceCapture() {
  const registerWorkspaceCapture = useRegisterWorkspaceCapture();
  useLayoutEffect(
    () =>
      registerWorkspaceCapture({
        captureWorkspace: null,
        readiness: "ready",
      }),
    [registerWorkspaceCapture],
  );
  return null;
}

test("hydration uses the pending server snapshot before reading live readiness", async () => {
  const tree = (
    <ChatSurfaceProvider>
      <RegisterReadyWorkspaceCapture />
      <ReadinessButton />
    </ChatSurfaceProvider>
  );

  const markup = renderToString(tree);
  assert.match(markup, /disabled=""/);
  assert.match(markup, />pending<\/button>/);

  const container = document.createElement("div");
  container.innerHTML = markup;
  document.body.append(container);
  const hydrationErrors: unknown[][] = [];
  const originalConsoleError = console.error;
  console.error = (...args: unknown[]) => hydrationErrors.push(args);
  let root!: ReturnType<typeof hydrateRoot>;

  try {
    await act(async () => {
      root = hydrateRoot(container, tree);
    });
    const button = container.querySelector("button");
    assert.ok(button);
    assert.equal(button.textContent, "ready");
    assert.equal(button.disabled, false);
    assert.deepEqual(hydrationErrors, []);
  } finally {
    console.error = originalConsoleError;
    await act(async () => root.unmount());
    container.remove();
  }
});

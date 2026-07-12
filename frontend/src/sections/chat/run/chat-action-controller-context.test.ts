import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import test from "node:test";
import { act, createElement, createRef } from "react";
import { hydrateRoot } from "react-dom/client";
import { renderToString } from "react-dom/server";

import {
  EMPTY_CHAT_ACTION_CONTROLLER_SNAPSHOT,
  type ChatActionController,
} from "@/sections/chat/run/chat-action-controller";
import {
  ChatActionControllerProvider,
  useChatActionControllerSnapshot,
  type ChatActionControllerContextValue,
} from "@/sections/chat/run/chat-action-controller-context";

function inactiveController(): ChatActionController {
  return {
    dispose: () => undefined,
    getSnapshot: () => EMPTY_CHAT_ACTION_CONTROLLER_SNAPSHOT,
    observeCanonicalMessages: () => undefined,
    resetForNewChat: () => undefined,
    stopVisibleThread: () => false,
    subscribe: () => () => undefined,
    tryEdit: () => ({ accepted: false, reason: "no-thread" }),
    tryFork: () => ({ accepted: false, reason: "no-thread" }),
    tryRerun: () => ({ accepted: false, reason: "no-thread" }),
    tryRetryResponse: () => ({ accepted: false, reason: "no-thread" }),
    trySubmit: () => ({ accepted: false, reason: "no-thread" }),
    updateDraft: () => undefined,
    updateRouteScope: () => undefined,
  };
}

test("controller server snapshot is stable and initial hydration agrees", async () => {
  const observed: unknown[] = [];
  const value: ChatActionControllerContextValue = {
    captureWorkspaceHandoffRef: createRef(),
    controller: inactiveController(),
  };

  function Probe() {
    const snapshot = useChatActionControllerSnapshot();
    observed.push(snapshot);
    return createElement("span", null, snapshot.draft || "empty");
  }

  const element = createElement(
    ChatActionControllerProvider,
    { value },
    createElement(Probe),
  );
  const html = renderToString(element);
  assert.equal(html, "<span>empty</span>");
  assert.equal(observed[0], EMPTY_CHAT_ACTION_CONTROLLER_SNAPSHOT);

  const container = document.createElement("div");
  container.innerHTML = html;
  document.body.append(container);
  const hydrationErrors: unknown[][] = [];
  const originalConsoleError = console.error;
  console.error = (...args: unknown[]) => hydrationErrors.push(args);
  let root!: ReturnType<typeof hydrateRoot>;
  try {
    await act(async () => {
      root = hydrateRoot(container, element);
    });
    assert.equal(container.textContent, "empty");
    assert.deepEqual(hydrationErrors, []);
  } finally {
    console.error = originalConsoleError;
    await act(async () => root.unmount());
    container.remove();
  }
});

import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import test from "node:test";
import type { PointerEvent as ReactPointerEvent } from "react";
import { act, render, waitFor } from "@testing-library/react";

import { useResizableWorkspaceLayout } from "./use-resizable-workspace-layout";

function installPointerCaptureTestDoubles() {
  const capturedPointerIds = new Set<number>();
  const originalSetPointerCapture =
    HTMLButtonElement.prototype.setPointerCapture;
  const originalHasPointerCapture =
    HTMLButtonElement.prototype.hasPointerCapture;
  const originalReleasePointerCapture =
    HTMLButtonElement.prototype.releasePointerCapture;
  const setPointerCapturePointerIds: number[] = [];
  let releasePointerCaptureCalls = 0;

  Object.defineProperty(HTMLButtonElement.prototype, "setPointerCapture", {
    configurable: true,
    value(pointerId: number) {
      setPointerCapturePointerIds.push(pointerId);
      capturedPointerIds.add(pointerId);
    },
  });
  Object.defineProperty(HTMLButtonElement.prototype, "hasPointerCapture", {
    configurable: true,
    value(pointerId: number) {
      return capturedPointerIds.has(pointerId);
    },
  });
  Object.defineProperty(HTMLButtonElement.prototype, "releasePointerCapture", {
    configurable: true,
    value(pointerId: number) {
      releasePointerCaptureCalls += 1;
      capturedPointerIds.delete(pointerId);
    },
  });

  return {
    get setPointerCapturePointerIds() {
      return [...setPointerCapturePointerIds];
    },
    get releasePointerCaptureCalls() {
      return releasePointerCaptureCalls;
    },
    restore: () => {
      restorePrototypeMethod(
        "setPointerCapture",
        originalSetPointerCapture,
      );
      restorePrototypeMethod(
        "hasPointerCapture",
        originalHasPointerCapture,
      );
      restorePrototypeMethod(
        "releasePointerCapture",
        originalReleasePointerCapture,
      );
    },
  };
}

function restorePrototypeMethod(
  methodName: "setPointerCapture" | "hasPointerCapture" | "releasePointerCapture",
  originalMethod: HTMLButtonElement[typeof methodName] | undefined,
) {
  if (originalMethod) {
    Object.defineProperty(HTMLButtonElement.prototype, methodName, {
      configurable: true,
      value: originalMethod,
    });
    return;
  }

  delete (
    HTMLButtonElement.prototype as Partial<
      Record<typeof methodName, unknown>
    >
  )[methodName];
}

function installLocalStorageSetItemSpy() {
  const storagePrototype = Object.getPrototypeOf(
    window.localStorage,
  ) as Storage;
  const originalSetItem = storagePrototype.setItem;
  let setItemCalls = 0;

  Object.defineProperty(storagePrototype, "setItem", {
    configurable: true,
    value(this: Storage, key: string, value: string) {
      setItemCalls += 1;
      originalSetItem.call(this, key, value);
    },
  });

  return {
    get setItemCalls() {
      return setItemCalls;
    },
    reset: () => {
      setItemCalls = 0;
    },
    restore: () => {
      Object.defineProperty(storagePrototype, "setItem", {
        configurable: true,
        value: originalSetItem,
      });
    },
  };
}

function workspaceRect(width: number): DOMRect {
  return {
    bottom: 800,
    height: 800,
    left: 0,
    right: width,
    top: 0,
    width,
    x: 0,
    y: 0,
    toJSON: () => ({}),
  } as DOMRect;
}

function dispatchWindowPointerEvent(
  type: "pointermove" | "pointerup" | "pointercancel",
  init: { clientX: number; pointerId: number },
) {
  const event = new PointerEvent(type, init);

  if (event.pointerId !== init.pointerId) {
    Object.defineProperty(event, "pointerId", {
      configurable: true,
      value: init.pointerId,
    });
  }

  window.dispatchEvent(event);
}

async function flushAnimationFrame() {
  await act(async () => {
    await new Promise((resolve) => setTimeout(resolve, 0));
  });
}

function renderResizeHarness() {
  let renderCount = 0;
  let latestLayout: ReturnType<typeof useResizableWorkspaceLayout> | null =
    null;

  function ResizeHarness() {
    const layout = useResizableWorkspaceLayout();
    latestLayout = layout;
    renderCount += 1;

    return (
      <div
        data-testid="workspace"
        ref={layout.workspaceRef}
        style={layout.workspaceStyle}
      >
        <button type="button">Resize left</button>
        <button type="button">Resize right</button>
      </div>
    );
  }

  const view = render(<ResizeHarness />);
  const workspace = view.getByTestId("workspace");
  const resizeButton = view.getByRole("button", { name: "Resize left" });
  const rightResizeButton = view.getByRole("button", {
    name: "Resize right",
  });
  workspace.getBoundingClientRect = () => workspaceRect(1400);

  return {
    get renderCount() {
      return renderCount;
    },
    get latestLayout() {
      return latestLayout;
    },
    resizeButton,
    rightResizeButton,
    workspace,
  };
}

function startLeftResize({
  harness,
  pointerId,
}: {
  harness: ReturnType<typeof renderResizeHarness>;
  pointerId: number;
}) {
  act(() => {
    harness.latestLayout?.startResize("left", {
      clientX: 500,
      currentTarget: harness.resizeButton,
      pointerId,
      preventDefault: () => {},
    } as ReactPointerEvent<HTMLButtonElement>);
  });
}

function startRightResize({
  harness,
  pointerId,
}: {
  harness: ReturnType<typeof renderResizeHarness>;
  pointerId: number;
}) {
  act(() => {
    harness.latestLayout?.startResize("right", {
      clientX: 500,
      currentTarget: harness.rightResizeButton,
      pointerId,
      preventDefault: () => {},
    } as ReactPointerEvent<HTMLButtonElement>);
  });
}

async function waitForInitialLayoutStorage(
  localStorageSetItem: ReturnType<typeof installLocalStorageSetItemSpy>,
) {
  await waitFor(() => {
    assert.ok(localStorageSetItem.setItemCalls > 0);
  });
  localStorageSetItem.reset();
}

async function waitForActiveResize(
  harness: ReturnType<typeof renderResizeHarness>,
) {
  await waitFor(() => {
    assert.equal(harness.latestLayout?.resizingTarget, "left");
  });
}

test("workspace pointer resize keeps live movement out of React state and storage", async () => {
  const pointerCapture = installPointerCaptureTestDoubles();
  const localStorageSetItem = installLocalStorageSetItemSpy();

  try {
    const harness = renderResizeHarness();
    await waitForInitialLayoutStorage(localStorageSetItem);

    startLeftResize({ harness, pointerId: 41 });

    await waitForActiveResize(harness);
    const renderCountAfterPointerDown = harness.renderCount;

    act(() => {
      dispatchWindowPointerEvent("pointermove", {
        clientX: 540,
        pointerId: 41,
      });
      dispatchWindowPointerEvent("pointermove", {
        clientX: 610,
        pointerId: 41,
      });
    });

    await flushAnimationFrame();

    assert.equal(harness.renderCount, renderCountAfterPointerDown);
    assert.equal(localStorageSetItem.setItemCalls, 0);
    assert.equal(
      harness.workspace.style.getPropertyValue("--workspace-left-width"),
      "430px",
    );

    act(() => {
      dispatchWindowPointerEvent("pointerup", {
        clientX: 610,
        pointerId: 41,
      });
    });

    await waitFor(() => {
      assert.equal(harness.latestLayout?.resizingTarget, null);
      assert.ok(localStorageSetItem.setItemCalls > 0);
    });

    assert.ok(harness.renderCount > renderCountAfterPointerDown);
    assert.equal(pointerCapture.releasePointerCaptureCalls, 1);
  } finally {
    pointerCapture.restore();
    localStorageSetItem.restore();
  }
});

test("workspace pointer resize ignores mismatched pointer moves", async () => {
  const pointerCapture = installPointerCaptureTestDoubles();
  const localStorageSetItem = installLocalStorageSetItemSpy();

  try {
    const harness = renderResizeHarness();
    await waitForInitialLayoutStorage(localStorageSetItem);

    startLeftResize({ harness, pointerId: 41 });

    await waitForActiveResize(harness);
    const renderCountAfterPointerDown = harness.renderCount;

    act(() => {
      dispatchWindowPointerEvent("pointermove", {
        clientX: 610,
        pointerId: 42,
      });
    });

    await flushAnimationFrame();

    assert.equal(harness.renderCount, renderCountAfterPointerDown);
    assert.equal(harness.latestLayout?.resizingTarget, "left");
    assert.equal(localStorageSetItem.setItemCalls, 0);
    assert.equal(
      harness.workspace.style.getPropertyValue("--workspace-left-width"),
      "320px",
    );

    act(() => {
      dispatchWindowPointerEvent("pointerup", {
        clientX: 500,
        pointerId: 41,
      });
    });

    await waitFor(() => {
      assert.equal(harness.latestLayout?.resizingTarget, null);
    });
    assert.equal(pointerCapture.releasePointerCaptureCalls, 1);
  } finally {
    pointerCapture.restore();
    localStorageSetItem.restore();
  }
});

test("workspace pointer resize rejects a second pointerdown while active", async () => {
  const pointerCapture = installPointerCaptureTestDoubles();
  const localStorageSetItem = installLocalStorageSetItemSpy();

  try {
    const harness = renderResizeHarness();
    await waitForInitialLayoutStorage(localStorageSetItem);

    startLeftResize({ harness, pointerId: 41 });

    await waitForActiveResize(harness);
    assert.deepEqual(pointerCapture.setPointerCapturePointerIds, [41]);

    act(() => {
      dispatchWindowPointerEvent("pointermove", {
        clientX: 580,
        pointerId: 41,
      });
    });

    await flushAnimationFrame();

    assert.equal(
      harness.workspace.style.getPropertyValue("--workspace-left-width"),
      "400px",
    );

    startRightResize({ harness, pointerId: 42 });

    assert.deepEqual(pointerCapture.setPointerCapturePointerIds, [41]);
    assert.equal(harness.latestLayout?.resizingTarget, "left");

    act(() => {
      dispatchWindowPointerEvent("pointermove", {
        clientX: 300,
        pointerId: 42,
      });
      dispatchWindowPointerEvent("pointerup", {
        clientX: 300,
        pointerId: 42,
      });
    });

    await flushAnimationFrame();

    assert.equal(harness.latestLayout?.resizingTarget, "left");
    assert.equal(pointerCapture.releasePointerCaptureCalls, 0);
    assert.equal(localStorageSetItem.setItemCalls, 0);
    assert.equal(
      harness.workspace.style.getPropertyValue("--workspace-left-width"),
      "400px",
    );

    act(() => {
      dispatchWindowPointerEvent("pointermove", {
        clientX: 610,
        pointerId: 41,
      });
      dispatchWindowPointerEvent("pointerup", {
        clientX: 610,
        pointerId: 41,
      });
    });

    await waitFor(() => {
      assert.equal(harness.latestLayout?.resizingTarget, null);
      assert.ok(localStorageSetItem.setItemCalls > 0);
    });

    assert.equal(
      harness.workspace.style.getPropertyValue("--workspace-left-width"),
      "430px",
    );
    assert.equal(pointerCapture.releasePointerCaptureCalls, 1);
  } finally {
    pointerCapture.restore();
    localStorageSetItem.restore();
  }
});

test("workspace pointer resize ignores mismatched pointer finish events", async () => {
  const pointerCapture = installPointerCaptureTestDoubles();
  const localStorageSetItem = installLocalStorageSetItemSpy();

  try {
    const harness = renderResizeHarness();
    await waitForInitialLayoutStorage(localStorageSetItem);

    startLeftResize({ harness, pointerId: 41 });

    await waitForActiveResize(harness);

    act(() => {
      dispatchWindowPointerEvent("pointermove", {
        clientX: 580,
        pointerId: 41,
      });
      dispatchWindowPointerEvent("pointerup", {
        clientX: 580,
        pointerId: 42,
      });
      dispatchWindowPointerEvent("pointercancel", {
        clientX: 580,
        pointerId: 43,
      });
    });

    await flushAnimationFrame();

    assert.equal(harness.latestLayout?.resizingTarget, "left");
    assert.equal(pointerCapture.releasePointerCaptureCalls, 0);
    assert.equal(localStorageSetItem.setItemCalls, 0);
    assert.equal(
      harness.workspace.style.getPropertyValue("--workspace-left-width"),
      "400px",
    );

    act(() => {
      dispatchWindowPointerEvent("pointerup", {
        clientX: 580,
        pointerId: 41,
      });
    });

    await waitFor(() => {
      assert.equal(harness.latestLayout?.resizingTarget, null);
      assert.ok(localStorageSetItem.setItemCalls > 0);
    });
    assert.equal(pointerCapture.releasePointerCaptureCalls, 1);
  } finally {
    pointerCapture.restore();
    localStorageSetItem.restore();
  }
});

test("workspace pointer resize commits matching pointer cancel", async () => {
  const pointerCapture = installPointerCaptureTestDoubles();
  const localStorageSetItem = installLocalStorageSetItemSpy();

  try {
    const harness = renderResizeHarness();
    await waitForInitialLayoutStorage(localStorageSetItem);

    startLeftResize({ harness, pointerId: 41 });

    await waitForActiveResize(harness);

    act(() => {
      dispatchWindowPointerEvent("pointermove", {
        clientX: 580,
        pointerId: 41,
      });
    });

    await flushAnimationFrame();

    act(() => {
      dispatchWindowPointerEvent("pointercancel", {
        clientX: 580,
        pointerId: 41,
      });
    });

    await waitFor(() => {
      assert.equal(harness.latestLayout?.resizingTarget, null);
      assert.ok(localStorageSetItem.setItemCalls > 0);
    });

    assert.equal(
      harness.workspace.style.getPropertyValue("--workspace-left-width"),
      "400px",
    );
    assert.equal(pointerCapture.releasePointerCaptureCalls, 1);
  } finally {
    pointerCapture.restore();
    localStorageSetItem.restore();
  }
});

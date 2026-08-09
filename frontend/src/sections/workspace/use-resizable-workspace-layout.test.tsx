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
      restorePrototypeMethod("setPointerCapture", originalSetPointerCapture);
      restorePrototypeMethod("hasPointerCapture", originalHasPointerCapture);
      restorePrototypeMethod(
        "releasePointerCapture",
        originalReleasePointerCapture,
      );
    },
  };
}

function restorePrototypeMethod(
  methodName:
    "setPointerCapture" | "hasPointerCapture" | "releasePointerCapture",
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
    HTMLButtonElement.prototype as Partial<Record<typeof methodName, unknown>>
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
  let workspaceWidth = 1400;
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
  workspace.getBoundingClientRect = () => workspaceRect(workspaceWidth);

  return {
    get renderCount() {
      return renderCount;
    },
    get latestLayout() {
      return latestLayout;
    },
    resizeButton,
    rightResizeButton,
    setWorkspaceWidth: (width: number) => {
      workspaceWidth = width;
    },
    unmount: view.unmount,
    workspace,
  };
}

function installFullscreenTestDoubles(workspace: HTMLElement) {
  const originalFullscreenElement = Object.getOwnPropertyDescriptor(
    document,
    "fullscreenElement",
  );
  const originalRequestFullscreen = workspace.requestFullscreen;
  const originalExitFullscreen = document.exitFullscreen;
  let fullscreenElement: Element | null = null;
  let requestFailure: Error | null = null;
  let exitFailure: Error | null = null;
  let requestCalls = 0;
  let exitCalls = 0;

  Object.defineProperty(document, "fullscreenElement", {
    configurable: true,
    get: () => fullscreenElement,
  });
  Object.defineProperty(workspace, "requestFullscreen", {
    configurable: true,
    value: async () => {
      requestCalls += 1;
      if (requestFailure) throw requestFailure;
      fullscreenElement = workspace;
    },
  });
  Object.defineProperty(document, "exitFullscreen", {
    configurable: true,
    value: async () => {
      exitCalls += 1;
      if (exitFailure) throw exitFailure;
      fullscreenElement = null;
    },
  });

  return {
    get exitCalls() {
      return exitCalls;
    },
    get requestCalls() {
      return requestCalls;
    },
    setExitFailure: (error: Error | null) => {
      exitFailure = error;
    },
    setFullscreen: (active: boolean) => {
      fullscreenElement = active ? workspace : null;
    },
    setRequestFailure: (error: Error | null) => {
      requestFailure = error;
    },
    restore: () => {
      if (originalFullscreenElement) {
        Object.defineProperty(
          document,
          "fullscreenElement",
          originalFullscreenElement,
        );
      } else {
        delete (document as unknown as Record<string, unknown>)
          .fullscreenElement;
      }
      if (originalRequestFullscreen) {
        Object.defineProperty(workspace, "requestFullscreen", {
          configurable: true,
          value: originalRequestFullscreen,
        });
      } else {
        delete (workspace as Partial<HTMLElement>).requestFullscreen;
      }
      if (originalExitFullscreen) {
        Object.defineProperty(document, "exitFullscreen", {
          configurable: true,
          value: originalExitFullscreen,
        });
      } else {
        delete (document as Partial<Document>).exitFullscreen;
      }
    },
  };
}

function dispatchF11() {
  const event = new KeyboardEvent("keydown", {
    bubbles: true,
    cancelable: true,
    key: "F11",
  });
  window.dispatchEvent(event);
  return event;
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

test("F11 enters and exits workspace fullscreen while owning the browser shortcut", async () => {
  const harness = renderResizeHarness();
  const fullscreen = installFullscreenTestDoubles(harness.workspace);

  try {
    const enterEvent = dispatchF11();
    await waitFor(() => assert.equal(fullscreen.requestCalls, 1));
    assert.equal(enterEvent.defaultPrevented, true);

    const exitEvent = dispatchF11();
    await waitFor(() => assert.equal(fullscreen.exitCalls, 1));
    assert.equal(exitEvent.defaultPrevented, true);
  } finally {
    fullscreen.restore();
    harness.unmount();
  }
});

test("fullscreen request and exit failures are contained", async () => {
  const harness = renderResizeHarness();
  const fullscreen = installFullscreenTestDoubles(harness.workspace);

  try {
    fullscreen.setRequestFailure(new Error("fullscreen denied"));
    dispatchF11();
    await waitFor(() => assert.equal(fullscreen.requestCalls, 1));

    fullscreen.setRequestFailure(null);
    fullscreen.setFullscreen(true);
    fullscreen.setExitFailure(new Error("exit denied"));
    dispatchF11();
    await waitFor(() => assert.equal(fullscreen.exitCalls, 1));
  } finally {
    fullscreen.restore();
    harness.unmount();
  }
});

test("workspace widths re-clamp when the fullscreen viewport resizes", async () => {
  const harness = renderResizeHarness();
  await waitFor(() => {
    assert.equal(
      harness.workspace.style.getPropertyValue("--workspace-right-width"),
      "420px",
    );
  });

  harness.setWorkspaceWidth(1000);
  act(() => window.dispatchEvent(new Event("resize")));

  await waitFor(() => {
    assert.equal(
      harness.workspace.style.getPropertyValue("--workspace-left-width"),
      "260px",
    );
    assert.equal(
      harness.workspace.style.getPropertyValue("--workspace-right-width"),
      "320px",
    );
  });
  harness.unmount();
});

test("unmount during resize releases capture, cancels live work, and restores body state", async () => {
  const pointerCapture = installPointerCaptureTestDoubles();
  const originalRequestAnimationFrame = window.requestAnimationFrame;
  const originalCancelAnimationFrame = window.cancelAnimationFrame;
  const cancelledHandles: number[] = [];
  let nextHandle = 80;
  Object.defineProperty(window, "requestAnimationFrame", {
    configurable: true,
    value: () => nextHandle++,
  });
  Object.defineProperty(window, "cancelAnimationFrame", {
    configurable: true,
    value: (handle: number) => cancelledHandles.push(handle),
  });
  document.body.style.cursor = "crosshair";
  document.body.style.userSelect = "text";

  try {
    const harness = renderResizeHarness();
    startLeftResize({ harness, pointerId: 41 });
    await waitForActiveResize(harness);
    assert.equal(document.body.style.cursor, "col-resize");
    assert.equal(document.body.style.userSelect, "none");

    act(() => {
      dispatchWindowPointerEvent("pointermove", {
        clientX: 580,
        pointerId: 41,
      });
    });
    harness.unmount();

    assert.equal(pointerCapture.releasePointerCaptureCalls, 1);
    assert.deepEqual(cancelledHandles, [80]);
    assert.equal(document.body.style.cursor, "crosshair");
    assert.equal(document.body.style.userSelect, "text");
    act(() => {
      dispatchWindowPointerEvent("pointerup", {
        clientX: 580,
        pointerId: 41,
      });
    });
    assert.equal(pointerCapture.releasePointerCaptureCalls, 1);
  } finally {
    document.body.style.cursor = "";
    document.body.style.userSelect = "";
    Object.defineProperty(window, "requestAnimationFrame", {
      configurable: true,
      value: originalRequestAnimationFrame,
    });
    Object.defineProperty(window, "cancelAnimationFrame", {
      configurable: true,
      value: originalCancelAnimationFrame,
    });
    pointerCapture.restore();
  }
});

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
  let releasePointerCaptureCalls = 0;

  Object.defineProperty(HTMLButtonElement.prototype, "setPointerCapture", {
    configurable: true,
    value(pointerId: number) {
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

test("workspace pointer resize keeps live movement out of React state and storage", async () => {
  const pointerCapture = installPointerCaptureTestDoubles();
  const localStorageSetItem = installLocalStorageSetItemSpy();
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
      </div>
    );
  }

  try {
    const view = render(<ResizeHarness />);
    const workspace = view.getByTestId("workspace");
    const resizeButton = view.getByRole("button", { name: "Resize left" });
    workspace.getBoundingClientRect = () => workspaceRect(1400);

    await waitFor(() => {
      assert.ok(localStorageSetItem.setItemCalls > 0);
    });
    localStorageSetItem.reset();

    act(() => {
      latestLayout?.startResize("left", {
        clientX: 500,
        currentTarget: resizeButton,
        pointerId: 41,
        preventDefault: () => {},
      } as ReactPointerEvent<HTMLButtonElement>);
    });

    await waitFor(() => {
      assert.equal(latestLayout?.resizingTarget, "left");
    });
    const renderCountAfterPointerDown = renderCount;

    act(() => {
      window.dispatchEvent(
        new PointerEvent("pointermove", {
          clientX: 580,
          pointerId: 41,
        }),
      );
    });

    await act(async () => {
      await new Promise((resolve) => setTimeout(resolve, 0));
    });

    assert.equal(renderCount, renderCountAfterPointerDown);
    assert.equal(localStorageSetItem.setItemCalls, 0);
    assert.equal(
      workspace.style.getPropertyValue("--workspace-left-width"),
      "400px",
    );

    act(() => {
      window.dispatchEvent(
        new PointerEvent("pointerup", {
          clientX: 580,
          pointerId: 41,
        }),
      );
    });

    await waitFor(() => {
      assert.equal(latestLayout?.resizingTarget, null);
      assert.ok(localStorageSetItem.setItemCalls > 0);
    });

    assert.ok(renderCount > renderCountAfterPointerDown);
    assert.equal(pointerCapture.releasePointerCaptureCalls, 1);
  } finally {
    pointerCapture.restore();
    localStorageSetItem.restore();
  }
});

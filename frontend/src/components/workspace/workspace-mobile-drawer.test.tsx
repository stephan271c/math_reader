import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import test from "node:test";
import { useCallback, useState } from "react";
import { render, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";

import { OverlayPortalContainerContext } from "@/components/ui/overlay-portal";

import { WorkspaceMobileDrawer } from "./workspace-mobile-drawer";

function WorkspaceMobileDrawerHarness() {
  const [open, setOpen] = useState(false);

  return (
    <>
      <button type="button" onClick={() => setOpen(true)}>
        Open drawer
      </button>
      <WorkspaceMobileDrawer
        closeLabel="Close drawer"
        isDesktop={false}
        mobileChrome="title-only"
        onClose={() => setOpen(false)}
        open={open}
        side="left"
        title="Fallback drawer"
        titleId="fallback-drawer-title"
      >
        <p>No focusable controls</p>
      </WorkspaceMobileDrawer>
    </>
  );
}

function RerenderingDrawerHarness({ revision }: { revision: number }) {
  const [open, setOpen] = useState(false);

  return (
    <>
      <button type="button" onClick={() => setOpen(true)}>
        Open drawer
      </button>
      <span data-testid="revision">{revision}</span>
      <WorkspaceMobileDrawer
        closeLabel="Close drawer"
        isDesktop={false}
        mobileChrome="title-only"
        onClose={() => setOpen(false)}
        open={open}
        side="left"
        title="Rerender drawer"
        titleId="rerender-drawer-title"
      >
        <button type="button">First drawer action</button>
        <button type="button">Second drawer action</button>
      </WorkspaceMobileDrawer>
    </>
  );
}

function RerenderingDrawerWithOverlayHarness({
  revision,
}: {
  revision: number;
}) {
  const [open, setOpen] = useState(false);
  const [overlayPortalContainer, setOverlayPortalContainer] =
    useState<HTMLElement | null>(null);
  const setOverlayPortalRef = useCallback((element: HTMLDivElement | null) => {
    setOverlayPortalContainer(element);
  }, []);

  return (
    <OverlayPortalContainerContext.Provider value={overlayPortalContainer}>
      <button type="button" onClick={() => setOpen(true)}>
        Open drawer
      </button>
      <span data-testid="revision">{revision}</span>
      <WorkspaceMobileDrawer
        closeLabel="Close drawer"
        isDesktop={false}
        mobileChrome="title-only"
        onClose={() => setOpen(false)}
        open={open}
        side="left"
        title="Overlay drawer"
        titleId="overlay-drawer-title"
      >
        <button type="button">Drawer action</button>
      </WorkspaceMobileDrawer>
      <div data-testid="overlay-portal-container" ref={setOverlayPortalRef}>
        {open && <button type="button">Nested overlay action</button>}
      </div>
    </OverlayPortalContainerContext.Provider>
  );
}

test("workspace mobile drawer focuses the container when no focusable children exist", async () => {
  const user = userEvent.setup();
  const view = render(<WorkspaceMobileDrawerHarness />);

  await user.click(view.getByRole("button", { name: "Open drawer" }));

  const drawer = view.getByRole("dialog", { name: "Fallback drawer" });
  await waitFor(() => {
    assert.equal(document.activeElement, drawer);
  });

  await user.tab();
  assert.equal(document.activeElement, drawer);

  await user.keyboard("{Escape}");

  await waitFor(() => {
    assert.equal(view.queryByRole("dialog", { name: "Fallback drawer" }), null);
  });
});

test("workspace mobile drawer keeps drawer focus when parent rerenders", async () => {
  const user = userEvent.setup();
  const view = render(<RerenderingDrawerHarness revision={0} />);

  await user.click(view.getByRole("button", { name: "Open drawer" }));

  const secondDrawerAction = view.getByRole("button", {
    name: "Second drawer action",
  });
  secondDrawerAction.focus();
  assert.equal(document.activeElement, secondDrawerAction);

  view.rerender(<RerenderingDrawerHarness revision={1} />);

  await waitFor(() => {
    assert.equal(document.activeElement, secondDrawerAction);
  });
});

test("workspace mobile drawer keeps nested overlay focus when parent rerenders", async () => {
  const user = userEvent.setup();
  const view = render(<RerenderingDrawerWithOverlayHarness revision={0} />);

  await user.click(view.getByRole("button", { name: "Open drawer" }));

  const overlayPortalContainer = view.getByTestId("overlay-portal-container");
  const nestedOverlayAction = view.getByRole("button", {
    name: "Nested overlay action",
  });
  assert.ok(overlayPortalContainer.contains(nestedOverlayAction));

  nestedOverlayAction.focus();
  await waitFor(() => {
    assert.equal(document.activeElement, nestedOverlayAction);
  });

  view.rerender(<RerenderingDrawerWithOverlayHarness revision={1} />);

  await waitFor(() => {
    assert.equal(document.activeElement, nestedOverlayAction);
  });
});

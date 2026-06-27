import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import test from "node:test";
import { type ReactNode, useCallback, useEffect, useState } from "react";
import { act, render, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";

import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogTitle,
} from "@/components/ui/dialog";
import { OverlayPortalContainerContext } from "@/components/ui/overlay-portal";

import { ReaderWorkspaceShell } from "./reader-workspace-shell";

function installMatchMedia(matches: boolean) {
  const originalMatchMedia = window.matchMedia;
  const matchMedia = (query: string): MediaQueryList =>
    ({
      matches,
      media: query,
      onchange: null,
      addEventListener: () => {},
      removeEventListener: () => {},
      addListener: () => {},
      removeListener: () => {},
      dispatchEvent: () => true,
    }) as MediaQueryList;

  Object.defineProperty(window, "matchMedia", {
    configurable: true,
    value: matchMedia,
  });

  return () => {
    Object.defineProperty(window, "matchMedia", {
      configurable: true,
      value: originalMatchMedia,
    });
  };
}

function installControllableMatchMedia(initialMatches: boolean) {
  const originalMatchMedia = window.matchMedia;
  let matches = initialMatches;
  const listeners = new Set<(event: MediaQueryListEvent) => void>();
  const query = "(min-width: 1024px)";
  const mediaQuery = {
    get matches() {
      return matches;
    },
    media: query,
    onchange: null,
    addEventListener: (
      eventName: string,
      listener: (event: MediaQueryListEvent) => void,
    ) => {
      if (eventName === "change") listeners.add(listener);
    },
    removeEventListener: (
      eventName: string,
      listener: (event: MediaQueryListEvent) => void,
    ) => {
      if (eventName === "change") listeners.delete(listener);
    },
    addListener: (listener: (event: MediaQueryListEvent) => void) => {
      listeners.add(listener);
    },
    removeListener: (listener: (event: MediaQueryListEvent) => void) => {
      listeners.delete(listener);
    },
    dispatchEvent: () => true,
  } as MediaQueryList;

  Object.defineProperty(window, "matchMedia", {
    configurable: true,
    value: () => mediaQuery,
  });

  return {
    restore: () => {
      Object.defineProperty(window, "matchMedia", {
        configurable: true,
        value: originalMatchMedia,
      });
    },
    setMatches: (nextMatches: boolean) => {
      matches = nextMatches;
      const event = { matches, media: query } as MediaQueryListEvent;
      for (const listener of listeners) listener(event);
    },
  };
}

function ReaderWorkspaceShellHarness({
  onChatMount,
  onNavigationMount,
}: {
  onChatMount: () => void;
  onNavigationMount: () => void;
}) {
  const [chatMobileOpen, setChatMobileOpen] = useState(false);
  const [navigationMobileOpen, setNavigationMobileOpen] = useState(false);
  const [leftPanelCollapsed, setLeftPanelCollapsed] = useState(false);

  return (
    <ReaderWorkspaceShell
      activeDocumentLabel="A document"
      activeProjectLabel="A project"
      center={
        <div data-testid="center-owner">
          PDF center
          <button type="button">Center action</button>
        </div>
      }
      chat={<ChatOwner onMount={onChatMount} />}
      chatMobileOpen={chatMobileOpen}
      leftPanelCollapsed={leftPanelCollapsed}
      navigation={
        <NavigationOwner
          onMount={onNavigationMount}
          onNavigate={() => setNavigationMobileOpen(false)}
        />
      }
      navigationMobileOpen={navigationMobileOpen}
      resizingTarget={null}
      onAdjustLeftPanelWidth={() => {}}
      onAdjustRightPanelWidth={() => {}}
      onChatMobileOpenChange={setChatMobileOpen}
      onCollapseNavigation={() => setLeftPanelCollapsed(true)}
      onExpandNavigation={() => setLeftPanelCollapsed(false)}
      onNavigationMobileOpenChange={setNavigationMobileOpen}
      onStartResize={() => {}}
    />
  );
}

function ReaderWorkspaceShellOverlayHarness({
  navigation,
}: {
  navigation: ReactNode;
}) {
  const [chatMobileOpen, setChatMobileOpen] = useState(false);
  const [navigationMobileOpen, setNavigationMobileOpen] = useState(false);
  const [overlayPortalContainer, setOverlayPortalContainer] =
    useState<HTMLElement | null>(null);
  const setOverlayPortalRef = useCallback((element: HTMLDivElement | null) => {
    setOverlayPortalContainer(element);
  }, []);

  return (
    <OverlayPortalContainerContext.Provider value={overlayPortalContainer}>
      <ReaderWorkspaceShell
        activeDocumentLabel="A document"
        activeProjectLabel="A project"
        center={
          <div>
            PDF center
            <button type="button">Center action</button>
          </div>
        }
        chat={
          <div>
            Chat owner
            <button type="button">Send chat message</button>
          </div>
        }
        chatMobileOpen={chatMobileOpen}
        leftPanelCollapsed={false}
        navigation={navigation}
        navigationMobileOpen={navigationMobileOpen}
        resizingTarget={null}
        onAdjustLeftPanelWidth={() => {}}
        onAdjustRightPanelWidth={() => {}}
        onChatMobileOpenChange={setChatMobileOpen}
        onCollapseNavigation={() => {}}
        onExpandNavigation={() => {}}
        onNavigationMobileOpenChange={setNavigationMobileOpen}
        onStartResize={() => {}}
      />
      <div data-testid="overlay-portal-container" ref={setOverlayPortalRef} />
    </OverlayPortalContainerContext.Provider>
  );
}

function ChatOwner({ onMount }: { onMount: () => void }) {
  useEffect(() => {
    onMount();
  }, [onMount]);

  return (
    <div data-testid="chat-owner">
      Chat owner
      <button type="button">Send chat message</button>
    </div>
  );
}

function NavigationOwner({
  onMount,
  onNavigate,
}: {
  onMount: () => void;
  onNavigate: () => void;
}) {
  useEffect(() => {
    onMount();
  }, [onMount]);

  return (
    <div data-testid="navigation-owner">
      Navigation owner
      <button type="button" onClick={onNavigate}>
        Select thread
      </button>
    </div>
  );
}

function NavigationWithNestedDialog() {
  const [open, setOpen] = useState(false);

  return (
    <div data-testid="navigation-owner">
      Navigation owner
      <button type="button" onClick={() => setOpen(true)}>
        Open nested navigation dialog
      </button>
      <Dialog open={open} onOpenChange={setOpen}>
        <DialogContent>
          <DialogTitle>Delete thread?</DialogTitle>
          <DialogDescription>
            Confirm deleting a thread from the mobile navigation drawer.
          </DialogDescription>
          <button type="button">Nested dialog action</button>
        </DialogContent>
      </Dialog>
    </div>
  );
}

test("reader workspace shell keeps one mounted owner while opening mobile drawers", async () => {
  const user = userEvent.setup();
  let chatMounts = 0;
  let navigationMounts = 0;
  const view = render(
    <ReaderWorkspaceShellHarness
      onChatMount={() => {
        chatMounts += 1;
      }}
      onNavigationMount={() => {
        navigationMounts += 1;
      }}
    />,
  );

  assert.equal(chatMounts, 1);
  assert.equal(navigationMounts, 1);
  assert.equal(view.queryAllByTestId("chat-owner").length, 1);
  assert.equal(view.queryAllByTestId("navigation-owner").length, 1);

  await user.click(view.getByRole("button", { name: "Open navigation panel" }));

  assert.ok(view.getByRole("dialog", { name: "Navigation" }));
  assert.equal(chatMounts, 1);
  assert.equal(navigationMounts, 1);
  assert.equal(view.queryAllByTestId("chat-owner").length, 1);
  assert.equal(view.queryAllByTestId("navigation-owner").length, 1);

  await user.click(view.getByRole("button", { name: "Select thread" }));

  assert.equal(view.queryByRole("dialog", { name: "Navigation" }), null);
  assert.equal(navigationMounts, 1);
  assert.equal(view.queryAllByTestId("navigation-owner").length, 1);

  await user.click(view.getByRole("button", { name: "Open chat panel" }));

  assert.ok(view.getByRole("dialog", { name: "Chat" }));
  assert.equal(chatMounts, 1);
  assert.equal(navigationMounts, 1);
  assert.equal(view.queryAllByTestId("chat-owner").length, 1);
  assert.equal(view.queryAllByTestId("navigation-owner").length, 1);
});

test("reader workspace shell hides closed mobile drawers from role queries", async () => {
  const user = userEvent.setup();
  const view = render(
    <ReaderWorkspaceShellHarness
      onChatMount={() => {}}
      onNavigationMount={() => {}}
    />,
  );

  assert.equal(view.queryByRole("dialog", { name: "Navigation" }), null);
  assert.equal(view.queryByRole("dialog", { name: "Chat" }), null);
  assert.equal(view.queryByRole("button", { name: "Select thread" }), null);
  assert.equal(view.queryByRole("button", { name: "Send chat message" }), null);
  assert.equal(view.queryAllByTestId("navigation-owner").length, 1);
  assert.equal(view.queryAllByTestId("chat-owner").length, 1);

  await user.click(view.getByRole("button", { name: "Open navigation panel" }));

  assert.ok(view.getByRole("dialog", { name: "Navigation" }));
  assert.ok(view.getByRole("button", { name: "Select thread" }));
  assert.equal(view.queryByRole("dialog", { name: "Chat" }), null);
  assert.equal(view.queryByRole("button", { name: "Send chat message" }), null);
});

test("reader workspace shell closes mobile drawers with Escape and outside click", async () => {
  const user = userEvent.setup();
  const view = render(
    <ReaderWorkspaceShellHarness
      onChatMount={() => {}}
      onNavigationMount={() => {}}
    />,
  );
  const openNavigationButton = view.getByRole("button", {
    name: "Open navigation panel",
  });

  await user.click(openNavigationButton);

  const closeNavigationButton = view.getByRole("button", {
    name: "Close navigation panel",
  });
  await waitFor(() => {
    assert.equal(document.activeElement, closeNavigationButton);
  });

  await user.keyboard("{Escape}");

  await waitFor(() => {
    assert.equal(view.queryByRole("dialog", { name: "Navigation" }), null);
  });
  await waitFor(() => {
    assert.equal(document.activeElement, openNavigationButton);
  });

  await user.click(openNavigationButton);
  assert.ok(view.getByRole("dialog", { name: "Navigation" }));

  await user.click(view.getByTestId("workspace-drawer-backdrop"));

  await waitFor(() => {
    assert.equal(view.queryByRole("dialog", { name: "Navigation" }), null);
  });
});

test("reader workspace shell traps mobile drawer focus and restores it on close", async () => {
  const user = userEvent.setup();
  const view = render(
    <ReaderWorkspaceShellHarness
      onChatMount={() => {}}
      onNavigationMount={() => {}}
    />,
  );
  const centerAction = view.getByRole("button", { name: "Center action" });
  const openChatButton = view.getByRole("button", { name: "Open chat panel" });

  await user.click(openChatButton);

  const closeChatButton = view.getByRole("button", {
    name: "Close chat panel",
  });
  const sendChatButton = view.getByRole("button", {
    name: "Send chat message",
  });
  await waitFor(() => {
    assert.equal(document.activeElement, closeChatButton);
  });

  centerAction.focus();

  await waitFor(() => {
    assert.equal(document.activeElement, closeChatButton);
  });

  await user.tab({ shift: true });
  assert.equal(document.activeElement, sendChatButton);

  await user.tab();
  assert.equal(document.activeElement, closeChatButton);

  await user.keyboard("{Escape}");

  await waitFor(() => {
    assert.equal(view.queryByRole("dialog", { name: "Chat" }), null);
  });
  await waitFor(() => {
    assert.equal(document.activeElement, openChatButton);
  });
});

test("reader workspace shell hides the mobile header wrapper from desktop grid layout", () => {
  const restoreMatchMedia = installMatchMedia(true);
  try {
    const view = render(
      <ReaderWorkspaceShellHarness
        onChatMount={() => {}}
        onNavigationMount={() => {}}
      />,
    );

    const mobileHeaderSlot = view.getByTestId("mobile-workspace-header-slot");
    const rootChildren = Array.from(view.container.children);

    assert.ok(mobileHeaderSlot.classList.contains("lg:hidden"));
    assert.equal(rootChildren[0], mobileHeaderSlot);
    assert.equal(rootChildren[1]?.tagName, "ASIDE");
  } finally {
    restoreMatchMedia();
  }
});

test("reader workspace shell changes viewport without remounting drawer owners", async () => {
  const { restore, setMatches } = installControllableMatchMedia(false);
  try {
    const user = userEvent.setup();
    let chatMounts = 0;
    let navigationMounts = 0;
    const view = render(
      <ReaderWorkspaceShellHarness
        onChatMount={() => {
          chatMounts += 1;
        }}
        onNavigationMount={() => {
          navigationMounts += 1;
        }}
      />,
    );

    await user.click(
      view.getByRole("button", { name: "Open navigation panel" }),
    );

    assert.ok(view.getByRole("dialog", { name: "Navigation" }));

    act(() => {
      setMatches(true);
    });

    await waitFor(() => {
      assert.equal(view.queryByRole("dialog", { name: "Navigation" }), null);
    });
    assert.equal(view.queryByTestId("workspace-drawer-backdrop"), null);
    assert.equal(chatMounts, 1);
    assert.equal(navigationMounts, 1);
    assert.equal(view.queryAllByTestId("chat-owner").length, 1);
    assert.equal(view.queryAllByTestId("navigation-owner").length, 1);

    act(() => {
      setMatches(false);
    });

    await waitFor(() => {
      assert.ok(view.getByRole("dialog", { name: "Navigation" }));
    });
    assert.equal(chatMounts, 1);
    assert.equal(navigationMounts, 1);
  } finally {
    restore();
  }
});

test("reader workspace shell allows nested navigation dialogs to keep portal focus", async () => {
  const user = userEvent.setup();
  const view = render(
    <ReaderWorkspaceShellOverlayHarness
      navigation={<NavigationWithNestedDialog />}
    />,
  );

  await user.click(view.getByRole("button", { name: "Open navigation panel" }));
  await user.click(
    view.getByRole("button", { name: "Open nested navigation dialog" }),
  );

  const dialog = await view.findByRole("dialog", { name: "Delete thread?" });
  const overlayPortalContainer = view.getByTestId("overlay-portal-container");
  assert.ok(overlayPortalContainer.contains(dialog));

  const nestedAction = view.getByRole("button", {
    name: "Nested dialog action",
  });
  nestedAction.focus();

  await waitFor(() => {
    assert.equal(document.activeElement, nestedAction);
  });
});

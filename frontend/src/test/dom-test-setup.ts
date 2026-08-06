import { after, afterEach } from "node:test";
import { cleanup } from "@testing-library/react";
import { JSDOM } from "jsdom";

import { guardedFetch } from "@/test/fetch-guard";

declare global {
  var IS_REACT_ACT_ENVIRONMENT: boolean | undefined;
}

const dom = new JSDOM(
  "<!doctype html><html><head></head><body></body></html>",
  {
    url: "http://localhost/",
  },
);
const { window } = dom;

type GlobalInstallKey =
  | "window"
  | "location"
  | "document"
  | "navigator"
  | "HTMLElement"
  | "HTMLButtonElement"
  | "HTMLFormElement"
  | "HTMLInputElement"
  | "HTMLSelectElement"
  | "SVGElement"
  | "Element"
  | "Node"
  | "NodeFilter"
  | "DocumentFragment"
  | "Event"
  | "FocusEvent"
  | "KeyboardEvent"
  | "MouseEvent"
  | "CustomEvent"
  | "MutationObserver"
  | "DOMRect"
  | "File"
  | "Blob"
  | "localStorage"
  | "sessionStorage"
  | "fetch"
  | "getComputedStyle"
  | "PointerEvent"
  | "requestAnimationFrame"
  | "cancelAnimationFrame"
  | "ResizeObserver"
  | "MessageChannel"
  | "IS_REACT_ACT_ENVIRONMENT";

type CapturedDescriptor = PropertyDescriptor | undefined;

const capturedDescriptors = new Map<
  object,
  Map<PropertyKey, CapturedDescriptor>
>();
const capturedProperties: Array<{ target: object; key: PropertyKey }> = [];
const activeAnimationFrames = new Set<number>();
const resizeObserverState = new WeakMap<ResizeObserver, Set<Element>>();
const activeResizeObservers = new Set<ResizeObserver>();
const noopAttachEvent = () => {};
const noopDetachEvent = () => {};
let domEnvironmentClosed = false;

function captureDescriptor(target: object, key: PropertyKey) {
  let targetDescriptors = capturedDescriptors.get(target);
  if (!targetDescriptors) {
    targetDescriptors = new Map();
    capturedDescriptors.set(target, targetDescriptors);
  }
  if (targetDescriptors.has(key)) {
    return;
  }
  targetDescriptors.set(key, Object.getOwnPropertyDescriptor(target, key));
  capturedProperties.push({ target, key });
}

function defineOwnedProperty(
  target: object,
  key: PropertyKey,
  descriptor: PropertyDescriptor,
) {
  captureDescriptor(target, key);
  Object.defineProperty(target, key, {
    configurable: true,
    ...descriptor,
  });
}

function installGlobal<K extends GlobalInstallKey>(name: K, value: unknown) {
  defineOwnedProperty(globalThis, name, {
    value,
    writable: true,
  });
}

function restoreOwnedProperties() {
  for (let index = capturedProperties.length - 1; index >= 0; index -= 1) {
    const { target, key } = capturedProperties[index];
    const descriptor = capturedDescriptors.get(target)?.get(key);
    if (descriptor) {
      Object.defineProperty(target, key, descriptor);
    } else {
      delete (target as Record<PropertyKey, unknown>)[key];
    }
  }

  capturedProperties.length = 0;
  capturedDescriptors.clear();
}

function resetBrowserState() {
  window.document.body.replaceChildren();
  window.document.head.replaceChildren();
  clearCookies();
  window.localStorage.clear();
  window.sessionStorage.clear();
}

function clearCookies() {
  for (const cookie of window.document.cookie.split(";")) {
    const cookieName = cookie.split("=")[0]?.trim();
    if (!cookieName) {
      continue;
    }
    window.document.cookie = `${cookieName}=; expires=Thu, 01 Jan 1970 00:00:00 GMT; path=/`;
  }
}

function clearOwnedAnimationFrames() {
  for (const handle of activeAnimationFrames) {
    window.clearTimeout(handle);
  }
  activeAnimationFrames.clear();
}

function installAnimationFrameFallback() {
  if (
    typeof window.requestAnimationFrame === "function" &&
    typeof window.cancelAnimationFrame === "function"
  ) {
    return;
  }

  defineOwnedProperty(window, "requestAnimationFrame", {
    value: (callback: FrameRequestCallback) => {
      const handle = window.setTimeout(() => {
        activeAnimationFrames.delete(handle);
        callback(window.performance.now());
      }, 0);
      activeAnimationFrames.add(handle);
      return handle;
    },
    writable: true,
  });
  defineOwnedProperty(window, "cancelAnimationFrame", {
    value: (handle: number) => {
      activeAnimationFrames.delete(handle);
      window.clearTimeout(handle);
    },
    writable: true,
  });
}

function installPointerEventFallback() {
  if (window.PointerEvent) {
    return;
  }

  // @testing-library/user-event and the Radix switch path in switch.test.ts
  // dispatch pointer events; jsdom does not expose a PointerEvent constructor.
  defineOwnedProperty(window, "PointerEvent", {
    value: window.MouseEvent,
    writable: true,
  });
}

class TestResizeObserver implements ResizeObserver {
  readonly #callback: ResizeObserverCallback;

  constructor(callback: ResizeObserverCallback) {
    this.#callback = callback;
    resizeObserverState.set(this, new Set());
    activeResizeObservers.add(this);
  }

  disconnect() {
    resizeObserverState.get(this)?.clear();
    activeResizeObservers.delete(this);
  }

  observe(target: Element) {
    resizeObserverState.get(this)?.add(target);
  }

  unobserve(target: Element) {
    resizeObserverState.get(this)?.delete(target);
  }

  trigger(target: Element, rect: ResizeTriggerRect = {}) {
    this.#callback([createResizeObserverEntry(target, rect)], this);
  }
}

type ResizeTriggerRect = Partial<
  Pick<
    DOMRectReadOnly,
    "x" | "y" | "width" | "height" | "top" | "right" | "bottom" | "left"
  >
>;

function installResizeObserverFake() {
  defineOwnedProperty(window, "ResizeObserver", {
    value: TestResizeObserver,
    writable: true,
  });
}

function resetResizeObserverFake() {
  for (const observer of activeResizeObservers) {
    resizeObserverState.get(observer)?.clear();
  }
  activeResizeObservers.clear();
}

function createResizeObserverEntry(
  target: Element,
  rect: ResizeTriggerRect,
): ResizeObserverEntry {
  const contentRect = window.DOMRect.fromRect({
    height: rect.height ?? 0,
    width: rect.width ?? 0,
    x: rect.x ?? rect.left ?? 0,
    y: rect.y ?? rect.top ?? 0,
  });
  const size = {
    blockSize: contentRect.height,
    inlineSize: contentRect.width,
  };

  return {
    borderBoxSize: [size],
    contentBoxSize: [size],
    contentRect,
    devicePixelContentBoxSize: [size],
    target,
  } as ResizeObserverEntry;
}

function installReactInputEventFallbacks() {
  const prototype = window.HTMLElement.prototype;

  // React 19's input value-change polyfill calls these IE-era methods during
  // jsdom focus/input paths; navigation-sidebar.test.ts exercises that contract.
  if (!("attachEvent" in prototype)) {
    defineOwnedProperty(prototype, "attachEvent", {
      value: noopAttachEvent,
      writable: true,
    });
  }
  if (!("detachEvent" in prototype)) {
    defineOwnedProperty(prototype, "detachEvent", {
      value: noopDetachEvent,
      writable: true,
    });
  }
}

function installScrollToFallback() {
  const prototype = window.HTMLElement.prototype;
  if (typeof prototype.scrollTo === "function") {
    return;
  }
  defineOwnedProperty(prototype, "scrollTo", {
    value: () => undefined,
    writable: true,
  });
}

function installMatchMediaFallback() {
  if (typeof window.matchMedia === "function") {
    return;
  }
  defineOwnedProperty(window, "matchMedia", {
    value: (query: string) => ({
      addEventListener: () => undefined,
      addListener: () => undefined,
      dispatchEvent: () => true,
      matches: false,
      media: query,
      onchange: null,
      removeEventListener: () => undefined,
      removeListener: () => undefined,
    }),
    writable: true,
  });
}

function installDomEnvironment() {
  installGlobal("MessageChannel", undefined);
  installPointerEventFallback();
  installAnimationFrameFallback();
  installMatchMediaFallback();
  installResizeObserverFake();

  installGlobal("window", window);
  installGlobal("location", window.location);
  installGlobal("document", window.document);
  installGlobal("navigator", window.navigator);
  installGlobal("HTMLElement", window.HTMLElement);
  installGlobal("HTMLButtonElement", window.HTMLButtonElement);
  installGlobal("HTMLFormElement", window.HTMLFormElement);
  installGlobal("HTMLInputElement", window.HTMLInputElement);
  installGlobal("HTMLSelectElement", window.HTMLSelectElement);
  installGlobal("SVGElement", window.SVGElement);
  installGlobal("Element", window.Element);
  installGlobal("Node", window.Node);
  installGlobal("NodeFilter", window.NodeFilter);
  installGlobal("DocumentFragment", window.DocumentFragment);
  installGlobal("Event", window.Event);
  installGlobal("FocusEvent", window.FocusEvent);
  installGlobal("KeyboardEvent", window.KeyboardEvent);
  installGlobal("MouseEvent", window.MouseEvent);
  installGlobal("CustomEvent", window.CustomEvent);
  installGlobal("MutationObserver", window.MutationObserver);
  installGlobal("DOMRect", window.DOMRect);
  installGlobal("File", window.File);
  installGlobal("Blob", window.Blob);
  installGlobal("localStorage", window.localStorage);
  installGlobal("sessionStorage", window.sessionStorage);
  installGlobal("fetch", guardedFetch);
  installGlobal("getComputedStyle", window.getComputedStyle.bind(window));
  installGlobal("PointerEvent", window.PointerEvent);
  installGlobal(
    "requestAnimationFrame",
    window.requestAnimationFrame.bind(window),
  );
  installGlobal(
    "cancelAnimationFrame",
    window.cancelAnimationFrame.bind(window),
  );
  installGlobal("ResizeObserver", window.ResizeObserver);
  installGlobal("IS_REACT_ACT_ENVIRONMENT", true);

  installReactInputEventFallbacks();
  installScrollToFallback();
}

function teardownDomEnvironment() {
  cleanup();
  clearOwnedAnimationFrames();
  resetResizeObserverFake();
  resetBrowserState();
  restoreOwnedProperties();
}

function resetDomEnvironment() {
  if (domEnvironmentClosed) {
    return;
  }

  teardownDomEnvironment();
  installDomEnvironment();
}

function closeDomEnvironment() {
  if (domEnvironmentClosed) {
    return;
  }

  domEnvironmentClosed = true;
  try {
    teardownDomEnvironment();
  } finally {
    dom.window.close();
  }
}

export function observedResizeElements(
  observer: ResizeObserver,
): readonly Element[] {
  return Array.from(resizeObserverState.get(observer) ?? []);
}

export function triggerResize(target: Element, rect: ResizeTriggerRect = {}) {
  for (const observer of activeResizeObservers) {
    if (resizeObserverState.get(observer)?.has(target)) {
      (observer as TestResizeObserver).trigger(target, rect);
    }
  }
}

installDomEnvironment();

afterEach(() => {
  resetDomEnvironment();
});

after(() => {
  closeDomEnvironment();
});

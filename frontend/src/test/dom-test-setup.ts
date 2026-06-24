import { afterEach } from "node:test";
import { cleanup } from "@testing-library/react";
import { JSDOM } from "jsdom";

declare global {
  // eslint-disable-next-line no-var
  var IS_REACT_ACT_ENVIRONMENT: boolean | undefined;
}

const dom = new JSDOM("<!doctype html><html><body></body></html>", {
  url: "http://localhost/",
});
const { window } = dom;

function installGlobal(name: string, value: unknown) {
  Object.defineProperty(globalThis, name, {
    configurable: true,
    value,
    writable: true,
  });
}

installGlobal("window", window);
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
installGlobal("getComputedStyle", window.getComputedStyle.bind(window));

if (!window.PointerEvent) {
  Object.defineProperty(window, "PointerEvent", {
    configurable: true,
    value: window.MouseEvent,
  });
}
installGlobal("PointerEvent", window.PointerEvent);

if (!window.requestAnimationFrame) {
  Object.defineProperty(window, "requestAnimationFrame", {
    configurable: true,
    value: (callback: FrameRequestCallback) =>
      window.setTimeout(() => callback(window.performance.now()), 0),
  });
}
if (!window.cancelAnimationFrame) {
  Object.defineProperty(window, "cancelAnimationFrame", {
    configurable: true,
    value: (handle: number) => window.clearTimeout(handle),
  });
}
installGlobal(
  "requestAnimationFrame",
  window.requestAnimationFrame.bind(window),
);
installGlobal("cancelAnimationFrame", window.cancelAnimationFrame.bind(window));

if (!("ResizeObserver" in window)) {
  class TestResizeObserver {
    disconnect() {}
    observe() {}
    unobserve() {}
  }
  Object.defineProperty(window, "ResizeObserver", {
    configurable: true,
    value: TestResizeObserver,
  });
}
installGlobal("ResizeObserver", window.ResizeObserver);

if (!window.HTMLElement.prototype.scrollIntoView) {
  window.HTMLElement.prototype.scrollIntoView = () => {};
}
if (!window.HTMLElement.prototype.hasPointerCapture) {
  window.HTMLElement.prototype.hasPointerCapture = () => false;
}
if (!window.HTMLElement.prototype.releasePointerCapture) {
  window.HTMLElement.prototype.releasePointerCapture = () => {};
}
if (!("attachEvent" in window.HTMLElement.prototype)) {
  Object.defineProperty(window.HTMLElement.prototype, "attachEvent", {
    configurable: true,
    value: () => {},
  });
}
if (!("detachEvent" in window.HTMLElement.prototype)) {
  Object.defineProperty(window.HTMLElement.prototype, "detachEvent", {
    configurable: true,
    value: () => {},
  });
}

globalThis.IS_REACT_ACT_ENVIRONMENT = true;

afterEach(() => {
  cleanup();
});

import { observedResizeElements, triggerResize } from "@/test/dom-test-setup";
import { guardedFetch } from "@/test/fetch-guard";

import assert from "node:assert/strict";
import test from "node:test";

const baselineResizeObserver = globalThis.ResizeObserver;
const baselineAttachEvent = (
  HTMLElement.prototype as HTMLElement & { attachEvent?: unknown }
).attachEvent;
const baselineDetachEvent = (
  HTMLElement.prototype as HTMLElement & { detachEvent?: unknown }
).detachEvent;

test("DOM setup installs required browser globals", () => {
  assert.ok(window);
  assert.ok(document);
  assert.ok(navigator);
  assert.equal(globalThis.window === window, true);
  assert.equal(globalThis.document === window.document, true);
  assert.equal(globalThis.HTMLElement === window.HTMLElement, true);
  assert.equal(globalThis.PointerEvent === window.PointerEvent, true);
  assert.equal(typeof globalThis.requestAnimationFrame, "function");
  assert.equal(typeof globalThis.cancelAnimationFrame, "function");
  assert.equal(typeof globalThis.ResizeObserver, "function");
  assert.equal(globalThis.fetch, guardedFetch);
  assert.equal(globalThis.IS_REACT_ACT_ENVIRONMENT, true);
});

test("DOM setup-owned globals and retained prototypes can be overridden in a test", () => {
  class SentinelResizeObserver {
    disconnect() {}
    observe() {}
    unobserve() {}
  }
  const sentinelAttachEvent = () => {};
  const sentinelDetachEvent = () => {};

  Object.defineProperty(globalThis, "ResizeObserver", {
    configurable: true,
    value: SentinelResizeObserver,
    writable: true,
  });
  Object.defineProperty(HTMLElement.prototype, "attachEvent", {
    configurable: true,
    value: sentinelAttachEvent,
    writable: true,
  });
  Object.defineProperty(HTMLElement.prototype, "detachEvent", {
    configurable: true,
    value: sentinelDetachEvent,
    writable: true,
  });

  assert.equal(globalThis.ResizeObserver, SentinelResizeObserver);
  assert.equal(
    (HTMLElement.prototype as HTMLElement & { attachEvent?: unknown })
      .attachEvent,
    sentinelAttachEvent,
  );
  assert.equal(
    (HTMLElement.prototype as HTMLElement & { detachEvent?: unknown })
      .detachEvent,
    sentinelDetachEvent,
  );
});

test("DOM setup-owned globals and retained prototypes are reset for the next test", () => {
  assert.equal(globalThis.ResizeObserver, baselineResizeObserver);
  assert.equal(
    (HTMLElement.prototype as HTMLElement & { attachEvent?: unknown })
      .attachEvent,
    baselineAttachEvent,
  );
  assert.equal(
    (HTMLElement.prototype as HTMLElement & { detachEvent?: unknown })
      .detachEvent,
    baselineDetachEvent,
  );
});

test("DOM setup resets document, cookies, and storage after a test", () => {
  document.body.innerHTML = "<main>leaked body</main>";
  document.head.innerHTML = "<title>leaked head</title>";
  document.cookie = "leaked_cookie=true";
  localStorage.setItem("leaked-local", "true");
  sessionStorage.setItem("leaked-session", "true");

  assert.equal(document.body.textContent, "leaked body");
  assert.equal(
    document.head.querySelector("title")?.textContent,
    "leaked head",
  );
  assert.equal(document.cookie, "leaked_cookie=true");
  assert.equal(localStorage.getItem("leaked-local"), "true");
  assert.equal(sessionStorage.getItem("leaked-session"), "true");
});

test("DOM setup starts the next test with empty browser state", () => {
  assert.equal(document.body.innerHTML, "");
  assert.equal(document.head.innerHTML, "");
  assert.equal(document.cookie, "");
  assert.equal(localStorage.getItem("leaked-local"), null);
  assert.equal(sessionStorage.getItem("leaked-session"), null);
});

test("ResizeObserver fake records elements and triggers callbacks", () => {
  const target = document.createElement("div");
  const observedRects: DOMRectReadOnly[] = [];
  const observer = new ResizeObserver((entries) => {
    observedRects.push(entries[0].contentRect);
  });

  observer.observe(target);

  const observedElements = observedResizeElements(observer);
  assert.equal(observedElements.length, 1);
  assert.equal(observedElements[0] === target, true);

  triggerResize(target, { height: 20, width: 10 });

  assert.equal(observedRects.length, 1);
  assert.equal(observedRects[0].width, 10);
  assert.equal(observedRects[0].height, 20);

  observer.unobserve(target);
  assert.equal(observedResizeElements(observer).length, 0);
});

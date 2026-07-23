import assert from "node:assert/strict";
import test from "node:test";
import type {
  LoadFnOutput,
  LoadHookContext,
  ResolveFnOutput,
  ResolveHookContext,
} from "node:module";

import {
  createTestModuleHooks,
  ensureCssModuleHooks,
  registerTestModuleStubs,
  testModuleStubUrls,
} from "./module-hooks";

const resolveContext: ResolveHookContext = {
  conditions: [],
  importAttributes: {},
  parentURL: import.meta.url,
};
const loadContext: LoadHookContext = {
  conditions: [],
  format: "module",
  importAttributes: {},
};

test("test module hooks stub CSS without delegating", () => {
  const hooks = createTestModuleHooks();
  let nextCalls = 0;
  const result = hooks.load?.(
    "file:///tmp/component.css?theme=test",
    loadContext,
    () => {
      nextCalls += 1;
      return { format: "module", source: "unexpected" };
    },
  );

  assert.deepEqual(result, {
    format: "module",
    shortCircuit: true,
    source: "export default {};",
  });
  assert.equal(nextCalls, 0);
});

test("test module hooks resolve and load the next/image stub", () => {
  const hooks = createTestModuleHooks({ nextImage: true });
  let resolveCalls = 0;
  const resolved = hooks.resolve?.("next/image", resolveContext, () => {
    resolveCalls += 1;
    return { url: "file:///unexpected" };
  });
  assert.deepEqual(resolved, {
    format: "module",
    shortCircuit: true,
    url: testModuleStubUrls.nextImage,
  });
  assert.equal(resolveCalls, 0);

  let loadCalls = 0;
  const loaded = hooks.load?.(testModuleStubUrls.nextImage, loadContext, () => {
    loadCalls += 1;
    return { format: "module", source: "unexpected" };
  });
  assert.deepEqual(loaded, {
    format: "module",
    shortCircuit: true,
    source: "export default function TestImage() { return null; }",
  });
  assert.equal(loadCalls, 0);
});

test("test module hooks resolve the scoped syntax-highlighter stub", () => {
  const hooks = createTestModuleHooks({ syntaxHighlighter: true });
  let nextCalls = 0;
  const result = hooks.resolve?.(
    "@/sections/chat/thread/syntax-highlighter",
    resolveContext,
    () => {
      nextCalls += 1;
      return { url: "file:///unexpected" };
    },
  );

  assert.deepEqual(result, {
    format: "module",
    shortCircuit: true,
    url: testModuleStubUrls.syntaxHighlighter,
  });
  assert.equal(nextCalls, 0);
});

test("test module hooks delegate unmatched resolve and load exactly once", () => {
  const hooks = createTestModuleHooks({
    nextImage: true,
    syntaxHighlighter: true,
  });
  const delegatedResolve = {
    format: "module",
    url: "file:///delegated.ts",
  } satisfies ResolveFnOutput;
  const delegatedLoad = {
    format: "module",
    source: "export const delegated = true;",
  } satisfies LoadFnOutput;
  let resolveCalls = 0;
  let loadCalls = 0;

  assert.equal(
    hooks.resolve?.("react", resolveContext, (specifier, context) => {
      resolveCalls += 1;
      assert.equal(specifier, "react");
      assert.equal(context, resolveContext);
      return delegatedResolve;
    }),
    delegatedResolve,
  );
  assert.equal(
    hooks.load?.("file:///delegated.ts", loadContext, (url, context) => {
      loadCalls += 1;
      assert.equal(url, "file:///delegated.ts");
      assert.equal(context, loadContext);
      return delegatedLoad;
    }),
    delegatedLoad,
  );
  assert.equal(resolveCalls, 1);
  assert.equal(loadCalls, 1);
});

test("registered test stubs stack over CSS hooks and deregister cleanly", async (t) => {
  const cssHooks = ensureCssModuleHooks();
  assert.equal(ensureCssModuleHooks(), cssHooks);

  const specializedHooks = registerTestModuleStubs({ nextImage: true });
  let specializedHooksRegistered = true;
  t.after(() => {
    if (specializedHooksRegistered) specializedHooks.deregister();
  });

  const stubbedImage = await import("next/image");
  assert.equal(typeof stubbedImage.default, "function");
  assert.equal("getImageProps" in stubbedImage, false);

  const cssWhileSpecialized = await import(
    new URL(
      "../app/globals.css?module-hooks=lifecycle-specialized",
      import.meta.url,
    ).href
  );
  assert.deepEqual(cssWhileSpecialized.default, {});

  specializedHooks.deregister();
  specializedHooksRegistered = false;

  const canonicalImage = await import("next/image");
  assert.notEqual(canonicalImage.default, stubbedImage.default);
  assert.equal(typeof canonicalImage.getImageProps, "function");

  const cssAfterCleanup = await import(
    new URL(
      "../app/globals.css?module-hooks=lifecycle-cleanup",
      import.meta.url,
    ).href
  );
  assert.deepEqual(cssAfterCleanup.default, {});
});

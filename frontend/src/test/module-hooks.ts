import {
  registerHooks,
  type ModuleHooks,
  type RegisterHooksOptions,
} from "node:module";

const NEXT_IMAGE_SPECIFIER = "next/image";
const NEXT_IMAGE_STUB_SOURCE =
  "export default function TestImage() { return null; }";
const NEXT_IMAGE_STUB_URL = `data:text/javascript,${encodeURIComponent(
  NEXT_IMAGE_STUB_SOURCE,
)}`;
const CSS_MODULE_STUB_URL = `data:text/javascript,${encodeURIComponent(
  "export default {};",
)}`;
const SERVER_ONLY_SPECIFIER = "server-only";
const SERVER_ONLY_STUB_URL = `data:text/javascript,${encodeURIComponent(
  "export {};",
)}`;
const SYNTAX_HIGHLIGHTER_SPECIFIER =
  "@/sections/chat/thread/syntax-highlighter";
const SYNTAX_HIGHLIGHTER_STUB_URL = new URL(
  "./syntax-highlighter-stub.tsx",
  import.meta.url,
).href;

export interface TestModuleStubOptions {
  nextImage?: boolean;
  serverOnly?: boolean;
  syntaxHighlighter?: boolean;
}

function isCssModuleSpecifier(specifier: string, parentURL?: string): boolean {
  try {
    return new URL(specifier, parentURL ?? import.meta.url).pathname.endsWith(
      ".css",
    );
  } catch {
    return false;
  }
}

export function createCssModuleHooks(): RegisterHooksOptions {
  return {
    resolve(specifier, context, nextResolve) {
      if (isCssModuleSpecifier(specifier, context.parentURL)) {
        return {
          format: "module",
          shortCircuit: true,
          url: CSS_MODULE_STUB_URL,
        };
      }
      return nextResolve(specifier, context);
    },
  };
}

export function createTestModuleHooks(
  options: TestModuleStubOptions = {},
): RegisterHooksOptions {
  return {
    resolve(specifier, context, nextResolve) {
      if (options.nextImage && specifier === NEXT_IMAGE_SPECIFIER) {
        return {
          format: "module",
          shortCircuit: true,
          url: NEXT_IMAGE_STUB_URL,
        };
      }
      if (options.serverOnly && specifier === SERVER_ONLY_SPECIFIER) {
        return {
          format: "module",
          shortCircuit: true,
          url: SERVER_ONLY_STUB_URL,
        };
      }
      if (
        options.syntaxHighlighter &&
        specifier === SYNTAX_HIGHLIGHTER_SPECIFIER
      ) {
        return {
          format: "module",
          shortCircuit: true,
          url: SYNTAX_HIGHLIGHTER_STUB_URL,
        };
      }
      return nextResolve(specifier, context);
    },
  };
}

let cssModuleHooks: ModuleHooks | undefined;

/** CSS imports are harmlessly stubbed for the lifetime of the test process. */
export function ensureCssModuleHooks(): ModuleHooks {
  cssModuleHooks ??= registerHooks(createCssModuleHooks());
  return cssModuleHooks;
}

export function registerTestModuleStubs(
  options: TestModuleStubOptions,
): ModuleHooks {
  return registerHooks(createTestModuleHooks(options));
}

export const testModuleStubUrls = {
  css: CSS_MODULE_STUB_URL,
  nextImage: NEXT_IMAGE_STUB_URL,
  serverOnly: SERVER_ONLY_STUB_URL,
  syntaxHighlighter: SYNTAX_HIGHLIGHTER_STUB_URL,
} as const;

const guardedFetch: typeof globalThis.fetch = async (input, init) => {
  const method =
    init?.method ?? (input instanceof Request ? input.method : "GET");
  const url = input instanceof Request ? input.url : String(input);
  throw new Error(
    `Unexpected fetch in test: ${method.toUpperCase()} ${url}. ` +
      "Install a scoped fetch expectation for every request.",
  );
};

globalThis.fetch = guardedFetch;

export { guardedFetch };

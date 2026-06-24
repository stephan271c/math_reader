import {
  apiRoutes,
  buildApiPath,
  type ApiRoute,
  type ApiRoutePathParams,
} from "../../src/lib/api-routes";
import type { MockApiContext } from "./api-core";

export { apiRoutes, buildApiPath };

export function matchApiRoute<TRoute extends ApiRoute>(
  context: MockApiContext,
  route: TRoute,
): ApiRoutePathParams<TRoute> | null {
  if (context.method !== route.method) {
    return null;
  }
  const match = routeRegex(route.url).exec(context.path);
  if (!match) {
    return null;
  }
  return routeParams(route, match.groups ?? {});
}

function routeParams<TRoute extends ApiRoute>(
  route: TRoute,
  groups: Record<string, string>,
): ApiRoutePathParams<TRoute> {
  const params = Object.fromEntries(
    Object.entries(route.pathParams).map(([generatedName, paramName]) => {
      const value = groups[generatedName];
      if (value === undefined) {
        throw new Error(
          `Matched ${route.method} ${route.url} without generated path group ${generatedName}`,
        );
      }
      return [paramName, value] as const;
    }),
  );
  return params as ApiRoutePathParams<TRoute>;
}

function routeRegex(route: string): RegExp {
  const pattern = route
    .replace(/[.*+?^${}()|[\]\\]/g, "\\$&")
    .replace(/\\\{([^}]+)\\\}/g, (_, name: string) => `(?<${name}>[^/]+)`);
  return new RegExp(`^${pattern}$`);
}

import {
  createManualLlmModel as createManualLlmModelRequest,
  disableLlmModel as disableLlmModelRequest,
  deleteLlmProviderConnection as deleteLlmProviderConnectionRequest,
  enableLlmModel as enableLlmModelRequest,
  getLlmProviderConnection as getLlmProviderConnectionRequest,
  getLlmModelContext as getLlmModelContextRequest,
  listLlmModels as listLlmModelsRequest,
  listLlmProviders as listLlmProvidersRequest,
  listLlmRouteOptions as listLlmRouteOptionsRequest,
  putLlmProviderConnection as putLlmProviderConnectionRequest,
  refreshLlmModels as refreshLlmModelsRequest,
  tryDiscoverLlmModels as tryDiscoverLlmModelsRequest,
  updateLlmProviderConnection as updateLlmProviderConnectionRequest,
  updateLlmModelContext as updateLlmModelContextRequest,
  updateManualLlmModel as updateManualLlmModelRequest,
} from "@/lib/api-client/sdk.gen";
import type {
  CatalogRead,
  ConnectionStatusRead,
  ConnectionUpdate,
  ConnectionUpsertWritable,
  ManualModelCreate,
  ManualModelUpdate,
  ModelContextRead,
  ModelContextUpdate,
  ModelRead,
  ProviderSummaryRead,
  RouteOptionsRead,
} from "@/lib/api-client/types.gen";
import { backendClient } from "@/lib/api/client";

export type {
  CatalogRead,
  ConnectionStatusRead,
  ConnectionUpdate,
  ConnectionUpsertWritable,
  ManualModelCreate,
  ManualModelUpdate,
  ModelContextRead,
  ModelContextUpdate,
  ModelRead,
  ProviderSummaryRead,
  RouteOptionsRead,
} from "@/lib/api-client/types.gen";

export type ApiProtocol = ModelRead["api_protocol"];

export function listLlmProviders(
  apiUrl: string,
): Promise<ProviderSummaryRead[]> {
  return listLlmProvidersRequest({ client: backendClient(apiUrl) });
}

export function getLlmProviderConnection(
  apiUrl: string,
  providerSlug: string,
): Promise<ConnectionStatusRead | null> {
  return getLlmProviderConnectionRequest({
    client: backendClient(apiUrl),
    path: { provider_slug: providerSlug },
  });
}

export function putLlmProviderConnection(
  apiUrl: string,
  providerSlug: string,
  body: ConnectionUpsertWritable,
): Promise<ConnectionStatusRead> {
  return putLlmProviderConnectionRequest({
    body,
    client: backendClient(apiUrl),
    path: { provider_slug: providerSlug },
  });
}

export function updateLlmProviderConnection(
  apiUrl: string,
  providerSlug: string,
  body: ConnectionUpdate,
): Promise<ConnectionStatusRead> {
  return updateLlmProviderConnectionRequest({
    body,
    client: backendClient(apiUrl),
    path: { provider_slug: providerSlug },
  });
}

export async function deleteLlmProviderConnection(
  apiUrl: string,
  providerSlug: string,
): Promise<void> {
  await deleteLlmProviderConnectionRequest({
    client: backendClient(apiUrl),
    path: { provider_slug: providerSlug },
  });
}

export function listLlmModels(
  apiUrl: string,
  providerSlug: string,
  options: Readonly<{ limit?: number; offset?: number; q?: string }> = {},
): Promise<CatalogRead> {
  return listLlmModelsRequest({
    client: backendClient(apiUrl),
    path: { provider_slug: providerSlug },
    query: options,
  });
}

export function listLlmRouteOptions(apiUrl: string): Promise<RouteOptionsRead> {
  return listLlmRouteOptionsRequest({ client: backendClient(apiUrl) });
}

export function enableLlmModel(
  apiUrl: string,
  providerSlug: string,
  remoteModelId: string,
): Promise<ModelRead> {
  return enableLlmModelRequest({
    client: backendClient(apiUrl),
    path: { provider_slug: providerSlug, remote_model_id: remoteModelId },
  });
}

export async function disableLlmModel(
  apiUrl: string,
  providerSlug: string,
  remoteModelId: string,
): Promise<void> {
  await disableLlmModelRequest({
    client: backendClient(apiUrl),
    path: { provider_slug: providerSlug, remote_model_id: remoteModelId },
  });
}

export function getLlmModelContext(
  apiUrl: string,
  providerSlug: string,
  remoteModelId: string,
): Promise<ModelContextRead> {
  return getLlmModelContextRequest({
    client: backendClient(apiUrl),
    path: { provider_slug: providerSlug, remote_model_id: remoteModelId },
  });
}

export function updateLlmModelContext(
  apiUrl: string,
  providerSlug: string,
  remoteModelId: string,
  body: ModelContextUpdate,
): Promise<ModelContextRead> {
  return updateLlmModelContextRequest({
    body,
    client: backendClient(apiUrl),
    path: { provider_slug: providerSlug, remote_model_id: remoteModelId },
  });
}

export function refreshLlmModels(
  apiUrl: string,
  providerSlug: string,
): Promise<CatalogRead> {
  return refreshLlmModelsRequest({
    client: backendClient(apiUrl),
    path: { provider_slug: providerSlug },
  });
}

export function tryDiscoverLlmModels(
  apiUrl: string,
  providerSlug: string,
): Promise<CatalogRead> {
  return tryDiscoverLlmModelsRequest({
    client: backendClient(apiUrl),
    path: { provider_slug: providerSlug },
  });
}

export function createManualLlmModel(
  apiUrl: string,
  providerSlug: string,
  body: ManualModelCreate,
): Promise<ModelRead> {
  return createManualLlmModelRequest({
    body,
    client: backendClient(apiUrl),
    path: { provider_slug: providerSlug },
  });
}

export function updateManualLlmModel(
  apiUrl: string,
  providerSlug: string,
  remoteModelId: string,
  body: ManualModelUpdate,
): Promise<ModelRead> {
  return updateManualLlmModelRequest({
    body,
    client: backendClient(apiUrl),
    path: { remote_model_id: remoteModelId, provider_slug: providerSlug },
  });
}

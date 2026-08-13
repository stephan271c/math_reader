import {
  createManualLlmModel as createManualLlmModelRequest,
  deleteLlmProviderConnection as deleteLlmProviderConnectionRequest,
  getLlmProviderConnection as getLlmProviderConnectionRequest,
  listLlmModels as listLlmModelsRequest,
  listLlmProviders as listLlmProvidersRequest,
  putLlmProviderConnection as putLlmProviderConnectionRequest,
  refreshLlmModels as refreshLlmModelsRequest,
  tryDiscoverLlmModels as tryDiscoverLlmModelsRequest,
  updateLlmProviderConnection as updateLlmProviderConnectionRequest,
  updateManualLlmModel as updateManualLlmModelRequest,
} from "@/lib/api-client/sdk.gen";
import type {
  CatalogRead,
  ConnectionStatusRead,
  ConnectionUpdate,
  ConnectionUpsertWritable,
  ManualModelCreate,
  ManualModelUpdate,
  ModelRead,
  ProviderRead,
} from "@/lib/api-client/types.gen";
import { backendClient } from "@/lib/api/client";

export type {
  CatalogRead,
  ConnectionStatusRead,
  ConnectionUpdate,
  ConnectionUpsertWritable,
  ManualModelCreate,
  ManualModelUpdate,
  ModelRead,
  ProviderRead,
} from "@/lib/api-client/types.gen";

export function listLlmProviders(apiUrl: string): Promise<ProviderRead[]> {
  return listLlmProvidersRequest({ client: backendClient(apiUrl) });
}

export function getLlmProviderConnection(
  apiUrl: string,
  providerId: string,
): Promise<ConnectionStatusRead | null> {
  return getLlmProviderConnectionRequest({
    client: backendClient(apiUrl),
    path: { provider_id: providerId },
  });
}

export function putLlmProviderConnection(
  apiUrl: string,
  providerId: string,
  body: ConnectionUpsertWritable,
): Promise<ConnectionStatusRead> {
  return putLlmProviderConnectionRequest({
    body,
    client: backendClient(apiUrl),
    path: { provider_id: providerId },
  });
}

export function updateLlmProviderConnection(
  apiUrl: string,
  providerId: string,
  body: ConnectionUpdate,
): Promise<ConnectionStatusRead> {
  return updateLlmProviderConnectionRequest({
    body,
    client: backendClient(apiUrl),
    path: { provider_id: providerId },
  });
}

export async function deleteLlmProviderConnection(
  apiUrl: string,
  providerId: string,
): Promise<void> {
  await deleteLlmProviderConnectionRequest({
    client: backendClient(apiUrl),
    path: { provider_id: providerId },
  });
}

export function listLlmModels(
  apiUrl: string,
  providerId: string,
): Promise<CatalogRead> {
  return listLlmModelsRequest({
    client: backendClient(apiUrl),
    path: { provider_id: providerId },
  });
}

export function refreshLlmModels(
  apiUrl: string,
  providerId: string,
): Promise<CatalogRead> {
  return refreshLlmModelsRequest({
    client: backendClient(apiUrl),
    path: { provider_id: providerId },
  });
}

export function tryDiscoverLlmModels(
  apiUrl: string,
  providerId: string,
): Promise<CatalogRead> {
  return tryDiscoverLlmModelsRequest({
    client: backendClient(apiUrl),
    path: { provider_id: providerId },
  });
}

export function createManualLlmModel(
  apiUrl: string,
  providerId: string,
  body: ManualModelCreate,
): Promise<ModelRead> {
  return createManualLlmModelRequest({
    body,
    client: backendClient(apiUrl),
    path: { provider_id: providerId },
  });
}

export function updateManualLlmModel(
  apiUrl: string,
  providerId: string,
  modelId: string,
  body: ManualModelUpdate,
): Promise<ModelRead> {
  return updateManualLlmModelRequest({
    body,
    client: backendClient(apiUrl),
    path: { model_id: modelId, provider_id: providerId },
  });
}

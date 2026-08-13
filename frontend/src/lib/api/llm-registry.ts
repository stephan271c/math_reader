import {
  createLlmCredential as createLlmCredentialRequest,
  createManualLlmModel as createManualLlmModelRequest,
  deleteLlmCredential as deleteLlmCredentialRequest,
  getLlmCredentialStatus as getLlmCredentialStatusRequest,
  listLlmCredentials as listLlmCredentialsRequest,
  listLlmModels as listLlmModelsRequest,
  listLlmProviders as listLlmProvidersRequest,
  refreshLlmModels as refreshLlmModelsRequest,
  tryDiscoverLlmModels as tryDiscoverLlmModelsRequest,
  updateLlmCredential as updateLlmCredentialRequest,
  updateManualLlmModel as updateManualLlmModelRequest,
} from "@/lib/api-client/sdk.gen";
import type {
  CatalogRead,
  CredentialCreateWritable,
  CredentialStatusRead,
  CredentialUpdate,
  ManualModelCreate,
  ManualModelUpdate,
  ModelRead,
  ProviderRead,
} from "@/lib/api-client/types.gen";
import { backendClient } from "@/lib/api/client";

export type {
  CatalogRead,
  CredentialCreateWritable,
  CredentialStatusRead,
  CredentialUpdate,
  ManualModelCreate,
  ManualModelUpdate,
  ModelRead,
  ProviderRead,
} from "@/lib/api-client/types.gen";

export function listLlmProviders(apiUrl: string): Promise<ProviderRead[]> {
  return listLlmProvidersRequest({ client: backendClient(apiUrl) });
}

export function listLlmCredentials(
  apiUrl: string,
  providerId: string,
): Promise<CredentialStatusRead[]> {
  return listLlmCredentialsRequest({
    client: backendClient(apiUrl),
    path: { provider_id: providerId },
  });
}

export function createLlmCredential(
  apiUrl: string,
  providerId: string,
  body: CredentialCreateWritable,
): Promise<CredentialStatusRead> {
  return createLlmCredentialRequest({
    client: backendClient(apiUrl),
    path: { provider_id: providerId },
    body,
  });
}

export function getLlmCredentialStatus(
  apiUrl: string,
  providerId: string,
  credentialId: string,
): Promise<CredentialStatusRead> {
  return getLlmCredentialStatusRequest({
    client: backendClient(apiUrl),
    path: { provider_id: providerId, credential_id: credentialId },
  });
}

export function updateLlmCredential(
  apiUrl: string,
  providerId: string,
  credentialId: string,
  body: CredentialUpdate,
): Promise<CredentialStatusRead> {
  return updateLlmCredentialRequest({
    client: backendClient(apiUrl),
    path: { provider_id: providerId, credential_id: credentialId },
    body,
  });
}

export async function deleteLlmCredential(
  apiUrl: string,
  providerId: string,
  credentialId: string,
): Promise<void> {
  await deleteLlmCredentialRequest({
    client: backendClient(apiUrl),
    path: { provider_id: providerId, credential_id: credentialId },
  });
}

export function listLlmModels(
  apiUrl: string,
  providerId: string,
  credentialId: string,
): Promise<CatalogRead> {
  return listLlmModelsRequest({
    client: backendClient(apiUrl),
    path: { provider_id: providerId, credential_id: credentialId },
  });
}

export function refreshLlmModels(
  apiUrl: string,
  providerId: string,
  credentialId: string,
): Promise<CatalogRead> {
  return refreshLlmModelsRequest({
    client: backendClient(apiUrl),
    path: { provider_id: providerId, credential_id: credentialId },
  });
}

export function tryDiscoverLlmModels(
  apiUrl: string,
  providerId: string,
  credentialId: string,
): Promise<CatalogRead> {
  return tryDiscoverLlmModelsRequest({
    client: backendClient(apiUrl),
    path: { provider_id: providerId, credential_id: credentialId },
  });
}

export function createManualLlmModel(
  apiUrl: string,
  providerId: string,
  credentialId: string,
  body: ManualModelCreate,
): Promise<ModelRead> {
  return createManualLlmModelRequest({
    client: backendClient(apiUrl),
    path: { provider_id: providerId, credential_id: credentialId },
    body,
  });
}

export function updateManualLlmModel(
  apiUrl: string,
  providerId: string,
  credentialId: string,
  modelId: string,
  body: ManualModelUpdate,
): Promise<ModelRead> {
  return updateManualLlmModelRequest({
    client: backendClient(apiUrl),
    path: {
      provider_id: providerId,
      credential_id: credentialId,
      model_id: modelId,
    },
    body,
  });
}

import {
  createLlmCredential as createLlmCredentialRequest,
  deleteLlmCredential as deleteLlmCredentialRequest,
  getLlmCredentialStatus as getLlmCredentialStatusRequest,
  listLlmCredentials as listLlmCredentialsRequest,
  listLlmModels as listLlmModelsRequest,
  listLlmProviders as listLlmProvidersRequest,
  refreshLlmModels as refreshLlmModelsRequest,
  updateLlmCredential as updateLlmCredentialRequest,
} from "@/lib/api-client/sdk.gen";
import type {
  CatalogRead,
  CredentialCreateWritable,
  CredentialStatusRead,
  CredentialUpdate,
  ProviderRead,
} from "@/lib/api-client/types.gen";
import { backendClient } from "@/lib/api/client";

export type {
  CatalogRead,
  CredentialCreateWritable,
  CredentialStatusRead,
  CredentialUpdate,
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

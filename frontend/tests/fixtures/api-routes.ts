import { createClient } from "../../src/lib/api-client/client";
import type {
  CreateDocumentChatAnchorData,
  CreateProjectData,
  DeleteDocumentChatAnchorData,
  DeleteProjectChatThreadData,
  DeleteProjectData,
  EditChatMessageData,
  EnsureProjectChatThreadData,
  ForkChatThreadAtMessageData,
  GetChatThreadData,
  GetDocumentPdfData,
  GetDocumentStatementDetailData,
  GetOcrSettingsData,
  ImportArxivProjectDocumentData,
  ListChatThreadMessagesData,
  ListDocumentChatAnchorsData,
  ListDocumentStatementCatalogData,
  ListProjectChatThreadsData,
  ListProjectDocumentsData,
  ListProjectsData,
  ObserveChatThreadEventsData,
  RegenerateChatResponseData,
  ResetAnnotatedDocumentPdfData,
  ResolveDocumentSelectionData,
  ResumeDocumentStatementsData,
  RetryDocumentOcrData,
  RetryDocumentRagData,
  SaveAnnotatedDocumentPdfData,
  StartChatRunData,
  StopCurrentChatRunData,
  UpdateProjectData,
  UploadProjectDocumentData,
} from "../../src/lib/api-client/types.gen";
import type { MockApiContext } from "./api-core";

export type ApiMethod = "DELETE" | "GET" | "PATCH" | "POST" | "PUT";

type ApiOperationData = {
  path?: Record<string, unknown>;
  url: string;
};

type OperationPath<TData extends ApiOperationData> = TData extends {
  path: infer TPath;
}
  ? TPath
  : never;

type CamelCase<TValue extends string> =
  TValue extends `${infer Head}_${infer Tail}`
    ? `${Head}${Capitalize<CamelCase<Tail>>}`
    : TValue;

type RoutePathParamMap<TData extends ApiOperationData> = [
  OperationPath<TData>,
] extends [never]
  ? Readonly<Record<never, string>>
  : Readonly<{
      [ParamName in keyof OperationPath<TData> & string]: CamelCase<ParamName>;
    }>;

type AnyRoutePathParamMap = Readonly<Record<string, string>>;

type ExactRoutePathParamMap<
  TData extends ApiOperationData,
  TPathParams extends RoutePathParamMap<TData>,
> = TPathParams &
  Record<Exclude<keyof TPathParams, keyof RoutePathParamMap<TData>>, never>;

export type ApiRoute<
  TData extends ApiOperationData = ApiOperationData,
  TPathParams extends AnyRoutePathParamMap = AnyRoutePathParamMap,
> = {
  readonly method: ApiMethod;
  readonly pathParams: TPathParams;
  readonly url: TData["url"];
};

type ApiRouteData<TRoute extends ApiRoute> =
  TRoute extends ApiRoute<infer TData, infer _TPathParams> ? TData : never;

export type ApiRoutePathParams<TRoute extends ApiRoute> = {
  -readonly [ParamName in keyof TRoute["pathParams"] as TRoute["pathParams"][ParamName] &
    string]: string;
};

type BuildPathArgs<TData extends ApiOperationData> = [
  OperationPath<TData>,
] extends [never]
  ? [path?: never]
  : [path: OperationPath<TData>];

function route<TData extends ApiOperationData>(
  method: ApiMethod,
  url: TData["url"],
) {
  return <const TPathParams extends RoutePathParamMap<TData>>(
    pathParams: ExactRoutePathParamMap<TData, TPathParams>,
  ): ApiRoute<TData, TPathParams> => ({
    method,
    pathParams,
    url,
  });
}

function sharedUrl<
  TFirst extends ApiOperationData,
  TSecond extends ApiOperationData,
>(url: TFirst["url"] & TSecond["url"]): TFirst["url"] & TSecond["url"] {
  return url;
}

const projectsUrl = sharedUrl<ListProjectsData, CreateProjectData>(
  "/api/v1/projects",
);
const projectUrl = sharedUrl<UpdateProjectData, DeleteProjectData>(
  "/api/v1/projects/{project_id}",
);
const documentChatAnchorsUrl = sharedUrl<
  ListDocumentChatAnchorsData,
  CreateDocumentChatAnchorData
>("/api/v1/documents/{document_id}/chat-anchors");
const documentPdfAnnotatedUrl = sharedUrl<
  SaveAnnotatedDocumentPdfData,
  ResetAnnotatedDocumentPdfData
>("/api/v1/documents/{document_id}/pdf/annotated");
const projectChatThreadsUrl: ListProjectChatThreadsData["url"] =
  "/api/v1/projects/{project_id}/chat/threads";

export const apiRoutes = {
  createDocumentChatAnchor: route<CreateDocumentChatAnchorData>(
    "POST",
    documentChatAnchorsUrl,
  )({ document_id: "documentId" }),
  createProject: route<CreateProjectData>("POST", projectsUrl)({}),
  ensureProjectChatThread: route<EnsureProjectChatThreadData>(
    "PUT",
    "/api/v1/projects/{project_id}/chat/threads/{thread_id}",
  )({ project_id: "projectId", thread_id: "threadId" }),
  deleteDocumentChatAnchor: route<DeleteDocumentChatAnchorData>(
    "DELETE",
    "/api/v1/documents/{document_id}/chat-anchors/{anchor_id}",
  )({ document_id: "documentId", anchor_id: "anchorId" }),
  deleteProject: route<DeleteProjectData>(
    "DELETE",
    projectUrl,
  )({
    project_id: "projectId",
  }),
  deleteProjectChatThread: route<DeleteProjectChatThreadData>(
    "DELETE",
    "/api/v1/projects/{project_id}/chat/threads/{thread_id}",
  )({ project_id: "projectId", thread_id: "threadId" }),
  editChatMessage: route<EditChatMessageData>(
    "POST",
    "/api/v1/chat/threads/{thread_id}/messages/{human_message_id}/edit",
  )({ thread_id: "threadId", human_message_id: "humanMessageId" }),
  getDocumentPdf: route<GetDocumentPdfData>(
    "GET",
    "/api/v1/documents/{document_id}/pdf",
  )({ document_id: "documentId" }),
  getDocumentStatementDetail: route<GetDocumentStatementDetailData>(
    "GET",
    "/api/v1/documents/{document_id}/statements/{statement_index}",
  )({ document_id: "documentId", statement_index: "statementIndex" }),
  getOcrSettings: route<GetOcrSettingsData>("GET", "/api/v1/settings/ocr")({}),
  importArxivProjectDocument: route<ImportArxivProjectDocumentData>(
    "POST",
    "/api/v1/projects/{project_id}/documents/arxiv",
  )({ project_id: "projectId" }),
  listChatThreadMessages: route<ListChatThreadMessagesData>(
    "GET",
    "/api/v1/chat/threads/{thread_id}/messages",
  )({ thread_id: "threadId" }),
  getChatThread: route<GetChatThreadData>(
    "GET",
    "/api/v1/chat/threads/{thread_id}",
  )({ thread_id: "threadId" }),
  listDocumentChatAnchors: route<ListDocumentChatAnchorsData>(
    "GET",
    documentChatAnchorsUrl,
  )({ document_id: "documentId" }),
  listDocumentStatementCatalog: route<ListDocumentStatementCatalogData>(
    "GET",
    "/api/v1/documents/{document_id}/statement-catalog",
  )({ document_id: "documentId" }),
  listProjectChatThreads: route<ListProjectChatThreadsData>(
    "GET",
    projectChatThreadsUrl,
  )({ project_id: "projectId" }),
  listProjectDocuments: route<ListProjectDocumentsData>(
    "GET",
    "/api/v1/projects/{project_id}/documents",
  )({ project_id: "projectId" }),
  listProjects: route<ListProjectsData>("GET", projectsUrl)({}),
  observeChatThreadEvents: route<ObserveChatThreadEventsData>(
    "GET",
    "/api/v1/chat/threads/{thread_id}/events",
  )({ thread_id: "threadId" }),
  regenerateChatResponse: route<RegenerateChatResponseData>(
    "POST",
    "/api/v1/chat/threads/{thread_id}/messages/{human_message_id}/regenerate",
  )({ thread_id: "threadId", human_message_id: "humanMessageId" }),
  resetAnnotatedDocumentPdf: route<ResetAnnotatedDocumentPdfData>(
    "DELETE",
    documentPdfAnnotatedUrl,
  )({ document_id: "documentId" }),
  resolveDocumentSelection: route<ResolveDocumentSelectionData>(
    "POST",
    "/api/v1/documents/{document_id}/selection/resolve",
  )({ document_id: "documentId" }),
  resumeDocumentStatements: route<ResumeDocumentStatementsData>(
    "POST",
    "/api/v1/documents/{document_id}/statements/resume",
  )({ document_id: "documentId" }),
  retryDocumentOcr: route<RetryDocumentOcrData>(
    "POST",
    "/api/v1/documents/{document_id}/ocr/retry",
  )({ document_id: "documentId" }),
  retryDocumentRag: route<RetryDocumentRagData>(
    "POST",
    "/api/v1/documents/{document_id}/rag/retry",
  )({ document_id: "documentId" }),
  saveAnnotatedDocumentPdf: route<SaveAnnotatedDocumentPdfData>(
    "PUT",
    documentPdfAnnotatedUrl,
  )({ document_id: "documentId" }),
  startChatRun: route<StartChatRunData>(
    "POST",
    "/api/v1/chat/threads/{thread_id}/runs",
  )({ thread_id: "threadId" }),
  stopCurrentChatRun: route<StopCurrentChatRunData>(
    "DELETE",
    "/api/v1/chat/threads/{thread_id}/runs/current",
  )({ thread_id: "threadId" }),
  forkChatThreadAtMessage: route<ForkChatThreadAtMessageData>(
    "POST",
    "/api/v1/chat/threads/{thread_id}/messages/{assistant_message_id}/fork",
  )({ thread_id: "threadId", assistant_message_id: "assistantMessageId" }),
  updateProject: route<UpdateProjectData>(
    "PATCH",
    projectUrl,
  )({
    project_id: "projectId",
  }),
  uploadProjectDocument: route<UploadProjectDocumentData>(
    "POST",
    "/api/v1/projects/{project_id}/documents/upload",
  )({ project_id: "projectId" }),
} as const;

function buildUrl<TRoute extends ApiRoute>(
  baseUrl: string | undefined,
  route: TRoute,
  path: OperationPath<ApiRouteData<TRoute>> | undefined,
): string {
  return createClient({ baseUrl }).buildUrl({
    ...(path === undefined ? {} : { path: path as Record<string, unknown> }),
    url: route.url,
  });
}

export function buildApiPath<TRoute extends ApiRoute>(
  route: TRoute,
  ...args: BuildPathArgs<ApiRouteData<TRoute>>
): string {
  return buildUrl(undefined, route, args[0]);
}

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

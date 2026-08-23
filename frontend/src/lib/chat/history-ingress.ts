import { z } from "zod";

import {
  zChatAssistantHistoryMessageRead,
  zChatHistoryPageRead,
  zChatHumanHistoryMessageRead,
  zPublicExternalSourceToolResultPart,
  zPublicProjectDocumentsResultPart,
  zPublicRagSourcesPart,
  zPublicReadFileResultPart,
  zPublicReasoningPart,
  zPublicStatementMentionAnnotationsPart,
  zPublicStatementSearchSourcePart,
  zPublicTextPart,
  zPublicToolErrorPart,
  zPublicToolInputPart,
  zPublicToolInputSummary,
  zPublicToolOutputPart,
} from "@/lib/api-client/zod.gen";
import { codePointBoundedString } from "@/lib/api/openapi-zod";
import {
  externalSourceToolDisplayDataSchema,
  projectDocumentsDisplayDataSchema,
  ragSourcesDataSchema,
  readFileDisplayDataSchema,
  statementMentionAnnotationsDataSchema,
  statementSearchSourceDataSchema,
} from "@/sections/chat/citations/contracts";

const publicToolInputSummaryIngressSchema = zPublicToolInputSummary.safeExtend({
  summary: codePointBoundedString(200).min(1),
});
const publicToolInputPartIngressSchema = zPublicToolInputPart.safeExtend({
  input: publicToolInputSummaryIngressSchema,
  title: codePointBoundedString(160),
});
const publicToolOutputPartIngressSchema = zPublicToolOutputPart.safeExtend({
  input: publicToolInputSummaryIngressSchema,
  title: codePointBoundedString(160),
});
const publicToolErrorPartIngressSchema = zPublicToolErrorPart.safeExtend({
  errorText: codePointBoundedString(200).min(1),
  input: publicToolInputSummaryIngressSchema,
  title: codePointBoundedString(160),
});
const publicToolPartIngressSchema = z.discriminatedUnion("state", [
  publicToolInputPartIngressSchema,
  publicToolOutputPartIngressSchema,
  publicToolErrorPartIngressSchema,
]);

const publicStatementSearchSourcePartIngressSchema =
  zPublicStatementSearchSourcePart.safeExtend({
    data: statementSearchSourceDataSchema,
  });
const publicRagSourcesPartIngressSchema = zPublicRagSourcesPart.safeExtend({
  data: ragSourcesDataSchema,
});
const publicReadFileResultPartIngressSchema =
  zPublicReadFileResultPart.safeExtend({
    data: readFileDisplayDataSchema,
  });
const publicProjectDocumentsResultPartIngressSchema =
  zPublicProjectDocumentsResultPart.safeExtend({
    data: projectDocumentsDisplayDataSchema,
  });
const publicExternalSourceToolResultPartIngressSchema =
  zPublicExternalSourceToolResultPart.safeExtend({
    data: externalSourceToolDisplayDataSchema,
  });
const publicStatementMentionAnnotationsPartIngressSchema =
  zPublicStatementMentionAnnotationsPart.safeExtend({
    data: statementMentionAnnotationsDataSchema,
  });

const publicHistoryPartIngressSchema = z.union([
  zPublicTextPart,
  zPublicReasoningPart,
  publicToolPartIngressSchema,
  publicStatementSearchSourcePartIngressSchema,
  publicRagSourcesPartIngressSchema,
  publicReadFileResultPartIngressSchema,
  publicProjectDocumentsResultPartIngressSchema,
  publicExternalSourceToolResultPartIngressSchema,
  publicStatementMentionAnnotationsPartIngressSchema,
]);

export const validatedAssistantHistoryMessageSchema =
  zChatAssistantHistoryMessageRead
    .safeExtend({
      parts: z.array(publicHistoryPartIngressSchema),
    })
    .brand<"ValidatedAssistantHistoryMessage">();

const validatedHistoryMessageSchema = z.union([
  zChatHumanHistoryMessageRead,
  validatedAssistantHistoryMessageSchema,
]);

export const chatHistoryPageIngressSchema = zChatHistoryPageRead
  .safeExtend({
    messages: z.array(validatedHistoryMessageSchema),
  })
  .brand<"ValidatedChatHistoryPage">();

export type ValidatedAssistantHistoryMessage = z.output<
  typeof validatedAssistantHistoryMessageSchema
>;
export type ValidatedChatHistoryMessage = z.output<
  typeof validatedHistoryMessageSchema
>;

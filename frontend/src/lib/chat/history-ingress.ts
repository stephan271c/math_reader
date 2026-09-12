import { z } from "zod";

import {
  zChatAssistantHistoryMessageRead,
  zChatHistoryPageRead,
  zChatHumanHistoryMessageRead,
  zChatAnnotation,
  zArtifactAnnotation,
  zPublicCitationExclusionsPart,
  zPublicExternalSourceToolResultPart,
  zPublicProjectDocumentsResultPart,
  zPublicRagSourcesPart,
  zPublicReadFileResultPart,
  zPublicSavedArtifactResultPart,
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
  savedArtifactDisplayDataSchema,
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
const publicSavedArtifactResultPartIngressSchema =
  zPublicSavedArtifactResultPart.safeExtend({
    data: savedArtifactDisplayDataSchema,
  });
const publicHistoryPartIngressSchema = z.union([
  zPublicTextPart,
  zPublicReasoningPart,
  zPublicCitationExclusionsPart,
  publicToolPartIngressSchema,
  publicStatementSearchSourcePartIngressSchema,
  publicRagSourcesPartIngressSchema,
  publicReadFileResultPartIngressSchema,
  publicProjectDocumentsResultPartIngressSchema,
  publicExternalSourceToolResultPartIngressSchema,
  publicSavedArtifactResultPartIngressSchema,
  zPublicStatementMentionAnnotationsPart,
]);

export const validatedAssistantHistoryMessageSchema =
  zChatAssistantHistoryMessageRead
    .safeExtend({
      parts: z.array(publicHistoryPartIngressSchema),
    })
    .brand<"ValidatedAssistantHistoryMessage">();

const validatedHistoryMessageSchema = z.union([
  zChatHumanHistoryMessageRead.safeExtend({
    chat_annotations: z
      .array(
        z.discriminatedUnion("source_role", [
          zChatAnnotation.safeExtend({
            selected_text: codePointBoundedString(50_000).min(1),
            comment: codePointBoundedString(20_000).nullish(),
          }),
          zArtifactAnnotation.safeExtend({
            selected_text: codePointBoundedString(50_000).min(1),
            comment: codePointBoundedString(20_000).nullish(),
          }),
        ]),
      )
      .max(32)
      .optional(),
  }),
  validatedAssistantHistoryMessageSchema,
]);

export const chatHistoryPageIngressSchema = zChatHistoryPageRead
  .omit({ messages: true })
  .extend({
    messages: z.array(validatedHistoryMessageSchema),
  })
  .brand<"ValidatedChatHistoryPage">();

export type ValidatedAssistantHistoryMessage = z.output<
  typeof validatedAssistantHistoryMessageSchema
>;
export type ValidatedChatHistoryMessage = z.output<
  typeof validatedHistoryMessageSchema
>;

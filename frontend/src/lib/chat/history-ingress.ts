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
  zPublicStatementMentionAnnotationsData,
  zPublicStatementMentionOccurrence,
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
  statementSearchSourceDataSchema,
} from "@/sections/chat/citations/contracts";

const publicToolInputSummaryIngressSchema = zPublicToolInputSummary.safeExtend({
  summary: codePointBoundedString(200).min(1),
});
const publicPartIdSchema = z.string().min(1);
const publicToolInputPartIngressSchema = zPublicToolInputPart.safeExtend({
  id: publicPartIdSchema,
  input: publicToolInputSummaryIngressSchema,
  title: codePointBoundedString(160),
});
const publicToolOutputPartIngressSchema = zPublicToolOutputPart.safeExtend({
  id: publicPartIdSchema,
  input: publicToolInputSummaryIngressSchema,
  title: codePointBoundedString(160),
});
const publicToolErrorPartIngressSchema = zPublicToolErrorPart.safeExtend({
  id: publicPartIdSchema,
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
    id: publicPartIdSchema,
    data: zPublicStatementMentionAnnotationsData.safeExtend({
      occurrences: z.array(
        zPublicStatementMentionOccurrence.safeExtend({
          text_part_id: publicPartIdSchema,
          snippet: z.string().min(1).nullable(),
        }),
      ),
    }),
  });

const publicHistoryPartIngressSchema = z.union([
  zPublicTextPart.safeExtend({ id: publicPartIdSchema }),
  zPublicReasoningPart.safeExtend({ id: publicPartIdSchema }),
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

const validatedHumanHistoryMessageSchema =
  zChatHumanHistoryMessageRead.safeExtend({
    parts: z.tuple([zPublicTextPart.safeExtend({ id: publicPartIdSchema })]),
  });

const validatedHistoryMessageSchema = z.union([
  validatedHumanHistoryMessageSchema,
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

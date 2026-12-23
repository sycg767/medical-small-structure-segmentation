interface PromptContext {
  modelId?: string;
  modelName?: string;
  experimentId?: string;
}

export const AUTO_BOX_LABEL = "自动生成框";
export const PROMPT_FREE_LABEL = "无外部框自动分割";
export const ORACLE_LABEL = "根据真实标注生成的理想框";

export function isSegmote(context: PromptContext): boolean {
  // Historical medsam_ft runs must not inherit the currently loaded model's name.
  if (context.experimentId) return context.experimentId.startsWith("EXP-SEGMOTE-");
  return /segmote/i.test(context.modelName ?? "");
}

export function promptProtocolLabel(protocol: string | null | undefined, context: PromptContext = {}): string {
  if (protocol === "oracle") return ORACLE_LABEL;
  if (protocol === "manual") return "手动框选";
  if (protocol === "none") return "无需提示";
  if (protocol === "auto") {
    if (isSegmote(context)) return PROMPT_FREE_LABEL;
    if (context.modelId === "medsam") return AUTO_BOX_LABEL;
    return "自动分割";
  }
  return protocol || "—";
}

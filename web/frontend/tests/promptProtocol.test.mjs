import assert from "node:assert/strict";
import test from "node:test";
import { promptProtocolLabel } from "../src/lib/promptProtocol.ts";

test("auto distinguishes native MedSAM boxes from live SegMoTE inference", () => {
  assert.equal(promptProtocolLabel("auto", { modelId: "medsam" }), "自动生成框");
  assert.equal(promptProtocolLabel("auto", { modelId: "medsam_ft", modelName: "MedSAM (Joint-LoRA + SegMoTE)" }), "无外部框自动分割");
});

test("historical runs use experiment identity instead of the current model alias", () => {
  const alias = { modelId: "medsam_ft", modelName: "MedSAM (Joint-LoRA + SegMoTE)" };
  assert.equal(promptProtocolLabel("auto", { ...alias, experimentId: "EXP-SEGMOTE-CHASE" }), "无外部框自动分割");
  assert.equal(promptProtocolLabel("auto", { ...alias, experimentId: "EXP-FAZ-003" }), "自动分割");
  assert.equal(promptProtocolLabel("auto", { modelId: "medsam", experimentId: "C-EXP-001" }), "自动生成框");
});

test("Oracle and manual protocol take priority over model identity", () => {
  const model = { modelName: "SegMoTE", experimentId: "EXP-SEGMOTE-CHASE" };
  assert.equal(promptProtocolLabel("oracle", model), "根据真实标注生成的理想框");
  assert.equal(promptProtocolLabel("manual", model), "手动框选");
  assert.equal(promptProtocolLabel("none"), "无需提示");
  assert.equal(promptProtocolLabel(undefined), "—");
});

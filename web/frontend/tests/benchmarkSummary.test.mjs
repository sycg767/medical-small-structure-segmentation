import assert from "node:assert/strict";
import test from "node:test";
import {
  buildCrossTaskMatrix,
  buildRouteEvolution,
  buildTaskOverviews,
  selectTaskRows,
  UNIFIED_DEPLOYED_METHODS,
} from "../src/lib/benchmarkSummary.ts";

const mk = (experiment_id, owner, model_id, task_id, all_dice, extra = {}) => ({
  experiment_id,
  kind: "extension",
  owner,
  model_id,
  task_id,
  prompt_protocol: "none",
  status: "PASS",
  result_path: "",
  all_n_images: "50",
  all_n_patients: "50",
  all_hd95_coverage: "1.0",
  all_dice,
  all_iou: all_dice,
  all_precision: all_dice,
  all_recall: all_dice,
  all_hd95: 5.0,
  gt_positive_dice: all_dice,
  gt_positive_iou: all_dice,
  gt_positive_precision: all_dice,
  gt_positive_recall: all_dice,
  gt_positive_hd95: 5.0,
  ...extra,
});

test("unified matrix covers exactly 10 deployed models without mixing Joint-LoRA rounds", () => {
  assert.equal(UNIFIED_DEPLOYED_METHODS.length, 10);
  const keys = UNIFIED_DEPLOYED_METHODS.map((m) => m.key);
  assert.ok(!keys.includes("medsam_joint_lora"));
  assert.ok(keys.includes("nnunet") && keys.includes("medsam_segmote"));
});

test("buildTaskOverviews excludes oracle from winners and separates A/B/C routes", () => {
  const rows = [
    mk("A-EXP-007", "A", "otsu", "chase_db1", 0.3654),
    mk("B-EXP-015", "B", "nnunet", "chase_db1", 0.8124),
    mk("EXP-SEGMOTE-CHASE", "C", "medsam_ft", "chase_db1", 0.7555, { prompt_protocol: "auto" }),
    mk("C-EXP-001", "C", "medsam", "chase_db1", 0.1552, { kind: "baseline", prompt_protocol: "auto" }),
    mk("C-EXP-004", "C", "medsam", "chase_db1", 0.9999, { prompt_protocol: "oracle" }),
  ];
  const overviews = buildTaskOverviews(rows);
  const chase = overviews.find((o) => o.taskId === "chase_db1");
  assert.equal(chase.winner.experiment_id, "B-EXP-015");
  assert.equal(chase.medsamBaseline.experiment_id, "C-EXP-001");
  assert.equal(chase.routes.A.experiment_id, "A-EXP-007");
  assert.equal(chase.routes.B.experiment_id, "B-EXP-015");
  assert.equal(chase.routes.C.experiment_id, "EXP-SEGMOTE-CHASE");
});

test("buildCrossTaskMatrix sorts Dice descending and HD95 ascending", () => {
  const rows = [
    mk("B-EXP-015", "B", "nnunet", "chase_db1", 0.8, { all_hd95: 15 }),
    mk("B-EXP-016", "B", "nnunet", "duke_dme", 0.6, { all_hd95: 75 }),
    mk("B-EXP-055", "B", "nnunet", "octa500_faz", 1.0, { all_hd95: 4 }),
    mk("B-EXP-017", "B", "nnunet", "ultrasound", 0.4, { all_hd95: 46 }),
    mk("B-EXP-001", "B", "unet", "chase_db1", 0.7, { all_hd95: 25 }),
    mk("B-EXP-002", "B", "unet", "duke_dme", 0.4, { all_hd95: 215 }),
    mk("B-EXP-054", "B", "unet", "octa500_faz", 0.9, { all_hd95: 5 }),
    mk("B-EXP-003", "B", "unet", "ultrasound", 0.4, { all_hd95: 80 }),
  ];
  const byDice = buildCrossTaskMatrix(rows, "dice");
  assert.equal(byDice[0].spec.key, "nnunet");
  assert.ok(Math.abs(byDice[0].meanValue - 0.7) < 1e-12);
  assert.equal(byDice[1].spec.key, "unet");

  const byHd95 = buildCrossTaskMatrix(rows, "hd95");
  assert.equal(byHd95[0].spec.key, "nnunet");
  assert.ok(Math.abs(byHd95[0].meanValue - 35) < 1e-12);
  assert.equal(byHd95[1].spec.key, "unet");
  assert.ok(Math.abs(byHd95[1].meanValue - 81.25) < 1e-12);
});

test("buildRouteEvolution computes exact baseline-to-improved delta and peak task gain", () => {
  const rows = [
    mk("C-EXP-001", "C", "medsam", "chase_db1", 0.15, { prompt_protocol: "auto" }),
    mk("C-EXP-002", "C", "medsam", "duke_dme", 0.05, { prompt_protocol: "auto" }),
    mk("EXP-FAZ-005", "C", "medsam", "octa500_faz", 0.85, { prompt_protocol: "auto" }),
    mk("C-EXP-003", "C", "medsam", "ultrasound", 0.15, { prompt_protocol: "auto" }),
    mk("EXP-SEGMOTE-CHASE", "C", "medsam_ft", "chase_db1", 0.75, { prompt_protocol: "auto" }),
    mk("EXP-SEGMOTE-DUKE", "C", "medsam_ft", "duke_dme", 0.45, { prompt_protocol: "auto" }),
    mk("EXP-SEGMOTE-OCTA", "C", "medsam_ft", "octa500_faz", 0.95, { prompt_protocol: "auto" }),
    mk("EXP-SEGMOTE-US", "C", "medsam_ft", "ultrasound", 0.65, { prompt_protocol: "auto" }),
  ];
  const evo = buildRouteEvolution(rows);
  const c = evo.find((e) => e.owner === "C");
  assert.ok(Math.abs(c.baselineMean - 0.3) < 1e-12);
  assert.ok(Math.abs(c.improvedMean - 0.7) < 1e-12);
  assert.ok(Math.abs(c.delta - 0.4) < 1e-12);
  assert.equal(c.maxTaskGainTask, "chase_db1");
  assert.ok(Math.abs(c.maxTaskGain - 0.6) < 1e-12);
});

test("selectTaskRows separates representative, all ablations, and oracle cleanly", () => {
  const rows = [
    mk("B-EXP-055", "B", "nnunet", "octa500_faz", 0.98),
    mk("EXP-FAZ-002", "C", "medsam_ft", "octa500_faz", 0.9519, { prompt_protocol: "auto" }),
    mk("EXP-FAZ-006", "C", "medsam", "octa500_faz", 0.9007, { prompt_protocol: "oracle" }),
  ];
  assert.deepEqual(
    selectTaskRows(rows, "octa500_faz", "representative", "ALL").map((r) => r.experiment_id),
    ["B-EXP-055"],
  );
  assert.deepEqual(
    selectTaskRows(rows, "octa500_faz", "all", "ALL").map((r) => r.experiment_id),
    ["B-EXP-055", "EXP-FAZ-002"],
  );
  assert.deepEqual(
    selectTaskRows(rows, "octa500_faz", "oracle", "ALL").map((r) => r.experiment_id),
    ["EXP-FAZ-006"],
  );
});

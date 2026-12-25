import assert from "node:assert/strict";
import test from "node:test";
import { comparisonOrder, improvementOverOriginal } from "../src/lib/comparisonMetrics.ts";

const row = (model_id, dice, extra = {}) => ({
  model_id, model_name: model_id, task_id: "octa500_faz", gt_png: "same-case-gt",
  metrics: dice == null ? null : { dice }, mock: false, available: true, ...extra,
});

test("screenshot regression: each enhanced method uses its own original, not MedSAM", () => {
  const rows = [row("otsu", .0958), row("adaptive_threshold", .3579), row("medsam", .7150),
    row("otsu_v2", .1971), row("adaptive_threshold_v2", .9429), row("medsam_ft", .9808)];
  for (const [id, reference, expected] of [["otsu_v2", "otsu", .1013],
    ["adaptive_threshold_v2", "adaptive_threshold", .5850], ["medsam_ft", "medsam", .2658]]) {
    const actual = improvementOverOriginal(rows.find(r => r.model_id === id), rows);
    assert.equal(actual.referenceId, reference);
    assert.ok(Math.abs(actual.delta - expected) < 1e-12);
  }
  for (const original of rows.slice(0, 3)) assert.equal(improvementOverOriginal(original, rows), null);
});

test("missing, failed, mock, different-task or different-GT originals never produce a delta", () => {
  const improved = row("otsu_v2", .6);
  for (const original of [row("medsam", .9), row("otsu", null), row("otsu", .2, { error: "failed" }),
    row("otsu", .2, { available: false }), row("otsu", .2, { mock: true }),
    row("otsu", .2, { task_id: "duke_dme" }), row("otsu", .2, { gt_png: "another-gt" })]) {
    assert.equal(improvementOverOriginal(improved, [original, improved]), null);
  }
  assert.equal(improvementOverOriginal({ ...improved, gt_png: null }, [row("otsu", .2)]), null);
});

test("zero Dice is valid and a real regression remains negative", () => {
  const improved = row("otsu_v2", 0);
  assert.equal(improvementOverOriginal(improved, [row("otsu", .2), improved]).delta, -.2);
  assert.equal(improvementOverOriginal(row("otsu_v2", .2), [row("otsu", 0)]).delta, .2);
});

test("display groups each original with its enhancement", () => {
  const ids = ["medsam_ft", "adaptive_threshold_v2", "otsu", "medsam", "otsu_v2", "adaptive_threshold", "segformer_b2", "nnunet", "unet", "unetplusplus"];
  assert.deepEqual(ids.sort((a, b) => comparisonOrder(a) - comparisonOrder(b)),
    ["otsu", "otsu_v2", "adaptive_threshold", "adaptive_threshold_v2", "unet", "unetplusplus", "nnunet", "segformer_b2", "medsam", "medsam_ft"]);
});

test("Member B U-Net family enhancements compare against U-Net baseline", () => {
  const rows = [row("unet", 0.77), row("unetplusplus", 0.79), row("nnunet", 0.81), row("segformer_b2", 0.78)];
  assert.equal(improvementOverOriginal(rows[1], rows).referenceId, "unet");
  assert.ok(Math.abs(improvementOverOriginal(rows[1], rows).delta - 0.02) < 1e-12);
  assert.equal(improvementOverOriginal(rows[2], rows).referenceId, "unet");
  assert.ok(Math.abs(improvementOverOriginal(rows[2], rows).delta - 0.04) < 1e-12);
  assert.equal(improvementOverOriginal(rows[3], rows), null);
});

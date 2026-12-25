import assert from "node:assert/strict";
import test from "node:test";
import { isImprovedThreshold, thresholdVersion, traditionalFamily } from "../src/lib/modelSelection.ts";

test("each traditional family switches between its own original and improved IDs", () => {
  for (const [family, improved] of [["otsu", "otsu_v2"], ["adaptive_threshold", "adaptive_threshold_v2"]]) {
    assert.equal(traditionalFamily(family), family);
    assert.equal(traditionalFamily(improved), family);
    assert.equal(thresholdVersion(family, false), family);
    assert.equal(thresholdVersion(family, true), improved);
    assert.equal(isImprovedThreshold(family), false);
    assert.equal(isImprovedThreshold(improved), true);
  }
});

test("V3 and neural models cannot be misclassified as an Otsu or adaptive version", () => {
  for (const id of ["member_a_v3", "member_a_v3_gate", "traditional_improved", "medsam", "medsam_ft", "unet", "unetplusplus", "nnunet", "segformer_b2", "swin_unet"]) {
    assert.equal(traditionalFamily(id), null);
    assert.equal(isImprovedThreshold(id), false);
  }
});

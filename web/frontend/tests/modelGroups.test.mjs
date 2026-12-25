import assert from "node:assert/strict";
import test from "node:test";
import {
  groupModelsByRoute,
  selectPresetModelIds,
} from "../src/lib/modelGroups.ts";

const readyTasks = {
  chase_db1: { available: true, reason: "", config_path: "c", checkpoint_sha256: null },
  duke_dme: { available: true, reason: "", config_path: "c", checkpoint_sha256: null },
  octa500_faz: { available: true, reason: "", config_path: "c", checkpoint_sha256: null },
  ultrasound: { available: true, reason: "", config_path: "c", checkpoint_sha256: null },
};

const mkModel = (id, name, owner) => ({
  id,
  name,
  category: "cat",
  owner,
  prompt_required: id === "medsam",
  summary: "s",
  tasks: readyTasks,
});

const catalog = [
  mkModel("otsu", "Otsu · 原版", "成员 A"),
  mkModel("adaptive_threshold", "自适应阈值 · 原版", "成员 A"),
  mkModel("unet", "U-Net", "成员 B"),
  mkModel("nnunet", "nnU-Net 2D", "成员 B"),
  mkModel("unetplusplus", "U-Net++", "成员 B"),
  mkModel("segformer_b2", "SegFormer-B2", "成员 B"),
  mkModel("medsam", "MedSAM", "成员 C"),
  mkModel("otsu_v2", "Otsu · 改进版", "成员 A"),
  mkModel("adaptive_threshold_v2", "自适应阈值 · 改进版", "成员 A"),
  mkModel("medsam_ft", "MedSAM (Joint-LoRA + SegMoTE)", "成员 C"),
  mkModel("mock", "开发 Mock", "公共"),
];

test("groupModelsByRoute folds 10 real models into 3 routes and 7 clean families", () => {
  const groups = groupModelsByRoute(catalog);
  assert.deepEqual(groups.map((g) => g.route.key), ["A", "B", "C"]);
  assert.equal(groups[0].families.length, 2);
  assert.deepEqual(groups[0].families[0].versions.map((v) => v.model.id), ["otsu", "otsu_v2"]);
  assert.deepEqual(groups[0].families[1].versions.map((v) => v.model.id), ["adaptive_threshold", "adaptive_threshold_v2"]);
  assert.deepEqual(groups[1].families.map((f) => f.versions[0].model.id), ["unet", "unetplusplus", "nnunet", "segformer_b2"]);
  assert.deepEqual(groups[2].families[0].versions.map((v) => v.model.id), ["medsam", "medsam_ft"]);
  assert.ok(groups.every((g) => g.families.every((f) => f.fullyReady)));
});

test("selectPresetModelIds supports all, representative 8, and per-route slices", () => {
  const real = catalog.filter((m) => m.id !== "mock");
  assert.equal(selectPresetModelIds(real, "all").length, 10);
  assert.deepEqual(
    selectPresetModelIds(real, "representative").sort(),
    ["adaptive_threshold_v2", "medsam", "medsam_ft", "nnunet", "otsu_v2", "segformer_b2", "unet", "unetplusplus"],
  );
  assert.deepEqual(
    selectPresetModelIds(real, "A").sort(),
    ["adaptive_threshold", "adaptive_threshold_v2", "otsu", "otsu_v2"],
  );
  assert.deepEqual(
    selectPresetModelIds(real, "B").sort(),
    ["nnunet", "segformer_b2", "unet", "unetplusplus"],
  );
  assert.deepEqual(
    selectPresetModelIds(real, "C").sort(),
    ["medsam", "medsam_ft"],
  );
});

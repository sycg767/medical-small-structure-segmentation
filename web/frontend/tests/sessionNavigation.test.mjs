import assert from "node:assert/strict";
import { beforeEach, test } from "node:test";
import { useStudio } from "../src/stores/useStudio.ts";

const image = {
  label: "synthetic-sample", imageUri: "synthetic-image-uri", imageB64: "synthetic-image",
  width: 16, height: 16, gtUri: "synthetic-gt-uri", gtB64: "synthetic-gt",
};
const result = { model_id: "otsu", task_id: "chase_db1", metrics: { dice: 0.5 }, mask_png: "synthetic-mask" };
const state = () => useStudio.getState();

beforeEach(() => useStudio.setState(useStudio.getInitialState(), true));

test("page round trips retain preferences and the same image, prompts and results", () => {
  state().setLoadedImage(image);
  state().setBoxes([[1, 1, 8, 8]], "manual");
  state().setResult(result);
  state().setCompareResults([result]);
  state().setSingleView({ display: "mask", advanced: true });
  state().setCompareView({ display: "mask", preset: "custom", selectedIds: ["otsu"] });
  state().setBenchmarkView({ task: "duke_dme", metric: "hd95", scope: "all", owner: "B", registryOpen: true });
  const before = state();
  for (const page of ["comparison", "benchmark", "demo"]) state().setPage(page);
  for (const key of ["imageUri", "imageSize", "gtUri", "boxes", "result", "compareResults", "singleView", "compareView", "benchmarkView"]) {
    assert.strictEqual(state()[key], before[key], key);
  }
});

test("analysis browsing never changes the live image; a new live task updates its default analysis task", () => {
  state().setLoadedImage(image);
  state().setResult(result);
  state().setCompareResults([result]);
  state().setBenchmarkView({ task: "duke_dme", metric: "iou" });
  assert.equal(state().task, "chase_db1");
  assert.equal(state().imageUri, image.imageUri);
  assert.strictEqual(state().result, result);
  state().setTask("ultrasound");
  assert.equal(state().benchmarkView.task, "ultrasound");
  assert.equal(state().benchmarkView.metric, "iou");
  assert.equal(state().imageUri, null);
  assert.equal(state().result, null);
  assert.deepEqual(state().compareResults, []);
});

test("new images clear input-bound outputs and prompt mode but retain model choices and settings visibility", () => {
  state().setLoadedImage(image);
  state().setSingleView({ display: "error", advanced: true, promptMode: "manual" });
  state().setCompareView({ display: "error", preset: "custom", selectedIds: ["otsu_v2"] });
  state().setResult(result);
  state().setCompareResults([result]);
  state().setLoadedImage({ ...image, label: "second-sample", gtUri: null, gtB64: null });
  assert.deepEqual(state().singleView, { display: "highlight", advanced: true, promptMode: "auto" });
  assert.deepEqual(state().compareView, { display: "highlight", preset: "custom", selectedIds: ["otsu_v2"] });
  assert.equal(state().result, null);
  assert.deepEqual(state().compareResults, []);
});

test("removing GT clears both results and error views without discarding the source image", () => {
  state().setLoadedImage(image);
  state().setSingleView({ display: "error" });
  state().setCompareView({ display: "error" });
  state().setResult(result);
  state().setCompareResults([result]);
  state().setGt(null, null);
  assert.equal(state().imageUri, image.imageUri);
  assert.equal(state().singleView.display, "highlight");
  assert.equal(state().compareView.display, "highlight");
  assert.equal(state().result, null);
  assert.deepEqual(state().compareResults, []);
});

test("an intentionally empty comparison selection and manual mode without a box survive navigation", () => {
  state().setCompareView({ preset: "custom", selectedIds: [] });
  state().setBoxes([], "manual");
  state().setPage("comparison");
  state().setPage("demo");
  assert.deepEqual(state().compareView.selectedIds, []);
  assert.equal(state().compareView.preset, "custom");
  assert.equal(state().singleView.promptMode, "manual");
  state().setBoxes([[1, 1, 8, 8]], "auto");
  assert.equal(state().singleView.promptMode, "auto");
});

test("changing the segmentation model resets only its input-bound view, leaving comparison preferences intact", () => {
  state().setLoadedImage(image);
  state().setSingleView({ display: "mask", advanced: true, promptMode: "manual" });
  state().setCompareView({ display: "mask", preset: "B" });
  state().setResult(result);
  state().setModel("unet");
  assert.equal(state().result, null);
  assert.equal(state().imageUri, image.imageUri);
  assert.deepEqual(state().singleView, { display: "highlight", advanced: true, promptMode: "auto" });
  assert.equal(state().compareView.display, "mask");
  assert.equal(state().compareView.preset, "B");
});

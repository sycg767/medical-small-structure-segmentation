"use strict";

const $ = id => document.getElementById(id);
const source = $("source");
const task = $("task");
const model = $("model");
const values = {dice: "Dice", iou: "IoU", precision: "Precision", recall: "Recall", hd95: "HD95 (px)"};
let catalog, image, encodedImage, mask, boxes = [], drag, result;
let revision = 0;
let urls = [];

function status(message, isError = false) {
  $("status").textContent = message;
  $("status").dataset.error = String(isError);
}

async function request(path, data) {
  const args = data ? {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(data)} : {};
  const response = await fetch(path, args);
  const payload = await response.json();
  if (!response.ok) throw new Error(payload.error);
  return payload;
}

async function encodedFile(id) {
  const file = $(id).files[0];
  if (!file) return null;
  if (file.size > 32 * 1024 * 1024) throw new Error("单个文件不得超过 32 MiB。");
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result.split(",", 2)[1]);
    reader.onerror = () => reject(new Error("文件读取失败。"));
    reader.readAsDataURL(file);
  });
}

async function decodeImage(src) {
  const decoded = new Image();
  decoded.src = src;
  await decoded.decode();
  return decoded;
}

function canRun() {
  $("run").disabled = !image || !model.value || (model.value === "medsam" && boxes.length === 0);
}

function resetResults() {
  revision++;
  mask = result = null;
  ["mask", "overlay", "metrics", "exports", "mock"].forEach(id => { $(id).hidden = true; });
  $("metrics-empty").hidden = false;
  $("metrics-empty").textContent = "上传真实标注后计算。";
  urls.forEach(url => URL.revokeObjectURL(url));
  urls = [];
  canRun();
}

function displaySource(temporary) {
  $("box-count").textContent = `${boxes.length} 个框`;
  if (!image) return;
  source.hidden = false;
  source.width = image.width;
  source.height = image.height;
  const context = source.getContext("2d");
  context.drawImage(image, 0, 0);
  context.strokeStyle = "#83e8be";
  context.lineWidth = Math.max(2, source.width / 220);
  const shown = temporary ? [...boxes, temporary] : boxes;
  shown.forEach(([x0, y0, x1, y1]) => context.strokeRect(x0, y0, x1 - x0, y1 - y0));
}

function showModels() {
  const previous = model.value;
  model.replaceChildren();
  for (const row of catalog.models[task.value]) {
    const option = new Option(row.reason ? `${row.title} · ${row.reason}` : row.title, row.id);
    option.disabled = !row.available;
    model.add(option);
  }
  const choice = Array.from(model.options).filter(option => !option.disabled);
  model.value = choice.find(option => option.value === previous)?.value || choice[0]?.value || "";
  modelChanged();
}

function modelChanged() {
  const accepts = model.value === "medsam";
  $("box-controls").hidden = !accepts;
  source.dataset.boxes = String(accepts);
  boxes = [];
  resetResults();
  displaySource();
  status(model.value ? (accepts ? "在原图上画框后开始分割。" : "选择原图后开始分割。") : "当前任务缺少可加载模型。");
}

function coords(event) {
  const rect = source.getBoundingClientRect();
  return [
    Math.max(0, Math.min(source.width, (event.clientX - rect.left) * source.width / rect.width)),
    Math.max(0, Math.min(source.height, (event.clientY - rect.top) * source.height / rect.height)),
  ];
}

function boxFrom(a, b) {
  return [Math.floor(Math.min(a[0], b[0])), Math.floor(Math.min(a[1], b[1])),
    Math.ceil(Math.max(a[0], b[0])), Math.ceil(Math.max(a[1], b[1]))];
}

function addBox(box) {
  if (!image || box.length !== 4 || !box.every(Number.isInteger) || box[0] < 0 || box[1] < 0
      || box[0] >= box[2] || box[1] >= box[3] || box[2] > image.width || box[3] > image.height) {
    status("框须在原图内，且宽高大于零。", true);
    return;
  }
  boxes.push(box);
  resetResults();
  displaySource();
  status(`已添加框 (${box.join(", ")})。`);
}

source.addEventListener("pointerdown", event => {
  if (model.value !== "medsam" || !image || event.button !== 0) return;
  drag = coords(event);
  source.setPointerCapture(event.pointerId);
});
source.addEventListener("pointermove", event => {
  if (drag) displaySource(boxFrom(drag, coords(event)));
});
source.addEventListener("pointerup", event => {
  if (!drag) return;
  const point = coords(event);
  const start = drag;
  drag = null;
  displaySource();
  if (Math.abs(point[0] - start[0]) >= 1 && Math.abs(point[1] - start[1]) >= 1) addBox(boxFrom(start, point));
});
source.addEventListener("pointercancel", () => { drag = null; displaySource(); });

function drawOverlay() {
  if (!mask) return;
  const overlay = $("overlay");
  overlay.width = image.width;
  overlay.height = image.height;
  const output = overlay.getContext("2d");
  output.drawImage(image, 0, 0);
  const pixels = output.getImageData(0, 0, image.width, image.height);
  const regions = $("mask").getContext("2d").getImageData(0, 0, image.width, image.height);
  const alpha = Number($("opacity").value) / 100;
  const highlight = [60, 232, 174];
  for (let i = 0; i < pixels.data.length; i += 4) {
    if (regions.data[i]) for (let c = 0; c < 3; c++) pixels.data[i + c] = (1 - alpha) * pixels.data[i + c] + alpha * highlight[c];
  }
  output.putImageData(pixels, 0, 0);
}

function exportUrl(id, mime, content) {
  const url = URL.createObjectURL(new Blob([content], {type: mime}));
  $(id).href = url;
  urls.push(url);
}

function showResults() {
  const canvas = $("mask");
  canvas.width = image.width;
  canvas.height = image.height;
  canvas.getContext("2d").drawImage(mask, 0, 0);
  canvas.hidden = $("overlay").hidden = false;
  drawOverlay();
  $("mock").hidden = !result.mock;
  $("metrics-empty").hidden = Boolean(result.metrics);
  $("metrics-empty").textContent = "未提供真实标注。";
  const metrics = $("metrics");
  metrics.hidden = !result.metrics;
  metrics.replaceChildren();
  if (result.metrics) for (const [key, label] of Object.entries(values)) {
    const item = document.createElement("div");
    const title = document.createElement("dt");
    title.textContent = label;
    const value = document.createElement("dd");
    value.textContent = result.metrics[key]?.toFixed(4) ?? "N/A";
    item.append(title, value);
    metrics.append(item);
  }
  const {mask_png, metrics: scores, ...record} = result;
  $("download-mask").href = mask_png;
  exportUrl("download-json", "application/json", JSON.stringify({...record, metrics: scores}, null, 2));
  const flat = {...record, ...(scores || {})};
  const csv = value => `"${String(value ?? "").replaceAll('"', '""')}"`;
  flat.boxes = JSON.stringify(flat.boxes);
  exportUrl("download-csv", "text/csv", `${Object.keys(flat).map(csv).join(",")}\r\n${Object.values(flat).map(csv).join(",")}\r\n`);
  $("exports").hidden = false;
}

task.addEventListener("change", showModels);
model.addEventListener("change", modelChanged);
$("opacity").addEventListener("input", drawOverlay);
$("gt-file").addEventListener("change", resetResults);
$("add").addEventListener("click", () => addBox($("box-input").value.split(",").map(value => value.trim() ? Number(value) : NaN)));
$("clear").addEventListener("click", () => { boxes = []; resetResults(); displaySource(); });
$("image-file").addEventListener("change", async () => {
  image = encodedImage = null;
  source.hidden = true;
  boxes = [];
  resetResults();
  displaySource();
  const file = $("image-file").files[0];
  if (!file) return;
  try {
    const data = await encodedFile("image-file");
    const preview = await request("/preview", {image: data});
    const decoded = await decodeImage(preview.image_png);
    if (file !== $("image-file").files[0]) return;
    encodedImage = data;
    image = decoded;
    displaySource();
    canRun();
    status(`已载入 ${preview.width} × ${preview.height} px。`);
  } catch (error) { if (file === $("image-file").files[0]) status(error.message, true); }
});
$("run").addEventListener("click", async () => {
  resetResults();
  const version = revision;
  const input = {image: encodedImage, task: task.value, model: model.value, boxes: [...boxes]};
  $("run").disabled = true;
  status("正在分割…");
  try {
    const next = await request("/infer", {...input, gt: await encodedFile("gt-file")});
    const decoded = await decodeImage(next.mask_png);
    if (version !== revision) return;
    mask = decoded;
    result = next;
    showResults();
    status(`${next.mock ? "开发 Mock · " : ""}分割完成，推理 ${next.inference_ms.toFixed(1)} ms。`);
  } catch (error) { if (version === revision) status(error.message, true); }
  finally { if (version === revision) canRun(); }
});

request("/registry").then(data => {
  catalog = data;
  for (const [id, title] of Object.entries(data.tasks)) task.add(new Option(title, id));
  $("device").textContent = data.device;
  showModels();
}).catch(error => status(error.message, true));

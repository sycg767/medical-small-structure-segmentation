"use strict";

const $ = id => document.getElementById(id);
const source = $("source");
const task = $("task");
const model = $("model");

const METRICS_META = [
  {key: "dice", label: "Dice"},
  {key: "iou", label: "IoU"},
  {key: "precision", label: "Precision"},
  {key: "recall", label: "Recall"},
  {key: "hd95", label: "HD95 (px)"},
];

let catalog = null;
let image = null;
let encodedImage = null;
let sampleGtB64 = null;
let gtImage = null;
let mask = null;
let boxes = [];
let promptSource = "manual";
let highlightBoxIdx = -1;
let drag = null;
let result = null;
let revision = 0;
let urls = [];
let overlayMode = "fill";
let overlayColor = [37, 99, 235];
let splitRatio = 0.5;
let benchRows = [];

function toast(message) {
  const node = document.createElement("div");
  node.className = "toast";
  node.textContent = message;
  $("toast-host").appendChild(node);
  setTimeout(() => {
    node.style.opacity = "0";
    node.style.transition = "opacity 0.18s";
    setTimeout(() => node.remove(), 200);
  }, 2000);
}

function status(message, isError = false) {
  $("status").textContent = message;
  $("status").dataset.error = String(isError);
}

async function request(path, data) {
  const args = data ? {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(data)} : {};
  const response = await fetch(path, args);
  const payload = await response.json();
  if (!response.ok) throw new Error(payload.error || "请求失败");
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
  $("mask-empty").hidden = false;
  $("overlay-empty").hidden = false;
  $("split-wrap").hidden = true;
  $("split-empty").hidden = false;
  $("run-badges").replaceChildren();
  $("metrics-empty").hidden = false;
  $("metrics-empty").textContent = "上传真实标注后自动计算 Dice / IoU / Precision / Recall / HD95。";
  urls.forEach(url => URL.revokeObjectURL(url));
  urls = [];
  canRun();
}

function renderBoxChips() {
  const host = $("box-chips");
  host.replaceChildren();
  boxes.forEach((box, idx) => {
    const chip = document.createElement("span");
    chip.className = "box-chip";
    chip.textContent = `#${idx + 1} [${box.join(",")}]`;
    chip.addEventListener("mouseenter", () => { highlightBoxIdx = idx; displaySource(); });
    chip.addEventListener("mouseleave", () => { highlightBoxIdx = -1; displaySource(); });
    const del = document.createElement("button");
    del.type = "button";
    del.textContent = "×";
    del.title = "删除该框";
    del.addEventListener("click", () => {
      boxes.splice(idx, 1);
      highlightBoxIdx = -1;
      resetResults();
      displaySource();
      renderBoxChips();
    });
    chip.appendChild(del);
    host.appendChild(chip);
  });
}

function displaySource(temporary) {
  $("box-count").textContent = `${boxes.length} 个框`;
  if (!image) {
    source.hidden = true;
    $("source-empty").hidden = false;
    $("source-dim").textContent = "SOURCE";
    return;
  }
  $("source-empty").hidden = true;
  source.hidden = false;
  $("source-dim").textContent = `${image.width}×${image.height}`;
  source.width = image.width;
  source.height = image.height;
  const ctx = source.getContext("2d");
  ctx.drawImage(image, 0, 0);
  const lineW = Math.max(2, source.width / 240);
  boxes.forEach(([x0, y0, x1, y1], idx) => {
    const active = idx === highlightBoxIdx;
    ctx.strokeStyle = active ? "#f59e0b" : "#3b82f6";
    ctx.lineWidth = active ? lineW * 1.5 : lineW;
    ctx.strokeRect(x0, y0, x1 - x0, y1 - y0);
  });
  if (temporary) {
    const [x0, y0, x1, y1] = temporary;
    ctx.save();
    ctx.strokeStyle = "#ffffff";
    ctx.lineWidth = lineW;
    ctx.setLineDash([lineW * 3, lineW * 2]);
    ctx.strokeRect(x0, y0, x1 - x0, y1 - y0);
    ctx.restore();
  }
}

function showModels() {
  const previous = model.value;
  model.replaceChildren();
  for (const row of catalog.models[task.value]) {
    const option = new Option(row.reason ? `${row.title}（${row.reason}）` : row.title, row.id);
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
  promptSource = "manual";
  renderBoxChips();
  resetResults();
  displaySource();
  status(model.value ? (accepts ? "在原图上画框或点击「生成自动提示框」。" : "选择原图后点击开始分割。") : "当前任务缺少可加载模型。");
}

async function refreshSamples() {
  try {
    const data = await request(`/samples?task=${encodeURIComponent(task.value)}`);
    const box = $("sample-loader");
    if (!data.available || !data.samples.length) {
      box.hidden = true;
      return;
    }
    box.hidden = false;
    $("sample-total").textContent = `${data.total_test} 张`;
    const sel = $("sample-select");
    sel.replaceChildren();
    for (const row of data.samples) {
      const badge = row.has_foreground ? "正" : "阴";
      sel.add(new Option(`${row.sample_id} [${badge}] ${row.width}×${row.height}`, row.sample_id));
    }
  } catch {
    $("sample-loader").hidden = true;
  }
}

function coords(event) {
  const rect = source.getBoundingClientRect();
  return [
    Math.max(0, Math.min(source.width, (event.clientX - rect.left) * source.width / rect.width)),
    Math.max(0, Math.min(source.height, (event.clientY - rect.top) * source.height / rect.height)),
  ];
}

function addBox(x0, y0, x1, y1) {
  const box = [Math.round(Math.min(x0, x1)), Math.round(Math.min(y0, y1)), Math.round(Math.max(x0, x1)), Math.round(Math.max(y0, y1))];
  if (box[2] - box[0] < 2 || box[3] - box[1] < 2) return;
  boxes.push(box);
  promptSource = "manual";
  resetResults();
  displaySource();
  renderBoxChips();
  canRun();
}

function renderOverlayToCanvas(targetCanvas, srcImg, maskImg, gtImg) {
  const w = srcImg.width, h = srcImg.height;
  targetCanvas.width = w;
  targetCanvas.height = h;
  const ctx = targetCanvas.getContext("2d");
  ctx.drawImage(srcImg, 0, 0);

  const alpha = Number($("opacity").value) / 100;
  if (alpha <= 0) return;

  const baseData = ctx.getImageData(0, 0, w, h);
  const b = baseData.data;

  const mCanvas = document.createElement("canvas");
  mCanvas.width = w; mCanvas.height = h;
  const mCtx = mCanvas.getContext("2d");
  mCtx.drawImage(maskImg, 0, 0);
  const m = mCtx.getImageData(0, 0, w, h).data;

  let g = null;
  if (overlayMode === "error" && gtImg) {
    const gCanvas = document.createElement("canvas");
    gCanvas.width = w; gCanvas.height = h;
    const gCtx = gCanvas.getContext("2d");
    gCtx.drawImage(gtImg, 0, 0);
    g = gCtx.getImageData(0, 0, w, h).data;
  }

  const [cr, cg, cb] = overlayColor;
  const blend = (i, r, gr, bl, a) => {
    b[i] = Math.round(b[i] * (1 - a) + r * a);
    b[i + 1] = Math.round(b[i + 1] * (1 - a) + gr * a);
    b[i + 2] = Math.round(b[i + 2] * (1 - a) + bl * a);
  };

  if (overlayMode === "error" && g) {
    for (let i = 0; i < b.length; i += 4) {
      const predOn = m[i] > 127;
      const gtOn = g[i] > 127;
      if (predOn && gtOn) blend(i, 16, 185, 129, alpha);
      else if (predOn && !gtOn) blend(i, 225, 29, 72, alpha);
      else if (!predOn && gtOn) blend(i, 37, 99, 235, alpha);
    }
  } else if (overlayMode === "contour") {
    const isOn = (x, y) => (x >= 0 && y >= 0 && x < w && y < h) && m[(y * w + x) * 4] > 127;
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const i = (y * w + x) * 4;
        if (m[i] <= 127) continue;
        const edge = !isOn(x - 1, y) || !isOn(x + 1, y) || !isOn(x, y - 1) || !isOn(x, y + 1);
        blend(i, cr, cg, cb, edge ? Math.min(1, alpha + 0.45) : alpha * 0.18);
      }
    }
  } else {
    for (let i = 0; i < b.length; i += 4) {
      if (m[i] > 127) blend(i, cr, cg, cb, alpha);
    }
  }
  ctx.putImageData(baseData, 0, 0);
}

function drawOverlay() {
  if (!image || !mask) return;
  const showErrorLegend = overlayMode === "error" && Boolean(gtImage);
  $("error-legend").hidden = !showErrorLegend;
  $("grid-error-legend").hidden = !showErrorLegend;
  $("overlay-tag").textContent = overlayMode === "error" ? (gtImage ? "TP/FP/FN" : "OVERLAY") : overlayMode.toUpperCase();

  $("mask-empty").hidden = true;
  $("overlay-empty").hidden = true;

  const maskCanvas = $("mask");
  maskCanvas.hidden = false;
  maskCanvas.width = mask.width;
  maskCanvas.height = mask.height;
  maskCanvas.getContext("2d").drawImage(mask, 0, 0);

  const overlay = $("overlay");
  overlay.hidden = false;
  renderOverlayToCanvas(overlay, image, mask, gtImage);

  $("split-empty").hidden = true;
  $("split-wrap").hidden = false;
  const baseCanvas = $("split-base");
  baseCanvas.width = image.width;
  baseCanvas.height = image.height;
  baseCanvas.getContext("2d").drawImage(image, 0, 0);

  const afterCanvas = $("split-after");
  afterCanvas.width = overlay.width;
  afterCanvas.height = overlay.height;
  afterCanvas.getContext("2d").drawImage(overlay, 0, 0);
  updateSplitPosition(splitRatio);

  $("download-overlay").href = overlay.toDataURL("image/png");
}

function updateSplitPosition(ratio) {
  splitRatio = Math.max(0.02, Math.min(0.98, ratio));
  const pct = (splitRatio * 100).toFixed(2);
  $("split-top").style.clipPath = `inset(0 ${(100 - splitRatio * 100).toFixed(2)}% 0 0)`;
  $("split-handle").style.left = `${pct}%`;
}

function renderMetrics(metrics) {
  const list = $("metrics");
  list.replaceChildren();
  for (const item of METRICS_META) {
    const raw = metrics[item.key];
    const cell = document.createElement("div");
    cell.className = "metric-cell";
    const dt = document.createElement("dt");
    dt.textContent = item.label;
    const dd = document.createElement("dd");
    dd.textContent = raw === null ? "N/A" : item.key === "hd95" ? raw.toFixed(2) : raw.toFixed(4);
    cell.append(dt, dd);
    list.appendChild(cell);
  }
}

function showExports(data) {
  urls.forEach(url => URL.revokeObjectURL(url));
  const {mask_png, gt_png, ...metadata} = data;
  const jsonUrl = URL.createObjectURL(new Blob([JSON.stringify(metadata, null, 2)], {type: "application/json"}));
  const rows = [
    ["field", "value"],
    ["task_id", data.task_id],
    ["model_id", data.model_id],
    ["prompt_source", data.prompt_source],
    ["inference_ms", data.inference_ms.toFixed(2)],
    ["mock", data.mock],
    ...METRICS_META.map(m => [m.key, data.metrics?.[m.key] ?? ""]),
  ];
  const csv = rows.map(row => row.map(v => `"${String(v).replaceAll('"', '""')}"`).join(",")).join("\n") + "\n";
  const csvUrl = URL.createObjectURL(new Blob([csv], {type: "text/csv;charset=utf-8"}));
  urls = [jsonUrl, csvUrl];

  $("download-mask").href = mask_png;
  $("download-json").href = jsonUrl;
  $("download-csv").href = csvUrl;
  $("exports").hidden = false;

  const badges = $("run-badges");
  badges.replaceChildren();
  const parts = [`${data.inference_ms.toFixed(1)} ms`, `prompt: ${data.prompt_source}`];
  if (data.checkpoint_sha256) parts.push(`ckpt: ${data.checkpoint_sha256.slice(0, 8)}`);
  for (const text of parts) {
    const s = document.createElement("span");
    s.textContent = text;
    badges.appendChild(s);
  }
}

async function loadImageInput() {
  resetResults();
  image = encodedImage = gtImage = null;
  sampleGtB64 = null;
  boxes = [];
  promptSource = "manual";
  renderBoxChips();
  $("gt-file").value = "";
  $("gt-name").textContent = "选择二值标注文件…";
  const file = $("image-file").files[0];
  $("image-name").textContent = file ? file.name : "选择 PNG / JPG / TIF…";
  if (!file) {
    displaySource();
    return;
  }
  const token = ++revision;
  try {
    status("正在读取原图…");
    const encoded = await encodedFile("image-file");
    const preview = await request("/preview", {image: encoded});
    const decoded = await decodeImage(preview.image_png);
    if (token !== revision) return;
    encodedImage = encoded;
    image = decoded;
    displaySource();
    canRun();
    status(`已载入 ${preview.width}×${preview.height}。`);
  } catch (error) {
    if (token !== revision) return;
    displaySource();
    canRun();
    status(error.message, true);
  }
}

async function runInference() {
  const token = ++revision;
  $("run").disabled = true;
  $("run").textContent = "推理中…";
  status("正在执行模型推理…");
  try {
    const uploadedGt = await encodedFile("gt-file");
    const gtB64 = uploadedGt || sampleGtB64;
    const data = await request("/infer", {
      task: task.value,
      model: model.value,
      image: encodedImage,
      gt: gtB64,
      boxes: model.value === "medsam" ? boxes : [],
      prompt_source: model.value === "medsam" ? promptSource : "none",
    });
    const decodedMask = await decodeImage(data.mask_png);
    const decodedGt = data.gt_png ? await decodeImage(data.gt_png) : null;
    if (token !== revision) return;
    result = data;
    mask = decodedMask;
    gtImage = decodedGt;
    drawOverlay();
    $("mock").hidden = !data.mock;
    if (data.metrics) {
      renderMetrics(data.metrics);
      $("metrics").hidden = false;
      $("metrics-empty").hidden = true;
    } else {
      $("metrics").hidden = true;
      $("metrics-empty").hidden = false;
      $("metrics-empty").textContent = "未提供真实标注。";
    }
    showExports(data);
    status(`推理完成（${data.inference_ms.toFixed(1)} ms）。`);
  } catch (error) {
    if (token !== revision) return;
    status(error.message, true);
  } finally {
    if (token === revision) {
      $("run").textContent = "开始分割";
      canRun();
    }
  }
}

async function runMultiModelCompare() {
  if (!image || !encodedImage) {
    toast("请先在「单图分析」载入一张图像");
    return;
  }
  const available = catalog.models[task.value].filter(m => m.available);
  if (!available.length) {
    toast("当前任务暂无可用模型");
    return;
  }
  const grid = $("compare-grid");
  grid.replaceChildren();
  const uploadedGt = await encodedFile("gt-file");
  const gtB64 = uploadedGt || sampleGtB64;

  $("run-compare").disabled = true;
  try {
    for (const row of available) {
      const card = document.createElement("div");
      card.className = "compare-card";
      card.innerHTML = `<div class="figure-head"><span>${row.title}</span><span class="figure-meta">运行中…</span></div>
        <div class="compare-body" style="color:var(--ink-3);">正在推理…</div>`;
      grid.appendChild(card);

      let runBoxes = [];
      let runSource = "none";
      if (row.id === "medsam") {
        if (boxes.length) {
          runBoxes = boxes;
          runSource = promptSource;
        } else {
          const ap = await request("/auto-prompt", {task: task.value, image: encodedImage});
          runBoxes = ap.boxes;
          runSource = "auto";
        }
      }
      try {
        const data = await request("/infer", {
          task: task.value,
          model: row.id,
          image: encodedImage,
          gt: gtB64,
          boxes: runBoxes,
          prompt_source: runSource,
        });
        const mImg = await decodeImage(data.mask_png);
        const gImg = data.gt_png ? await decodeImage(data.gt_png) : null;
        const c = document.createElement("canvas");
        renderOverlayToCanvas(c, image, mImg, gImg);
        const metricHtml = data.metrics
          ? `<div class="run-meta">
              <span>Dice ${data.metrics.dice.toFixed(4)}</span>
              <span>IoU ${data.metrics.iou.toFixed(4)}</span>
              <span>HD95 ${data.metrics.hd95 === null ? "N/A" : data.metrics.hd95.toFixed(1)}</span>
            </div>`
          : `<span style="color:var(--ink-3);">未提供 GT</span>`;
        card.innerHTML = `
          <div class="figure-head"><span>${row.title}</span><span class="figure-meta">${data.inference_ms.toFixed(1)} ms</span></div>
          <img src="${c.toDataURL("image/png")}" alt="${row.title}">
          <div class="compare-body">${metricHtml}</div>`;
      } catch (err) {
        card.innerHTML = `
          <div class="figure-head"><span>${row.title}</span><span class="figure-meta" style="color:var(--danger);">失败</span></div>
          <div class="compare-body" style="color:var(--danger);">${err.message}</div>`;
      }
    }
  } finally {
    $("run-compare").disabled = false;
  }
}

function renderBenchmark() {
  const selectedTask = $("bench-task").value;
  const metricKey = $("bench-metric").value;
  const metricLabel = $("bench-metric").selectedOptions[0].textContent;
  $("bench-chart-title").textContent = `${selectedTask.toUpperCase()} · ${metricLabel}`;

  const bars = $("bench-bars");
  bars.replaceChildren();
  const taskRows = benchRows.filter(r => r.task_id === selectedTask);
  for (const r of taskRows) {
    const val = parseFloat(r[metricKey]);
    const valid = !Number.isNaN(val);
    const row = document.createElement("div");
    row.className = "bar-row";
    row.innerHTML = `
      <div><strong>${r.model_id}</strong> <span style="color:var(--ink-3);font-size:11.5px;">(${r.owner})</span></div>
      <div class="bar-track"><div class="bar-fill" style="width:${valid ? Math.min(100, val * 100).toFixed(1) : 0}%"></div></div>
      <div class="bar-val">${valid ? val.toFixed(4) : "PENDING"}</div>`;
    bars.appendChild(row);
  }

  const tbody = $("bench-tbody");
  tbody.replaceChildren();
  for (const r of benchRows) {
    const fmt = k => (r[k] && !Number.isNaN(parseFloat(r[k])) ? parseFloat(r[k]).toFixed(k === "all_hd95" ? 1 : 4) : "—");
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td class="num">${r.experiment_id}</td>
      <td>${r.owner}</td>
      <td><strong>${r.model_id}</strong></td>
      <td>${r.task_id}</td>
      <td><span class="${r.status === "PASS" ? "badge-pass" : "badge-pending"}">${r.status}</span></td>
      <td class="num">${fmt("all_dice")}</td>
      <td class="num">${fmt("gt_positive_dice")}</td>
      <td class="num">${fmt("all_iou")}</td>
      <td class="num">${fmt("all_recall")}</td>
      <td class="num">${fmt("all_hd95")}</td>`;
    tbody.appendChild(tr);
  }
}

async function boot() {
  catalog = await request("/registry");
  $("device").textContent = catalog.device;
  for (const [id, title] of Object.entries(catalog.tasks)) {
    task.add(new Option(title, id));
  }
  showModels();
  await refreshSamples();
  try {
    const data = await request("/benchmarks");
    benchRows = data.rows || [];
    renderBenchmark();
  } catch { /* optional */ }
}

document.querySelectorAll(".nav-tab").forEach(btn => {
  btn.addEventListener("click", () => {
    const target = btn.dataset.tab;
    document.querySelectorAll(".nav-tab").forEach(b => b.setAttribute("aria-selected", String(b === btn)));
    ["workspace", "compare", "benchmark"].forEach(name => {
      $(`panel-${name}`).hidden = name !== target;
    });
  });
});

$("layout-grid").addEventListener("click", () => {
  $("layout-grid").classList.add("active");
  $("layout-split").classList.remove("active");
  $("grid-views").hidden = false;
  $("split-view").hidden = true;
});
$("layout-split").addEventListener("click", () => {
  $("layout-split").classList.add("active");
  $("layout-grid").classList.remove("active");
  $("grid-views").hidden = true;
  $("split-view").hidden = false;
});

document.querySelectorAll("[data-overlay]").forEach(btn => {
  btn.addEventListener("click", () => {
    overlayMode = btn.dataset.overlay;
    document.querySelectorAll("[data-overlay]").forEach(b => b.classList.toggle("active", b === btn));
    if (overlayMode === "error" && !gtImage) {
      toast("上传或载入 GT 后即可显示 TP/FP/FN 误差图");
    }
    drawOverlay();
  });
});

document.querySelectorAll(".swatch").forEach(btn => {
  btn.addEventListener("click", () => {
    overlayColor = btn.dataset.color.split(",").map(Number);
    document.querySelectorAll(".swatch").forEach(b => b.classList.toggle("active", b === btn));
    drawOverlay();
  });
});

$("opacity").addEventListener("input", () => {
  $("opacity-val").textContent = `${$("opacity").value}%`;
  drawOverlay();
});

let splitDragging = false;
const moveSplit = clientX => {
  const rect = $("split-wrap").getBoundingClientRect();
  if (rect.width > 0) updateSplitPosition((clientX - rect.left) / rect.width);
};
$("split-stage").addEventListener("pointerdown", e => {
  if ($("split-wrap").hidden) return;
  splitDragging = true;
  moveSplit(e.clientX);
});
window.addEventListener("pointermove", e => { if (splitDragging) moveSplit(e.clientX); });
window.addEventListener("pointerup", () => { splitDragging = false; });

task.addEventListener("change", () => {
  showModels();
  refreshSamples();
});
model.addEventListener("change", modelChanged);
$("image-file").addEventListener("change", loadImageInput);
$("gt-file").addEventListener("change", () => {
  sampleGtB64 = null;
  const f = $("gt-file").files[0];
  $("gt-name").textContent = f ? f.name : "选择二值标注文件…";
  resetResults();
});

$("sample-load-btn").addEventListener("click", async () => {
  const sid = $("sample-select").value;
  if (!sid) return;
  const token = ++revision;
  status(`正在载入 ${sid}…`);
  try {
    const data = await request("/sample-load", {task: task.value, sample_id: sid});
    const decoded = await decodeImage(data.image_png);
    const decodedGt = await decodeImage(data.gt_png);
    if (token !== revision) return;
    resetResults();
    image = decoded;
    encodedImage = data.image_b64;
    sampleGtB64 = data.gt_b64;
    gtImage = decodedGt;
    boxes = [];
    promptSource = "manual";
    renderBoxChips();
    $("image-file").value = "";
    $("gt-file").value = "";
    $("image-name").textContent = `${sid}.png`;
    $("gt-name").textContent = `${sid}_gt.png（已配对）`;
    displaySource();
    canRun();
    status(`已载入测试样例 ${sid}（${data.width}×${data.height}）。`);
    toast(`已载入 ${sid}`);
  } catch (err) {
    status(err.message, true);
  }
});

$("auto-prompt-btn").addEventListener("click", async () => {
  if (!image || !encodedImage) {
    toast("请先载入原图");
    return;
  }
  status("正在生成自动提示框…");
  try {
    const data = await request("/auto-prompt", {task: task.value, image: encodedImage});
    boxes = data.boxes;
    promptSource = "auto";
    resetResults();
    displaySource();
    renderBoxChips();
    canRun();
    status(`已生成 ${boxes.length} 个自动提示框（${data.strategy_id}）。`);
  } catch (err) {
    status(err.message, true);
  }
});

source.addEventListener("pointermove", event => {
  if (!image) return;
  const [x, y] = coords(event);
  $("coord-hud").textContent = `${Math.round(x)}, ${Math.round(y)}`;
  if (!drag) return;
  displaySource([Math.min(drag[0], x), Math.min(drag[1], y), Math.max(drag[0], x), Math.max(drag[1], y)]);
});
source.addEventListener("pointerdown", event => {
  if (!image || model.value !== "medsam") return;
  drag = coords(event);
  source.setPointerCapture(event.pointerId);
});
source.addEventListener("pointerup", event => {
  if (!drag) return;
  const end = coords(event);
  const start = drag;
  drag = null;
  addBox(start[0], start[1], end[0], end[1]);
});

$("add").addEventListener("click", () => {
  const numbers = $("box-input").value.split(/[,\s]+/).filter(Boolean).map(Number);
  if (numbers.length !== 4 || numbers.some(n => !Number.isInteger(n))) {
    status("请输入四个整数：x0,y0,x1,y1。", true);
    return;
  }
  addBox(...numbers);
  $("box-input").value = "";
});
$("undo-box").addEventListener("click", () => {
  if (!boxes.length) return;
  boxes.pop();
  resetResults();
  displaySource();
  renderBoxChips();
});
$("clear").addEventListener("click", () => {
  boxes = [];
  promptSource = "manual";
  resetResults();
  displaySource();
  renderBoxChips();
});

$("run").addEventListener("click", runInference);
$("run-compare").addEventListener("click", runMultiModelCompare);
$("bench-task").addEventListener("change", renderBenchmark);
$("bench-metric").addEventListener("change", renderBenchmark);

boot().catch(error => status(error.message, true));

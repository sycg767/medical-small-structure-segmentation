import { Columns2, Plus, Trash2, Upload } from "lucide-react";
import { Badge, Button } from "./primitives";
import { useStudio } from "@/stores/useStudio";
import { AUTO_BOX_LABEL, isSegmote, PROMPT_FREE_LABEL } from "@/lib/promptProtocol";

interface Props {
  busy: boolean;
  prompting: boolean;
  requiresPrompt: boolean;
  promptMode: "auto" | "manual";
  onPromptMode: (mode: "auto" | "manual") => void;
  onAutoPrompt: () => void;
  onUploadGt: (file?: File) => void;
  boxInput: string;
  onBoxInput: (value: string) => void;
  onAddBox: () => void;
}

export function SegmentationSettings({
  busy, prompting, requiresPrompt, promptMode, onPromptMode, onAutoPrompt,
  onUploadGt, boxInput, onBoxInput, onAddBox,
}: Props) {
  const s = useStudio();
  return (
    <section id="segmentation-settings" aria-label="高级分割设置" className="workflow-settings">
      <div className="workflow-settings-heading">
        <h2 className="text-lg font-semibold text-ink">高级设置</h2>
        <p className="text-xs text-muted">按需配置目标提示、真实标注和图层显示。</p>
      </div>
      <div className="workflow-settings-grid">
        <section aria-labelledby="prompt-settings-title">
          <h3 id="prompt-settings-title">目标提示</h3>
          {requiresPrompt ? <>
            <div className="studio-switch" role="group" aria-label="提示方式">
              <button aria-pressed={promptMode === "auto"} disabled={busy} onClick={() => onPromptMode("auto")}>{AUTO_BOX_LABEL}</button>
              <button aria-pressed={promptMode === "manual"} disabled={busy} onClick={() => onPromptMode("manual")}>手动框选</button>
            </div>
            <p className="text-xs text-muted">
              {promptMode === "auto" ? "开始分割时自动生成目标框。也可先预览提示框。" : "在下方原图上拖动框选目标，或输入原图像素坐标。"}
            </p>
            {promptMode === "auto" ? (
              <Button size="sm" disabled={busy || !s.imageB64} onClick={onAutoPrompt}>
                {prompting ? "生成中…" : "预览自动生成的框"}
              </Button>
            ) : <>
              <div className="flex gap-2">
                <input aria-label="提示框坐标" placeholder="x0, y0, x1, y1" value={boxInput}
                  disabled={busy || !s.imageB64} onChange={e => onBoxInput(e.target.value)}
                  className="min-w-0 flex-1 rounded-md border border-rule bg-field px-2 text-sm" />
                <Button size="sm" disabled={busy || !s.imageB64} onClick={onAddBox}><Plus size={14} />添加</Button>
              </div>
            </>}
            {!!s.boxes.length && <div className="max-h-28 space-y-1 overflow-y-auto">
              {s.boxes.map((box, i) => <div key={i} className="flex items-center justify-between gap-2 text-xs text-muted"
                onMouseEnter={() => s.setSelectedBoxIdx(i)} onMouseLeave={() => s.setSelectedBoxIdx(-1)}>
                <span className="break-all">框 {i + 1}：{box.join(", ")}</span>
                <Button size="icon" variant="ghost" disabled={busy} aria-label={`移除提示框 ${i + 1}`}
                  onClick={() => { onPromptMode("manual"); s.removeBox(i); }}><Trash2 size={14} /></Button>
              </div>)}
            </div>}
          </> : <p className="text-sm text-muted">{isSegmote({ modelName: s.models.find(m => m.id === s.model)?.name })
            ? `${PROMPT_FREE_LABEL}。模型从图像特征中生成内部提示，无需绘制或生成外部框。`
            : "当前模型无需边界框提示，可直接执行分割。"}</p>}
        </section>
        <section aria-labelledby="gt-settings-title">
          <h3 id="gt-settings-title">真实标注与评价</h3>
          <Badge variant={s.gtB64 ? "pass" : "neutral"}>{s.gtB64 ? "已配对 GT" : "未提供 GT"}</Badge>
          <p className="text-xs text-muted">真实标注仅用于计算指标和查看误差。上传与原图同尺寸的二值标注后，重新分割即可评价。</p>
          <div className="flex flex-wrap items-center gap-2">
            <label className={`upload-button !h-10 !text-sm ${busy || !s.imageB64 ? "opacity-50" : ""}`}>
              <Upload size={15} />{s.gtB64 ? "替换真实标注" : "上传真实标注"}
              <input type="file" className="sr-only" accept=".png,.tif,.tiff" disabled={busy || !s.imageB64}
                onChange={e => { onUploadGt(e.target.files?.[0]); e.target.value = ""; }} />
            </label>
            {s.gtB64 && <Button variant="ghost" size="sm" disabled={busy} onClick={() => s.setGt(null, null)}>移除标注</Button>}
          </div>
        </section>
        <section aria-labelledby="layer-settings-title">
          <h3 id="layer-settings-title">图层显示</h3>
          <p className="text-xs text-muted">调整叠加效果；二值掩膜保持原始预测值。</p>
          <label className="flex items-center justify-between gap-2 text-sm text-muted">透明度
            <input aria-label="叠加透明度" type="range" min="0" max="100" value={Math.round(s.overlayOpacity * 100)}
              onChange={e => s.setOverlayOpacity(Number(e.target.value) / 100)} className="min-w-0 flex-1 accent-brand" />
            <span className="w-10 text-right tabular">{Math.round(s.overlayOpacity * 100)}%</span>
          </label>
          <div className="flex items-center justify-between gap-2 text-sm text-muted">掩膜颜色
            <div className="flex gap-3" role="group" aria-label="掩膜颜色">
              {([[45, 212, 191], [96, 165, 250], [192, 132, 252], [250, 204, 21], [251, 113, 133]] as [number, number, number][]).map((color, i) => (
                <button key={i} className="swatch" aria-label={["青绿", "蓝色", "紫色", "黄色", "粉色"][i]}
                  aria-pressed={s.maskColor.join() === color.join()} style={{ backgroundColor: `rgb(${color.join(",")})` }}
                  onClick={() => s.setMaskColor(color)} />
              ))}
            </div>
          </div>
        </section>
      </div>
      <div className="flex flex-wrap items-center justify-between gap-2 border-t border-rule pt-3 text-xs text-muted">
        <span>需要四宫格、卷帘对照、病例筛选或胶片浏览时，可打开多视图工作台。</span>
        <Button size="sm" variant="outline" disabled={busy} onClick={() => s.setPage("workspace")}>
          <Columns2 size={15} />多视图工作台
        </Button>
      </div>
    </section>
  );
}

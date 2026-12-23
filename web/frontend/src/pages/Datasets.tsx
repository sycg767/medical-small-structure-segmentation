import { useEffect, useRef, useState } from "react";
import { Eye } from "lucide-react";
import { api } from "@/api/client";
import { Badge, Button } from "@/components/ui/primitives";
import { cn } from "@/lib/utils";
import { useStudio } from "@/stores/useStudio";
import type { LoadedSample, SampleRow, TaskId } from "@/types";

export function Datasets() {
  const { datasets, task, split: initialSplit, setTask, setLoadedImage, setPage, setPanel, running, comparing, sampleLabel } = useStudio();
  const [activeId, setActiveId] = useState<TaskId>(task);
  const [split, setSplit] = useState<"test" | "val" | "train">(initialSplit);
  const [samples, setSamples] = useState<SampleRow[]>([]);
  const [preview, setPreview] = useState<LoadedSample | null>(null);

  const [loading, setLoading] = useState(false);
  const current = useRef(0);
  const [error, setError] = useState("");
  const [offset, setOffset] = useState(0);
  const [total, setTotal] = useState(0);
  const active = datasets.find((d) => d.id === activeId) ?? datasets[0];

  useEffect(() => {
    let alive = true;
    current.current++;
    setPreview(null);
    setSamples([]);
    setTotal(0);
    setLoading(false);
    setError("");
    api
      .samples(activeId, split, offset, 24)
      .then((res) => {
        if (alive) { setTotal(res.total); setSamples(res.available ? res.samples : []); }
      })
      .catch(() => {
        if (alive) { setTotal(0); setError("无法读取样本列表"); }
      });
    return () => {
      alive = false;
      current.current++;
    };
  }, [activeId, split, offset]);

  const choose = (sample: LoadedSample) => {
    if (running || comparing) return;
    setTask(activeId, split);
    setLoadedImage({
      label: sample.sample_id, imageUri: sample.image_png, imageB64: sample.image_b64,
      width: sample.width, height: sample.height, gtUri: sample.gt_png, gtB64: sample.gt_b64,
    });
    const currentPage = useStudio.getState().page;
    if (currentPage === "comparison" || currentPage === "workspace" || currentPage === "demo") {
      setPanel(null);
    } else {
      setPage("demo");
    }
  };

  const load = async (id: string, inspect = false) => {
    const token = ++current.current;
    setError("");
    setLoading(true);
    try {
      const sample = await api.loadSample(activeId, id, split);
      if (token !== current.current || useStudio.getState().panel !== "datasets") return;
      if (inspect) setPreview(sample);
      else choose(sample);
    } catch (e) {
      if (token === current.current) setError(e instanceof Error ? e.message : "读取失败");
    } finally {
      if (token === current.current) setLoading(false);
    }
  };

  const disabled = loading || running || comparing;
  const splits = { test: "测试集", val: "验证集", train: "训练集" };
  return (
    <section className="space-y-4 p-4 sm:p-5">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="single-tabs">
          {datasets.map(d => (
            <button key={d.id} onClick={() => { setActiveId(d.id); setOffset(0); }}
              aria-pressed={d.id === activeId} title={d.name}>
              {d.id === "chase_db1" ? "眼底血管" : d.id === "duke_dme" ? "OCT 积液" : d.id === "octa500_faz" ? "OCTA 中心凹" : "超声神经"}
            </button>
          ))}
        </div>
        <select aria-label="数据划分" className="rounded-md border border-rule bg-field px-3 py-2 text-sm"
          value={split} onChange={e => { setSplit(e.target.value as typeof split); setOffset(0); }}>
          {Object.entries(splits).map(([id,label]) => <option key={id} value={id}>{label}</option>)}
        </select>
      </div>
      {error && <p role="alert" className="text-sm text-rose-700">{error}</p>}
      {active && !active.local_available && <p className="text-sm text-muted">本机尚未准备影像，可直接上传本地文件。</p>}
      {preview ? (
        <div>
          <div className="flex items-center justify-between gap-2">
            <Button onClick={() => setPreview(null)}>返回示例</Button>
            <Button variant="brand" disabled={disabled} onClick={() => choose(preview)}>使用这张影像</Button>
          </div>
              <div className="mt-4 rounded-lg bg-[#16181A] p-3">
                <div className="grid grid-cols-2 gap-3">
                  <img
                    src={preview.image_png}
                    alt={preview.sample_id}
                    className="h-52 w-full rounded bg-[#0A0B0C] object-contain"
                  />
                  <img
                    src={preview.gt_png}
                    alt="GT"
                    className="h-52 w-full rounded bg-[#0A0B0C] object-contain"
                  />
                </div>
                <div className="mt-2 flex flex-wrap justify-between font-mono text-xs text-zinc-400">
                  <span>
                    {preview.sample_id} · {preview.width}×{preview.height}
                  </span>
                  <span>前景占比 {(preview.gt_ratio * 100).toFixed(2)}%</span>
                </div>
              </div>

        </div>
      ) : (
        <div className="grid grid-cols-2 gap-3 sm:grid-cols-4 lg:grid-cols-6">
          {samples.map(row => (
            <div className="relative" key={row.sample_id}>
              <button disabled={disabled} aria-label={"使用 " + row.sample_id} title={row.sample_id}
                onClick={() => load(row.sample_id)}
                className={cn("w-full rounded-md border bg-app p-1.5 hover:border-brand",
                  task === activeId && sampleLabel === row.sample_id ? "border-brand" : "border-rule")}>
                <img className="h-28 w-full rounded bg-black object-contain" alt="" loading="lazy"
                  src={`/api/datasets/${activeId}/samples/${encodeURIComponent(row.sample_id)}/thumb?split=${split}`} />
                <span className="mt-1.5 block truncate text-xs text-muted">{row.sample_id}</span>
              </button>
              <button className="absolute right-2 top-2 rounded bg-black/70 p-1.5 text-muted hover:text-brand"
                title="预览原图和真实标注" aria-label={"预览 " + row.sample_id}
                disabled={loading} onClick={() => load(row.sample_id, true)}><Eye size={16}/></button>
            </div>
          ))}
        </div>
      )}
      {loading && <p role="status" className="text-sm text-muted">正在载入影像…</p>}
      {total > 24 && !preview && (
        <div className="flex items-center justify-center gap-3 text-xs text-muted">
          <Button size="sm" disabled={!offset} onClick={() => setOffset(offset - 24)}>上一页</Button>
          {offset + 1} – {Math.min(offset + 24,total)} / {total}
          <Button size="sm" disabled={offset + 24 >= total} onClick={() => setOffset(offset + 24)}>下一页</Button>
        </div>
      )}
      {active && (
        <details className="space-y-3 border-t border-rule pt-4">
          <summary className="cursor-pointer text-sm text-muted">数据集信息与划分　{active.name}</summary>
          <div className="flex flex-wrap items-center gap-3 text-xs text-muted">
            <Badge variant={active.audit_status === "PASS" ? "pass" : "warn"}>{active.audit_status}</Badge>
            {active.subtitle} · {active.modality} · {active.total_images.toLocaleString()} 张 · {active.total_patients} 病例 · 含前景图像 {active.total_images ? Math.round(100 * active.positive_images / active.total_images) + "%" : "—"}
          </div>
            <div className="space-y-2 text-sm text-muted">
              <div>
                <span className="font-medium text-ink">分割目标：</span>
                {active.target}
              </div>
              <div>
                <span className="font-medium text-ink">数据授权：</span>
                {active.license}
              </div>
              <div>
                <span className="font-medium text-ink">分辨率：</span>
                <span className="font-mono text-xs">{active.resolutions.join(", ") || "—"}</span>
              </div>
              <p className="rounded bg-app p-3 text-xs leading-relaxed text-muted">
                {active.notes}
              </p>
            </div>

            <div className="overflow-x-auto rounded border border-rule">
              <table className="w-full text-left font-mono text-xs">
                <thead className="bg-app text-muted">
                  <tr>
                    <th className="px-3 py-2">Split</th>
                    <th className="px-3 py-2">病例</th>
                    <th className="px-3 py-2">图像</th>
                    <th className="px-3 py-2">含前景</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-wash">
                  {(["train", "val", "test"] as const).map((sp) => {
                    const info = active.splits[sp];
                    return (
                      <tr key={sp}>
                        <td className="px-3 py-2 font-medium text-ink">{sp}</td>
                        <td className="px-3 py-2">{info?.patients ?? 0}</td>
                        <td className="px-3 py-2">{info?.images ?? 0}</td>
                        <td className="px-3 py-2 text-brand">{info?.positive ?? 0}</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>

        </details>
      )}
    </section>
  );
}

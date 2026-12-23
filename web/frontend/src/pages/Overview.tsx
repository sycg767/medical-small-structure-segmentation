import { ArrowRight, BarChart3, Box, Database, ScanLine } from "lucide-react";
import { Badge, Button, Panel } from "@/components/ui/primitives";
import { useStudio } from "@/stores/useStudio";

export function Overview() {
  const { datasets, models, benchmarks, setPage, setPanel } = useStudio();
  const realModels = models.filter((model) => model.id !== "mock");
  const completed = benchmarks?.completed;
  const total = benchmarks?.total_planned;
  const progress = total && completed !== undefined ? Math.round(100 * completed / total) : null;
  const localDatasets = datasets.filter((dataset) => dataset.local_available);
  const fullyAvailableModels = realModels.filter((model) =>
    Object.values(model.tasks).every((task) => task.available)
  );
  const readiness = [
    {
      label: "本地可用数据集",
      value: localDatasets.length,
      total: datasets.length,
      icon: Database,
    },
    {
      label: "覆盖全部任务的模型",
      value: fullyAvailableModels.length,
      total: realModels.length,
      icon: Box,
    },
  ];

  return (
    <section className="studio-page">
      <section className="overview-banner grid gap-7 rounded-lg border border-rule px-5 py-7 text-ink sm:p-8 lg:grid-cols-[minmax(0,1fr)_minmax(240px,320px)] lg:items-center lg:p-10">
        <div>
          <h1 className="max-w-xl text-[27px] font-bold leading-tight tracking-tight sm:text-4xl">
            微小结构医学影像分割与评测
          </h1>
          <p className="mt-3 max-w-xl text-sm leading-7 text-muted">
            《微小结构医学图像分割系统设计与实现》课程项目，覆盖眼底血管、OCT 视网膜积液、OCTA 中心凹无血管区和超声臂丛神经四项分割任务。
          </p>
          <div className="mt-6 flex flex-wrap gap-3">
            <Button size="lg" className="border-transparent bg-brand text-white hover:bg-brand-hover" onClick={() => setPage("demo")}>
              <ScanLine size={16} /> 进入图像分割 <ArrowRight size={16} />
            </Button>
            <Button variant="outline" size="lg" className="border border-rule text-ink" onClick={() => setPage("benchmark")}>
              查看实验分析
            </Button>
          </div>
        </div>
        <div className="rounded-md border border-rule bg-panel p-5">
          <div className="flex items-center gap-2 text-sm font-medium text-ink">
            <BarChart3 size={17} className="text-brand" />
            全部实验进度
          </div>
          <p className="mb-3 mt-3 text-3xl font-semibold tabular">
            {completed ?? "—"} <span className="text-lg text-muted">/ {total ?? "—"}</span>
          </p>
          {progress !== null && (
            <div
              className="h-1.5 overflow-hidden rounded-full bg-wash"
              role="progressbar" aria-label="实验完成进度" aria-valuenow={progress}
            >
              <div className="h-full rounded-full bg-brand" style={{ width: progress + "%" }} />
            </div>
          )}
        </div>
      </section>

      <div className="grid gap-3 sm:grid-cols-2">
        {readiness.map(({ label, value, total, icon: Icon }) => (
          <Panel key={label} className="flex items-center gap-3 px-4 py-3.5">
            <div className="grid size-10 place-items-center rounded-lg bg-brand-soft text-brand"><Icon size={18} /></div>
            <div>
              <p className="text-xs font-medium text-muted">{label}</p>
              <p className="text-lg font-semibold tabular">
                {total ? value : "—"} <span className="text-xs text-subtle">/ {total || "—"}</span>
              </p>
            </div>
          </Panel>
        ))}
      </div>

      <div className="grid items-start gap-4 lg:grid-cols-2">
        <Panel className="overflow-hidden">
          <div className="flex items-center justify-between gap-2 border-b border-rule px-4 py-3">
            <h2 className="font-semibold">数据集与本地状态</h2>
            <Button variant="ghost" size="sm" onClick={() => setPanel("datasets")}>浏览数据集 <ArrowRight size={14} /></Button>
          </div>
          <div className="divide-y divide-wash px-4">
            {datasets.map((dataset) => (
              <div key={dataset.id} className="flex items-center justify-between gap-2 py-3">
                <div>
                  <p className="text-sm font-semibold">{dataset.name}</p>
                  <p className="mt-1 text-xs text-muted">
                    {dataset.subtitle} · {dataset.total_images.toLocaleString()} 张 · {dataset.total_patients} 病例
                  </p>
                </div>
                <Badge className="shrink-0" variant={dataset.local_available ? "pass" : "neutral"}>
                  {dataset.local_available ? "本机就绪" : "仅清单"}
                </Badge>
              </div>
            ))}
          </div>
        </Panel>

        <Panel className="overflow-hidden">
          <div className="flex items-center justify-between gap-2 border-b border-rule px-4 py-3">
            <h2 className="font-semibold">模型接入</h2>
            <Button variant="ghost" size="sm" onClick={() => setPanel("models")}>查看模型 <ArrowRight size={14} /></Button>
          </div>
          <div className="divide-y divide-wash px-4">
            {realModels.map((model) => {
              const tasks = Object.values(model.tasks);
              const readyCount = tasks.filter((task) => task.available).length;
              return (
                <div key={model.id} className="flex items-center justify-between gap-2 py-3">
                  <div>
                    <p className="text-sm font-semibold">{model.name}</p>
                    <p className="mt-1 text-xs text-muted">{model.category} · {model.owner}</p>
                  </div>
                  <Badge className="shrink-0" variant={readyCount === tasks.length ? "pass" : "neutral"}>
                    {readyCount}/{tasks.length} 项可用
                  </Badge>
                </div>
              );
            })}
          </div>
        </Panel>
      </div>
    </section>
  );
}

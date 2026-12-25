import { ArrowRight, BarChart3, Box, Database, ScanLine } from "lucide-react";
import { Badge, Button, Panel } from "@/components/ui/primitives";
import { groupModelsByRoute } from "@/lib/modelGroups";
import { useStudio } from "@/stores/useStudio";

export function Overview() {
  const { datasets, models, benchmarks, setPage, setPanel } = useStudio();
  const realModels = models.filter((model) => model.id !== "mock");
  const routeGroups = groupModelsByRoute(models);
  const allFamilies = routeGroups.flatMap((g) => g.families);
  const readyFamilies = allFamilies.filter((f) => f.fullyReady);
  const completed = benchmarks?.completed;
  const total = benchmarks?.total_planned;
  const progress = total && completed !== undefined ? Math.round((100 * completed) / total) : null;
  const localDatasets = datasets.filter((dataset) => dataset.local_available);

  return (
    <section className="studio-page">
      <section className="overview-banner grid gap-7 rounded-lg border border-rule px-5 py-7 text-ink sm:p-8 lg:grid-cols-[minmax(0,1fr)_minmax(240px,320px)] lg:items-center lg:p-10">
        <div>
          <h1 className="max-w-xl text-[27px] font-bold leading-tight tracking-tight sm:text-4xl">
            微小结构医学影像分割与评测
          </h1>
          <p className="mt-3 max-w-xl text-sm leading-7 text-muted">
            《微小结构医学图像分割系统设计与实现》课程项目，覆盖眼底血管、OCT 视网膜积液、OCTA 中心凹无血管区和超声臂丛神经四项分割任务，系统对比传统阈值、专用深度网络与医学基础模型三条技术路线。
          </p>
          <div className="mt-6 flex flex-wrap gap-3">
            <Button
              size="lg"
              className="border-transparent bg-brand text-white hover:bg-brand-hover"
              onClick={() => setPage("demo")}
            >
              <ScanLine size={16} /> 进入图像分割 <ArrowRight size={16} />
            </Button>
            <Button
              variant="outline"
              size="lg"
              className="border border-rule text-ink"
              onClick={() => setPage("benchmark")}
            >
              查看实验分析
            </Button>
          </div>
        </div>
        <div className="rounded-md border border-rule bg-panel p-5">
          <div className="flex items-center gap-2 text-sm font-medium text-ink">
            <BarChart3 size={17} className="text-brand" />
            已核验实验进度
          </div>
          <p className="mb-3 mt-3 text-3xl font-semibold tabular">
            {completed ?? "—"} <span className="text-lg text-muted">/ {total ?? "—"}</span>
          </p>
          {progress !== null && (
            <div
              className="h-1.5 overflow-hidden rounded-full bg-wash"
              role="progressbar"
              aria-label="实验完成进度"
              aria-valuenow={progress}
            >
              <div className="h-full rounded-full bg-brand" style={{ width: progress + "%" }} />
            </div>
          )}
        </div>
      </section>

      <div className="grid gap-3 sm:grid-cols-2">
        <Panel className="flex items-center gap-3 px-4 py-3.5">
          <div className="grid size-10 place-items-center rounded-lg bg-brand-soft text-brand">
            <Database size={18} />
          </div>
          <div>
            <p className="text-xs font-medium text-muted">本地可用数据集</p>
            <p className="text-lg font-semibold tabular">
              {datasets.length ? localDatasets.length : "—"}{" "}
              <span className="text-xs text-subtle">/ {datasets.length || "—"} 项任务</span>
            </p>
          </div>
        </Panel>
        <Panel className="flex items-center gap-3 px-4 py-3.5">
          <div className="grid size-10 place-items-center rounded-lg bg-brand-soft text-brand">
            <Box size={18} />
          </div>
          <div>
            <p className="text-xs font-medium text-muted">已接入模型家族（含原版与改进版）</p>
            <p className="text-lg font-semibold tabular">
              {allFamilies.length ? readyFamilies.length : "—"}{" "}
              <span className="text-xs text-subtle">
                / {allFamilies.length || "—"} 家族 · 共 {realModels.length} 个可执行版本
              </span>
            </p>
          </div>
        </Panel>
      </div>

      <div className="grid items-start gap-4 lg:grid-cols-[minmax(0,0.9fr)_minmax(0,1.1fr)]">
        <Panel className="overflow-hidden">
          <div className="flex items-center justify-between gap-2 border-b border-rule px-4 py-3">
            <h2 className="font-semibold">数据集与本地状态</h2>
            <Button variant="ghost" size="sm" onClick={() => setPanel("datasets")}>
              浏览数据集 <ArrowRight size={14} />
            </Button>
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
            <div>
              <h2 className="font-semibold">三大技术路线与模型家族</h2>
              <p className="mt-0.5 text-xs text-muted">
                保留原版基线与改进版用于实时对照，按模型家族归组展示
              </p>
            </div>
            <Button variant="ghost" size="sm" onClick={() => setPanel("models")}>
              权重与校验 <ArrowRight size={14} />
            </Button>
          </div>
          <div className="divide-y divide-rule">
            {routeGroups.map(({ route, families }) => (
              <div key={route.key} className="px-4 py-3">
                <div className="mb-2 flex items-center justify-between gap-2">
                  <span
                    className={`inline-flex items-center gap-1.5 rounded border px-2 py-0.5 text-xs font-semibold ${route.pillClass}`}
                  >
                    <i className={`h-1.5 w-1.5 rounded-full ${route.dotClass}`} />
                    {route.title}
                  </span>
                  <span className="text-xs text-subtle">{families.length} 个家族</span>
                </div>
                <div className="divide-y divide-wash">
                  {families.map(({ spec, versions, fullyReady }) => (
                    <div
                      key={spec.id}
                      className="flex flex-wrap items-center justify-between gap-2 py-2"
                    >
                      <div className="min-w-0">
                        <div className="flex flex-wrap items-center gap-1.5">
                          <span className="text-sm font-semibold text-ink">{spec.title}</span>
                          <span className="text-xs text-muted">· {spec.role}</span>
                        </div>
                        {versions.length > 1 && (
                          <div className="mt-1 flex flex-wrap gap-1.5">
                            {versions.map((v) => (
                              <span
                                key={v.model.id}
                                className="inline-flex items-center gap-1 rounded bg-app px-2 py-0.5 text-[11px] text-muted ring-1 ring-inset ring-rule"
                              >
                                {v.versionLabel ?? v.model.name}
                                <span className="font-mono text-emerald-700">
                                  {v.readyTasks}/{v.totalTasks}
                                </span>
                              </span>
                            ))}
                          </div>
                        )}
                      </div>
                      <Badge className="shrink-0" variant={fullyReady ? "pass" : "neutral"}>
                        {fullyReady ? "4/4 就绪" : "部分就绪"}
                      </Badge>
                    </div>
                  ))}
                </div>
              </div>
            ))}
          </div>
        </Panel>
      </div>
    </section>
  );
}

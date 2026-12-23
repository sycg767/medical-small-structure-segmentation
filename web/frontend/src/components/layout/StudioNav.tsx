import { useEffect, useRef } from "react";
import { ArrowLeft, BarChart3, Box, Columns2, Info, Scan, Settings, X } from "lucide-react";
import { Badge, Button } from "@/components/ui/primitives";
import { Datasets } from "@/pages/Datasets";
import { Models } from "@/pages/Models";
import { Overview } from "@/pages/Overview";
import { useStudio } from "@/stores/useStudio";

const nav = [
  ["demo", "图像分割", Scan],
  ["comparison", "模型对比", Columns2],
  ["benchmark", "实验分析", BarChart3],
] as const;

const titles = {
  datasets: "选择示例",
  settings: "系统设置",
  models: "模型管理",
  about: "关于项目",
};

export function StudioNav() {
  const page = useStudio(s => s.page);
  const setPage = useStudio(s => s.setPage);
  const panel = useStudio(s => s.panel);
  const setPanel = useStudio(s => s.setPanel);
  const health = useStudio(s => s.health);
  const statusError = useStudio(s => s.statusError);
  const dialog = useRef<HTMLDialogElement>(null);
  const advanced = page === "workspace";
  const active = advanced ? "demo" : page;

  useEffect(() => {
    const el = dialog.current;
    if (!el) return;
    if (panel) {
      if (!el.open) el.showModal();
      el.scrollTop = 0;
      el.querySelector("button")?.focus();
    } else el.close();
  }, [panel]);

  return (
    <header className="studio-nav">
      <button type="button" className="studio-brand" onClick={() => setPage("demo")}>
        <svg width="34" height="34" viewBox="0 0 36 36" fill="none" aria-hidden="true">
          <path d="M2 12V7a5 5 0 0 1 5-5h5m12 0h5a5 5 0 0 1 5 5v5M2 24v5a5 5 0 0 0 5 5h5m12 0h5a5 5 0 0 0 5-5v-5" stroke="#245fa8" strokeWidth="2.2"/>
          <path d="m5 20 13 7 13-7v4l-13 7-13-7z" fill="#194b89"/>
          <path d="m5 14 13 7 13-7v4l-13 7-13-7z" fill="#4c7fbd"/>
          <path d="m5 12 13-7 13 7-13 7z" fill="#8fb2dc"/>
        </svg>
        <span>MicroSeg <span className="font-normal text-brand">Studio</span></span>
      </button>
      <nav className="studio-nav-links" aria-label="全局导航">
        {nav.map(([id, label, Icon]) => (
          <button key={id} type="button" aria-current={active === id ? "page" : undefined}
            onClick={() => setPage(id)} className="studio-nav-link">
            <Icon size={16} strokeWidth={1.75} />{label}
          </button>
        ))}
      </nav>
      <div className="studio-nav-actions">
        {advanced && (
          <Button variant="secondary" size="sm" onClick={() => setPage("demo")}>
            <ArrowLeft size={15} />返回分割演示
          </Button>
        )}
        <Button variant="dark" size="icon" aria-label="系统设置" title="系统设置" onClick={() => setPanel("settings")}>
          <Settings size={17} />
        </Button>
        <Button variant="dark" size="icon" aria-label="关于项目" title="关于项目" onClick={() => setPanel("about")}>
          <Info size={17} />
        </Button>
      </div>
      <dialog ref={dialog} aria-labelledby="studio-dialog-title" className="studio-dialog" data-panel={panel}
        onCancel={() => setPanel(null)} onClick={e => { if (e.target === e.currentTarget) setPanel(null); }}>
        <div>
          <div className="sticky top-0 z-10 flex items-center justify-between border-b border-rule bg-panel px-5 py-3">
            <h2 id="studio-dialog-title" className="font-semibold">{panel && titles[panel]}</h2>
            <Button variant="ghost" size="icon" aria-label="关闭" onClick={() => setPanel(null)}><X size={17}/></Button>
          </div>
          {panel === "datasets" && <Datasets />}
          {panel === "models" && <Models />}
          {panel === "about" && <Overview />}
          {panel === "settings" && (
            <section className="p-5">
              <div className="flex items-center justify-between text-sm">
                <h3>推理环境</h3>
                <Badge variant={health ? "pass" : "warn"}>{health ? "在线" : statusError ? "未连接" : "连接中"}</Badge>
              </div>
              <dl className="mt-4 divide-y divide-rule rounded-xl border border-rule bg-app px-4 text-sm">
                <div className="flex justify-between gap-3 py-3"><dt>计算设备</dt><dd className="font-mono">{health?.device ?? "—"}</dd></div>
                <div className="flex justify-between gap-3 py-3"><dt>GPU 型号</dt><dd>{health?.gpu_name ?? "—"}</dd></div>
                <div className="flex justify-between gap-3 py-3"><dt>CUDA</dt><dd><Badge variant={health?.cuda_available ? "pass" : "neutral"}>{health ? (health.cuda_available ? "可用" : "不可用") : "—"}</Badge></dd></div>
                <div className="flex justify-between gap-3 py-3"><dt>联调 Mock</dt><dd><Badge variant={health?.allow_mock ? "brand" : "neutral"}>{health ? (health.allow_mock ? "开启" : "关闭") : "—"}</Badge></dd></div>
              </dl>
              <Button className="mt-4 w-full" onClick={() => setPanel("models")}><Box size={16}/>模型管理</Button>
            </section>
          )}
        </div>
      </dialog>
    </header>
  );
}

import { useStudio } from "@/stores/useStudio";
import { isImprovedThreshold, thresholdVersion, traditionalFamily } from "@/lib/modelSelection";
import type { ModelId } from "@/types";

/** One algorithm selector plus explicit version switching for threshold methods. */
export function ModelSelector({ disabled = false }: { disabled?: boolean }) {
  const { models, model, task, setModel } = useStudio();
  const family = traditionalFamily(model);
  const selected = models.find(m => m.id === model);
  const choices = models.filter(m => !isImprovedThreshold(m.id));
  const familyName = family === "otsu" ? "Otsu" : "自适应阈值";
  return (
    <div className="min-w-0 space-y-2">
      <label className="workflow-field"><span>分割模型</span>
        <select aria-label="分割模型" title={selected?.name} value={family ?? model} disabled={disabled}
          onChange={event => {
            const next = event.target.value as ModelId;
            const nextFamily = traditionalFamily(next);
            let target = nextFamily ? thresholdVersion(nextFamily, isImprovedThreshold(model)) : next;
            if (!models.find(m => m.id === target)?.tasks[task]?.available) target = next;
            setModel(target);
          }}>
          {!selected && <option value={model}>连接中…</option>}
          {choices.map(m => {
            const group = traditionalFamily(m.id);
            const available = m.tasks[task]?.available || (group && models.find(v => v.id === thresholdVersion(group, true))?.tasks[task]?.available);
            const name = group ? group === "otsu" ? "Otsu" : "自适应阈值" : m.name;
            return <option key={m.id} value={m.id} disabled={!available}>{name}{available ? "" : "（不可用）"}</option>;
          })}
        </select>
      </label>
      {family && <div className="space-y-1">
        <span className="text-xs font-medium text-muted">算法版本</span>
        <div className="studio-switch workflow-version-switch" role="group" aria-label={`${familyName} 算法版本`}>
          {([false, true] as const).map(improved => {
            const id = thresholdVersion(family, improved);
            return <button key={id} type="button" aria-pressed={model === id}
              disabled={disabled || !models.find(m => m.id === id)?.tasks[task]?.available}
              onClick={() => setModel(id)}>
              {improved ? "改进版" : "原版"}
            </button>;
          })}
        </div>
      </div>}
    </div>
  );
}

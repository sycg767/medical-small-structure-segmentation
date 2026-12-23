import { fmtMetric } from "@/lib/utils";
import type { Metrics } from "@/types";

const fields = [
  ["dice", "Dice", "预测与标注的重叠程度"],
  ["iou", "IoU", "预测与标注的交集占并集的比例"],
  ["precision", "Precision", "预测为前景的像素中，正确预测的比例"],
  ["recall", "Recall", "真实前景像素中，被模型检出的比例"],
  ["hd95", "HD95", "预测与标注边界之间的第 95 百分位距离，单位为原图像素"],
] as const;

type Values = Record<typeof fields[number][0], number | null>;

export function MetricStrip({ values, distanceMax }: {
  values: Values | null;
  distanceMax?: number;
}) {
  return (
    <dl className="metric-strip">
      {fields.map(([key, label, description]) => {
        const distance = key === "hd95";
        const value = values?.[key];
        const max = distance ? distanceMax : 1;
        return (
          <div key={key} title={description + (distance ? "，越低越好" : "，越高越好")}>
            <dt>{label} <span>{distance ? "↓" : "↑"}</span></dt>
            <dd>
              {fmtMetric(value, distance ? 2 : 4)}
              {distance && value != null && <span className="ml-1 text-xs font-normal text-muted">px</span>}
            </dd>
            {distanceMax !== undefined && (
              <div className="metric-track" aria-hidden="true">
                {value != null && max != null && max > 0 && (
                  <div className="h-full rounded-full bg-brand" style={{ width: (value / max * 100) + "%" }} />
                )}
              </div>
            )}
          </div>
        );
      })}
    </dl>
  );
}

function metricNote(values: Metrics | null) {
  if (!values) return "未提供真实标注，质量指标暂不计算。可在高级设置中上传 GT 后重新分割。";
  switch (values.empty_case) {
    case "both_empty":
      return "预测与真实标注均为空，按评价协议 Dice 和 IoU 记为 1，其余三项无定义。";
    case "gt_only":
      return "预测为空，Precision 和 HD95 无法计算。";
    case "pred_only":
      return "真实标注为空，Recall 和 HD95 无法计算。";
    default:
      return values.hd95 == null ? "无有效边界距离，HD95 显示为横线。" : null;
  }
}

export function SingleImageMetrics({ values }: { values: Metrics | null }) {
  const reason = metricNote(values);
  return (
    <section aria-label="单图评价指标" className="single-metrics">
      <MetricStrip values={values} />
      {reason && <p className="pb-2 text-center text-xs text-muted">{reason}</p>}
    </section>
  );
}

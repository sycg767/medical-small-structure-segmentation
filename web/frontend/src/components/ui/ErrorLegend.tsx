/** Colors match composeOverlayCanvas in both segmentation and comparison views. */
export function ErrorLegend() {
  return (
    <p className="flex flex-wrap items-center gap-x-4 gap-y-2 text-xs text-muted" aria-label="误差图图例">
      <span className="font-medium">误差图图例</span>
      <span className="inline-flex items-center gap-1.5"><i aria-hidden="true" className="h-2.5 w-2.5 rounded-sm bg-[#10b981]" />绿色 TP · 正确命中</span>
      <span className="inline-flex items-center gap-1.5"><i aria-hidden="true" className="h-2.5 w-2.5 rounded-sm bg-[#f43f5e]" />红色 FP · 误检</span>
      <span className="inline-flex items-center gap-1.5"><i aria-hidden="true" className="h-2.5 w-2.5 rounded-sm bg-[#f59e0b]" />橙色 FN · 漏检</span>
    </p>
  );
}

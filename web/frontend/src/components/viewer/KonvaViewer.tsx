import { useEffect, useMemo, useRef, useState } from "react";
import { Image as KonvaImage, Layer, Rect, Stage, Group, Circle } from "react-konva";
import { Layers3, Maximize2, Minimize2, ScanLine } from "lucide-react";
import type Konva from "konva";
import type { OverlayMode, ToolMode } from "@/types";

export function useHtmlImage(src: string | null): HTMLImageElement | null {
  const [img, setImg] = useState<HTMLImageElement | null>(null);
  useEffect(() => {
    if (!src) {
      setImg(null);
      return;
    }
    let alive = true;
    const el = new window.Image();
    el.onload = () => {
      if (alive) setImg(el);
    };
    el.src = src;
    return () => {
      alive = false;
    };
  }, [src]);
  return src && img?.src === src ? img : null;
}

export function composeOverlayCanvas(
  srcImg: HTMLImageElement,
  maskImg: HTMLImageElement,
  gtImg: HTMLImageElement | null,
  mode: OverlayMode | "highlight" | "isolate",
  opacity: number,
  color: [number, number, number]
): HTMLCanvasElement {
  const w = srcImg.naturalWidth || srcImg.width;
  const h = srcImg.naturalHeight || srcImg.height;
  const canvas = document.createElement("canvas");
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext("2d")!;
  ctx.drawImage(srcImg, 0, 0, w, h);
  if (opacity <= 0) return canvas;

  const base = ctx.getImageData(0, 0, w, h);
  const b = base.data;

  const mc = document.createElement("canvas");
  mc.width = w;
  mc.height = h;
  const mctx = mc.getContext("2d")!;
  mctx.drawImage(maskImg, 0, 0, w, h);
  const m = mctx.getImageData(0, 0, w, h).data;

  let g: Uint8ClampedArray | null = null;
  if (mode === "error" && gtImg) {
    const gc = document.createElement("canvas");
    gc.width = w;
    gc.height = h;
    const gctx = gc.getContext("2d")!;
    gctx.drawImage(gtImg, 0, 0, w, h);
    g = gctx.getImageData(0, 0, w, h).data;
  }

  const [cr, cg, cb] = color;
  const blend = (i: number, r: number, gr: number, bl: number, a: number) => {
    b[i] = Math.round(b[i] * (1 - a) + r * a);
    b[i + 1] = Math.round(b[i + 1] * (1 - a) + gr * a);
    b[i + 2] = Math.round(b[i + 2] * (1 - a) + bl * a);
  };

  if (mode === "error" && g) {
    for (let i = 0; i < b.length; i += 4) {
      const predOn = m[i] > 127;
      const gtOn = g[i] > 127;
      if (predOn && gtOn) blend(i, 16, 185, 129, opacity); // TP #10B981
      else if (predOn && !gtOn) blend(i, 244, 63, 94, opacity); // FP #F43F5E
      else if (!predOn && gtOn) blend(i, 245, 158, 11, opacity); // FN #F59E0B
    }
  } else if (mode === "isolate") {
    for (let i = 0; i < b.length; i += 4) {
      if (m[i] <= 127) b[i] = b[i + 1] = b[i + 2] = 0;
    }
  } else if (mode === "contour" || mode === "highlight") {
    const on = (x: number, y: number) =>
      x >= 0 && y >= 0 && x < w && y < h && m[(y * w + x) * 4] > 127;
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const i = (y * w + x) * 4;
        if (m[i] <= 127) continue;
        const edge = !on(x - 1, y) || !on(x + 1, y) || !on(x, y - 1) || !on(x, y + 1);
        blend(i, cr, cg, cb, edge ? Math.min(1, opacity + 0.45) : mode === "highlight" ? opacity : opacity * 0.16);
      }
    }
  } else {
    for (let i = 0; i < b.length; i += 4) {
      if (m[i] > 127) blend(i, cr, cg, cb, opacity);
    }
  }
  ctx.putImageData(base, 0, 0);
  return canvas;
}

interface KonvaViewportProps {
  title: string;
  tag?: string;
  swipeImage?: HTMLCanvasElement | null;
  caption?: string;
  image: HTMLImageElement | HTMLCanvasElement | null;
  kind?: "source" | "result";
  emptyTitle?: string;
  emptyText: string;
  zoom: number;
  pan: { x: number; y: number };
  onViewportChange: (zoom: number, pan: { x: number; y: number }) => void;
  onCursor?: (coord: { x: number; y: number } | null) => void;
  drawBoxes?: boolean;
  tool?: ToolMode;
  boxes?: number[][];
  selectedBoxIdx?: number;
  onAddBox?: (box: number[]) => void;
  expanded?: boolean;
  onToggleExpand?: () => void;
}

export function KonvaViewport({
  title,
  tag,
  swipeImage,
  caption,
  image,
  kind = "source",
  emptyTitle,
  emptyText,
  zoom,
  pan,
  onViewportChange,
  onCursor,
  drawBoxes = false,
  tool = "pan",
  boxes = [],
  selectedBoxIdx = -1,
  onAddBox,
  expanded = false,
  onToggleExpand,
}: KonvaViewportProps) {
  const [divider, setDivider] = useState(50);
  const [lens, setLens] = useState<{ x: number; y: number } | null>(null);
  const hostRef = useRef<HTMLDivElement>(null);
  const [size, setSize] = useState({ width: 420, height: 340 });
  const [draft, setDraft] = useState<number[] | null>(null);
  const draggingPan = useRef<{ x: number; y: number; panX: number; panY: number } | null>(null);
  const drawingStart = useRef<{ x: number; y: number } | null>(null);

  useEffect(() => {
    const el = hostRef.current;
    if (!el) return;
    const obs = new ResizeObserver((entries) => {
      const rect = entries[0].contentRect;
      if (rect.width > 10 && rect.height > 10) {
        setSize({ width: Math.floor(rect.width), height: Math.floor(rect.height) });
      }
    });
    obs.observe(el);
    return () => obs.disconnect();
  }, []);

  const imgW = image ? ("naturalWidth" in image ? image.naturalWidth : image.width) : 0;
  const imgH = image ? ("naturalHeight" in image ? image.naturalHeight : image.height) : 0;

  const baseScale = useMemo(() => {
    if (!imgW || !imgH) return 1;
    return Math.min(Math.max(1, size.width - 32) / imgW, Math.max(1, size.height - 32) / imgH);
  }, [imgW, imgH, size.width, size.height]);

  const scale = baseScale * zoom;
  const offsetX = (size.width - imgW * scale) / 2 + pan.x;
  const offsetY = (size.height - imgH * scale) / 2 + pan.y;

  const toImageCoords = (stage: Konva.Stage) => {
    const pos = stage.getPointerPosition();
    if (!pos || !imgW || !imgH) return null;
    return {
      x: Math.max(0, Math.min(imgW, (pos.x - offsetX) / scale)),
      y: Math.max(0, Math.min(imgH, (pos.y - offsetY) / scale)),
    };
  };

  const handleWheel = (e: Konva.KonvaEventObject<WheelEvent>) => {
    if (!image) return;
    e.evt.preventDefault();
    const factor = e.evt.deltaY < 0 ? 1.15 : 1 / 1.15;
    const next = Math.max(0.4, Math.min(12, zoom * factor));
    const pos = e.target.getStage()?.getPointerPosition();
    if (!pos) return;
    const dx = pos.x - size.width / 2;
    const dy = pos.y - size.height / 2;
    onViewportChange(next, { x: dx - (dx - pan.x) * next / zoom, y: dy - (dy - pan.y) * next / zoom });
  };

  const handleMouseDown = (e: Konva.KonvaEventObject<PointerEvent>) => {
    if (!image) return;
    const stage = e.target.getStage();
    if (!stage) return;
    if (drawBoxes && tool === "box" && e.evt.button === 0) {
      const pt = toImageCoords(stage);
      if (pt) {
        drawingStart.current = pt;
        setDraft([pt.x, pt.y, pt.x, pt.y]);
      }
      return;
    }
    const pos = stage.getPointerPosition();
    if (pos) {
      draggingPan.current = { x: pos.x, y: pos.y, panX: pan.x, panY: pan.y };
    }
  };

  const handleMouseMove = (e: Konva.KonvaEventObject<PointerEvent>) => {
    const stage = e.target.getStage();
    if (!stage || !image) return;
    const pt = toImageCoords(stage);
    const pos = stage.getPointerPosition();
    const inside = pt && pos && pos.x >= offsetX && pos.y >= offsetY && pt.x < imgW && pt.y < imgH;
    onCursor?.(inside ? { x: Math.floor(pt.x), y: Math.floor(pt.y) } : null);
    if (tool === "lens") setLens(inside ? pos : null);
    if (drawingStart.current && pt) {
      setDraft([
        Math.min(drawingStart.current.x, pt.x),
        Math.min(drawingStart.current.y, pt.y),
        Math.max(drawingStart.current.x, pt.x),
        Math.max(drawingStart.current.y, pt.y),
      ]);
      return;
    }
    if (draggingPan.current) {
      const pos = stage.getPointerPosition();
      if (pos) {
        onViewportChange(zoom, {
          x: draggingPan.current.panX + (pos.x - draggingPan.current.x),
          y: draggingPan.current.panY + (pos.y - draggingPan.current.y),
        });
      }
    }
  };

  const handleMouseUp = () => {
    if (drawingStart.current && draft && onAddBox) {
      const box = draft.map((v) => Math.round(v));
      if (box[2] - box[0] >= 2 && box[3] - box[1] >= 2) onAddBox(box);
    }
    drawingStart.current = null;
    draggingPan.current = null;
    setDraft(null);
  };

  const strokeW = 1.7 / scale;
  const lensRadius = Math.min(88, size.width / 4, size.height / 4);
  const rulerPx = Math.pow(10, Math.floor(Math.log10(110 / scale)));
  const ruler = 5 * rulerPx * scale <= 110 ? 5 * rulerPx : rulerPx;
  const splitX = size.width * divider / 100;
  const Icon = kind === "result" ? Layers3 : ScanLine;

  return (
    <div className="image-viewport">
      <div className="viewport-hud">
        <div className="flex min-w-0 flex-wrap items-center gap-2">
          <Icon size={15} className="shrink-0 text-sky-300" />
          <span className="truncate text-sm font-semibold">{title}</span>
          {tag && <span className="truncate font-mono text-xs text-slate-300">{tag}</span>}
        </div>
        {caption && <p className="mt-1 truncate font-mono text-xs text-slate-300">{caption}</p>}
      </div>
      {onToggleExpand && (
        <button type="button" onClick={onToggleExpand}
          title={expanded ? "退出放大" : "放大此视图"}
          aria-label={expanded ? `退出放大${title}` : `放大${title}`}
          className="absolute right-3 top-3 z-10 rounded bg-black/40 p-1.5 text-slate-200 hover:bg-white/15 hover:text-white">
          {expanded ? <Minimize2 size={16} /> : <Maximize2 size={16} />}
        </button>
      )}
      {image && <div className="viewport-scale" aria-hidden>
        <span style={{ width: ruler * scale }} />{ruler} px
      </div>}
      <div
        ref={hostRef}
        className={`relative min-h-0 flex-1 ${
          image ? (tool === "lens" ? "cursor-zoom-in" : drawBoxes && tool === "box" ? "cursor-crosshair" : "cursor-grab active:cursor-grabbing") : ""
        }`}
      >
        {!image ? (
          <div className="image-viewport-empty absolute inset-0 flex flex-col items-center justify-center px-3 text-center">
            <div className="mb-3 grid size-12 place-items-center rounded-xl border border-white/10 bg-white/5 text-slate-300">
              <Icon size={23} strokeWidth={1.55} />
            </div>
            {emptyTitle && <p className="mb-1 text-base font-semibold text-slate-100">{emptyTitle}</p>}
            <p className="max-w-72 text-sm leading-6 text-slate-300">{emptyText}</p>
          </div>
        ) : (
          <Stage
            className="absolute inset-0"
            width={size.width}
            height={size.height}
            onWheel={handleWheel}
            onPointerDown={handleMouseDown}
            onPointerMove={handleMouseMove}
            onPointerUp={handleMouseUp}
            onPointerCancel={handleMouseUp}
            onPointerLeave={() => {
              setLens(null);
              handleMouseUp();
              if (onCursor) onCursor(null);
            }}
          >
            <Layer x={offsetX} y={offsetY} scaleX={scale} scaleY={scale}>
              <KonvaImage image={image} width={imgW} height={imgH} />
              {swipeImage && (
                <Group clipX={(splitX - offsetX) / scale} clipY={0} clipWidth={Math.max(0, imgW - (splitX - offsetX) / scale)} clipHeight={imgH}>
                  <KonvaImage image={swipeImage} width={imgW} height={imgH} />
                </Group>
              )}
              {drawBoxes &&
                boxes.map(([x0, y0, x1, y1], idx) => (
                  <Rect
                    key={idx}
                    x={x0}
                    y={y0}
                    width={x1 - x0}
                    height={y1 - y0}
                    stroke={idx === selectedBoxIdx ? "#ffef77" : "#49ffe2"}
                    strokeWidth={idx === selectedBoxIdx ? strokeW * 1.6 : strokeW}
                    dash={[strokeW * 4, strokeW * 2.5]}
                    fill={idx === selectedBoxIdx ? "rgba(176,139,62,0.14)" : "rgba(45,212,191,0.045)"}
                  />
                ))}
              {draft && (
                <Rect
                  x={draft[0]}
                  y={draft[1]}
                  width={draft[2] - draft[0]}
                  height={draft[3] - draft[1]}
                  stroke="#49ffe2"
                  strokeWidth={strokeW}
                  dash={[strokeW * 4, strokeW * 2.5]}
                />
              )}
            </Layer>
            {tool === "lens" && lens && (
              <Layer listening={false}>
                <Group x={lens.x} y={lens.y} clipFunc={(ctx) => ctx.arc(0, 0, lensRadius, 0, Math.PI * 2)}>
                  <Circle radius={lensRadius} fill="black" />
                  <KonvaImage
                    image={swipeImage && lens.x >= splitX ? swipeImage : image}
                    x={(offsetX - lens.x) * 3} y={(offsetY - lens.y) * 3}
                    width={imgW * scale * 3} height={imgH * scale * 3} />
                </Group>
                <Circle x={lens.x} y={lens.y} radius={lensRadius} stroke="#48dfca" strokeWidth={2} />
              </Layer>
            )}
          </Stage>
        )}
      </div>
      {swipeImage && (
        <div className="swipe-line" style={{ left: divider + "%" }}>
          <input type="range" aria-label="卷帘分界" min="0" max="100" value={divider}
            style={{ width: size.width, left: -splitX }} onChange={e => setDivider(Number(e.target.value))} />
          <span>↔</span>
        </div>
      )}
    </div>
  );
}

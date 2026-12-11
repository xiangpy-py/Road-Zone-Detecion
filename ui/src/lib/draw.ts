import type { ClassInfo, Detection, FrameResult } from "../types";

export interface View {
  scale: number;
  x: number;
  y: number;
}

export function fitView(imageW: number, imageH: number, boxW: number, boxH: number): View {
  if (!imageW || !imageH || !boxW || !boxH) return { scale: 1, x: 0, y: 0 };
  const scale = Math.min(boxW / imageW, boxH / imageH, 4);
  return { scale, x: (boxW - imageW * scale) / 2, y: (boxH - imageH * scale) / 2 };
}

export function paint(
  ctx: CanvasRenderingContext2D,
  dets: Detection[],
  classes: Map<number, ClassInfo>,
  view: View,
  showLabels: boolean,
  width: number,
  height: number,
  dpr: number,
): void {
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, width, height);
  if (!dets.length) return;

  const { scale, x, y } = view;
  ctx.save();
  ctx.translate(x, y);
  ctx.scale(scale, scale);

  const lineWidth = 2 / scale;
  const fontSize = 12.5 / scale;
  const pad = 3 / scale;
  ctx.lineWidth = lineWidth;
  ctx.font = `600 ${fontSize}px "Noto Sans CJK SC", "Noto Sans SC", "Microsoft YaHei", system-ui, sans-serif`;
  ctx.textBaseline = "top";

  for (const det of dets) {
    const info = classes.get(det.cls);
    const color = info?.color ?? "#2f6fed";
    const [x1, y1, x2, y2] = det.box;
    ctx.strokeStyle = color;
    ctx.strokeRect(x1, y1, Math.max(x2 - x1, 0), Math.max(y2 - y1, 0));
    if (!showLabels) continue;

    const text = `${info?.name_zh ?? det.cls} ${det.conf.toFixed(2)}`;
    const textWidth = ctx.measureText(text).width;
    const boxHeight = fontSize + pad * 2;
    let top = y1 - boxHeight;
    if (top < 0) top = y1;
    ctx.fillStyle = color;
    ctx.fillRect(x1, top, textWidth + pad * 2, boxHeight);
    ctx.fillStyle = "#ffffff";
    ctx.fillText(text, x1 + pad, top + pad);
  }
  ctx.restore();
}

export function frameResultAt(frames: FrameResult[], fps: number, time: number): FrameResult | null {
  if (!frames.length || !fps) return null;
  const index = Math.round(time * fps);
  let low = 0;
  let high = frames.length - 1;
  let best = -1;
  while (low <= high) {
    const mid = (low + high) >> 1;
    if (frames[mid].frame <= index) {
      best = mid;
      low = mid + 1;
    } else {
      high = mid - 1;
    }
  }
  return best >= 0 ? frames[best] : frames[0];
}

export function frameDets(frames: FrameResult[], fps: number, time: number): Detection[] {
  return frameResultAt(frames, fps, time)?.dets ?? [];
}

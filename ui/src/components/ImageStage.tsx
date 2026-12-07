import { useEffect, useRef, useState, type PointerEvent as ReactPointerEvent } from "react";
import { fileSrc } from "../api";
import { fitView, paint, type View } from "../lib/draw";
import type { ClassInfo, Detection } from "../types";

interface Props {
  path: string;
  dets: Detection[];
  classes: Map<number, ClassInfo>;
  showLabels: boolean;
  hasResult: boolean;
  resultError?: string;
  schemeLabel?: string;
}

export function ImageStage({
  path,
  dets,
  classes,
  showLabels,
  hasResult,
  resultError,
  schemeLabel,
}: Props) {
  const viewportRef = useRef<HTMLDivElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const dragRef = useRef<{ startX: number; startY: number; view: View } | null>(null);
  const fittedFor = useRef<string>("");

  const [natural, setNatural] = useState({ w: 0, h: 0 });
  const [size, setSize] = useState({ w: 0, h: 0 });
  const [view, setView] = useState<View>({ scale: 1, x: 0, y: 0 });

  useEffect(() => {
    const element = viewportRef.current;
    if (!element) return;
    const observer = new ResizeObserver(() => {
      setSize({ w: element.clientWidth, h: element.clientHeight });
    });
    observer.observe(element);
    setSize({ w: element.clientWidth, h: element.clientHeight });
    return () => observer.disconnect();
  }, []);

  const fit = (imageW: number, imageH: number) => {
    setView(fitView(imageW, imageH, size.w, size.h));
  };

  useEffect(() => {
    if (!natural.w || !size.w) return;
    const key = `${path}:${natural.w}x${natural.h}:${size.w}x${size.h}`;
    if (fittedFor.current === key) return;
    fittedFor.current = key;
    setView(fitView(natural.w, natural.h, size.w, size.h));
  }, [path, natural, size]);

  useEffect(() => {
    const element = viewportRef.current;
    if (!element) return;
    const handler = (event: WheelEvent) => {
      event.preventDefault();
      const rect = element.getBoundingClientRect();
      const px = event.clientX - rect.left;
      const py = event.clientY - rect.top;
      const factor = Math.exp(-event.deltaY * 0.0015);
      setView((current) => {
        const scale = Math.min(12, Math.max(0.05, current.scale * factor));
        const ratio = scale / current.scale;
        return {
          scale,
          x: px - (px - current.x) * ratio,
          y: py - (py - current.y) * ratio,
        };
      });
    };
    element.addEventListener("wheel", handler, { passive: false });
    return () => element.removeEventListener("wheel", handler);
  }, []);

  useEffect(() => {
    const canvas = canvasRef.current;
    const viewport = viewportRef.current;
    if (!canvas || !viewport) return;
    const dpr = window.devicePixelRatio || 1;
    const width = viewport.clientWidth;
    const height = viewport.clientHeight;
    if (canvas.width !== Math.round(width * dpr) || canvas.height !== Math.round(height * dpr)) {
      canvas.width = Math.round(width * dpr);
      canvas.height = Math.round(height * dpr);
    }
    canvas.style.width = `${width}px`;
    canvas.style.height = `${height}px`;
    const context = canvas.getContext("2d");
    if (!context) return;
    paint(context, dets, classes, view, showLabels, width, height, dpr);
  }, [dets, classes, view, showLabels, size]);

  const onPointerDown = (event: ReactPointerEvent<HTMLDivElement>) => {
    if (event.button !== 0) return;
    dragRef.current = { startX: event.clientX, startY: event.clientY, view };
    event.currentTarget.setPointerCapture(event.pointerId);
  };

  const onPointerMove = (event: ReactPointerEvent<HTMLDivElement>) => {
    const drag = dragRef.current;
    if (!drag) return;
    setView({
      scale: drag.view.scale,
      x: drag.view.x + event.clientX - drag.startX,
      y: drag.view.y + event.clientY - drag.startY,
    });
  };

  const endDrag = (event: ReactPointerEvent<HTMLDivElement>) => {
    dragRef.current = null;
    if (event.currentTarget.hasPointerCapture(event.pointerId)) {
      event.currentTarget.releasePointerCapture(event.pointerId);
    }
  };

  return (
    <div className="stage-wrap">
      <div
        ref={viewportRef}
        className="stage"
        onPointerDown={onPointerDown}
        onPointerMove={onPointerMove}
        onPointerUp={endDrag}
        onPointerCancel={endDrag}
        onDoubleClick={() => fit(natural.w, natural.h)}
      >
        <img
          className="stage-image"
          src={fileSrc(path)}
          alt=""
          draggable={false}
          onLoad={(event) =>
            setNatural({
              w: event.currentTarget.naturalWidth,
              h: event.currentTarget.naturalHeight,
            })
          }
          style={{
            transform: `translate(${view.x}px, ${view.y}px) scale(${view.scale})`,
          }}
        />
        <canvas ref={canvasRef} className="stage-canvas" />
        {!hasResult && !resultError && (
          <div className="stage-empty-tag">
            {schemeLabel ? `当前模型（${schemeLabel}）尚未检测这张图片` : "当前模型尚未检测这张图片"}
          </div>
        )}
        {hasResult && dets.length === 0 && (
          <div className="stage-empty-tag">当前筛选下没有目标</div>
        )}
        {resultError && <div className="stage-error-tag">{resultError}</div>}
      </div>

      <div className="stage-tools">
        <button type="button" className="btn ghost" onClick={() => fit(natural.w, natural.h)}>
          适应窗口
        </button>
        <button
          type="button"
          className="btn ghost"
          onClick={() =>
            setView(
              natural.w
                ? { scale: 1, x: (size.w - natural.w) / 2, y: (size.h - natural.h) / 2 }
                : view,
            )
          }
        >
          1:1
        </button>
        <span className="zoom-label">{Math.round(view.scale * 100)}%</span>
        {natural.w > 0 && (
          <span className="size-label">
            {natural.w} × {natural.h}
          </span>
        )}
      </div>
    </div>
  );
}

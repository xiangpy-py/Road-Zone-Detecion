import { useCallback, useEffect, useRef } from "react";
import { fileSrc } from "../api";
import { frameDets, paint } from "../lib/draw";
import type { ClassInfo, VideoPayload } from "../types";

interface Props {
  path: string;
  payload: VideoPayload | null;
  classes: Map<number, ClassInfo>;
  showLabels: boolean;
  seek: { time: number; nonce: number } | null;
  onTime: (time: number) => void;
  schemeLabel?: string;
}

export function VideoStage({
  path,
  payload,
  classes,
  showLabels,
  seek,
  onTime,
  schemeLabel,
}: Props) {
  const videoRef = useRef<HTMLVideoElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    if (!seek) return;
    const video = videoRef.current;
    if (video) video.currentTime = Math.max(0, seek.time);
  }, [seek]);

  const reportTime = useCallback(
    (time: number) => {
      onTime(time);
    },
    [onTime],
  );

  useEffect(() => {
    let raf = 0;
    let lastReport = 0;
    const loop = () => {
      const video = videoRef.current;
      const canvas = canvasRef.current;
      if (video && canvas) {
        const container = canvas.parentElement;
        if (container) {
          const width = container.clientWidth;
          const height = container.clientHeight;
          const dpr = window.devicePixelRatio || 1;
          if (
            canvas.width !== Math.round(width * dpr) ||
            canvas.height !== Math.round(height * dpr)
          ) {
            canvas.width = Math.round(width * dpr);
            canvas.height = Math.round(height * dpr);
          }
          const context = canvas.getContext("2d");
          if (context) {
            context.setTransform(dpr, 0, 0, dpr, 0, 0);
            context.clearRect(0, 0, width, height);
            if (payload && video.videoWidth && video.videoHeight) {
              const canvasRect = canvas.getBoundingClientRect();
              const videoRect = video.getBoundingClientRect();
              const scale = videoRect.width / video.videoWidth;
              const view = {
                scale,
                x: videoRect.left - canvasRect.left,
                y: videoRect.top - canvasRect.top,
              };
              paint(
                context,
                frameDets(payload.frames, payload.video.fps, video.currentTime),
                classes,
                view,
                showLabels,
                width,
                height,
                dpr,
              );
            }
          }
        }
        const now = performance.now();
        if (now - lastReport > 100) {
          lastReport = now;
          reportTime(video.currentTime);
        }
      }
      raf = requestAnimationFrame(loop);
    };
    raf = requestAnimationFrame(loop);
    return () => cancelAnimationFrame(raf);
  }, [payload, classes, showLabels, reportTime]);

  return (
    <div className="stage-wrap">
      <div className="stage video-stage">
        <video ref={videoRef} src={fileSrc(path)} controls preload="metadata" />
        <canvas ref={canvasRef} className="stage-canvas" />
        {!payload && (
          <div className="stage-empty-tag">
            {schemeLabel ? `当前模型（${schemeLabel}）尚未检测这段视频` : "当前模型尚未检测这段视频"}
          </div>
        )}
      </div>
      {payload && (
        <div className="stage-tools">
          <span className="zoom-label">
            {payload.video.width} × {payload.video.height} · {payload.video.fps.toFixed(1)} fps
          </span>
          <span className="size-label">
            抽样步长 {payload.video.step} 帧 · 已检测 {payload.frames.length} 帧
          </span>
        </div>
      )}
    </div>
  );
}

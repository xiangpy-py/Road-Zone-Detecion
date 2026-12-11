export interface ClassInfo {
  id: number;
  name: string;
  name_zh: string;
  color: string;
}

export interface SchemeInfo {
  key: string;
  label: string;
  arch?: string;
  note?: string;
  model: string;
  imgsz: number;
  tile: number | null;
  overlap: number;
  full_pass: boolean;
  nms_iou: number;
  conf: number;
  max_det: number;
  available: boolean;
  reason: string | null;
}

export interface ReadyPayload {
  classes: ClassInfo[];
  schemes: SchemeInfo[];
  font: string | null;
  ffmpeg: boolean;
  root: string;
}

export interface Detection {
  cls: number;
  conf: number;
  box: [number, number, number, number];
}

export interface ImageResult {
  file: string;
  scheme: string;
  w: number;
  h: number;
  ms: number;
  mode: string;
  dets: Detection[];
  error?: string;
}

export interface FrameResult {
  frame: number;
  t: number;
  ms: number;
  dets: Detection[];
}

export interface VideoInfo {
  fps: number;
  width: number;
  height: number;
  frames: number;
  step: number;
}

export interface VideoPayload {
  scheme: string;
  path: string;
  video: VideoInfo;
  frames: FrameResult[];
}

export interface WorkerSnapshot {
  ready: ReadyPayload | null;
  error: string | null;
  busy: number | null;
}

export interface JobProgress {
  id: number;
  done: number;
  total: number;
  file: string | null;
  ms: number | null;
}

export interface JobDone {
  id: number;
  cancelled: boolean;
  elapsed_ms: number;
}

export interface JobErrorPayload {
  id: number | null;
  message: string;
}

export interface ExportedPayload {
  id: number;
  path: string;
  count: number;
  elapsed_ms: number;
}

export interface WorkerErrorPayload {
  message: string;
}

export type Mode = "image" | "video";

export interface CustomModelParams {
  path: string;
  imgsz: number | null;
  tile: number | null;
  overlap: number;
  full_pass: boolean;
  conf: number;
  max_det: number;
  nms_iou: number;
}

export type TableRow = {
  key: string;
  label: string;
  file: string;
  cls: number;
  conf: number;
  box: number[];
  ms: number;
  seekTime?: number;
};

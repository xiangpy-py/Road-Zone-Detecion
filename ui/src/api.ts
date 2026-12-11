import { convertFileSrc, invoke } from "@tauri-apps/api/core";
import { listen, type UnlistenFn } from "@tauri-apps/api/event";
import type { CustomModelParams, WorkerSnapshot } from "./types";

export const api = {
  workerState: () => invoke<WorkerSnapshot>("get_worker_state"),
  restartWorker: () => invoke<void>("restart_worker"),
  startImages: (files: string[], scheme: string) =>
    invoke<number>("start_images_job", { files, scheme }),
  startVideo: (path: string, scheme: string, step: number) =>
    invoke<number>("start_video_job", { path, scheme, step }),
  cancel: () => invoke<void>("cancel_job"),
  exportImages: (files: string[], scheme: string, conf: number, classes: number[], outDir: string) =>
    invoke<number>("export_images", { files, scheme, conf, classes, outDir }),
  exportVideo: (
    path: string,
    scheme: string,
    conf: number,
    classes: number[],
    step: number,
    out: string,
  ) => invoke<number>("export_video", { path, scheme, conf, classes, step, out }),
  exportCsv: (path: string, header: string[], rows: string[][]) =>
    invoke<string>("export_csv", { path, header, rows }),
  readLog: () => invoke<string>("read_worker_log"),
  pickImages: () => invoke<string[]>("pick_images"),
  pickVideo: () => invoke<string | null>("pick_video"),
  pickModel: () => invoke<string | null>("pick_model"),
  registerCustomModel: (params: CustomModelParams) =>
    invoke<number>("register_custom_model", { ...params }),
  pickDirectory: () => invoke<string | null>("pick_directory"),
  pickSavePath: (defaultName: string, filterName: string, extensions: string[]) =>
    invoke<string | null>("pick_save_path", { defaultName, filterName, extensions }),
  allowAssets: (paths: string[]) => invoke<void>("allow_assets", { paths }),
};

export const fileSrc = (path: string) => convertFileSrc(path);

export const on = <T,>(event: string, handler: (payload: T) => void): Promise<UnlistenFn> =>
  listen<T>(event, (event) => handler(event.payload));

export const basename = (path: string) => path.split(/[\\/]/).pop() ?? path;

export const timestamp = () => {
  const now = new Date();
  const pad = (value: number) => String(value).padStart(2, "0");
  return `${now.getFullYear()}${pad(now.getMonth() + 1)}${pad(now.getDate())}-${pad(now.getHours())}${pad(now.getMinutes())}${pad(now.getSeconds())}`;
};

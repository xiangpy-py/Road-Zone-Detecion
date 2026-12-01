"""桌面端常驻推理 worker：stdin/stdout 走 NDJSON 协议。

stdout 只输出协议 JSON，日志一律 stderr。推理统一调用 engine.Detector，
与评测脚本共用同一份解码/NMS 实现。
"""

from __future__ import annotations

import argparse
import json
import queue
import sys
import threading
import time
import traceback
from collections import OrderedDict
from pathlib import Path

import cv2
import numpy as np
import yaml

from .drawing import COLORS, VideoSink, draw_detections, ffmpeg_available, find_cjk_font
from .engine import Detector

DETECT_FLOOR = 0.02
DEFAULT_MAX_DET = 300
CACHE_LIMIT = 4000


class JobError(Exception):
    """任务级错误：回 error 事件，进程继续可用。"""


class Cancelled(Exception):
    """用户取消当前任务。"""


def _log(message: str) -> None:
    print(f"[worker] {message}", file=sys.stderr, flush=True)


def _read_image(path: str) -> np.ndarray | None:
    try:
        buffer = np.fromfile(path, dtype=np.uint8)
    except OSError:
        return None
    if buffer.size == 0:
        return None
    return cv2.imdecode(buffer, cv2.IMREAD_COLOR)


def _sort_dets(dets: list[dict]) -> list[dict]:
    dets.sort(key=lambda d: d["conf"], reverse=True)
    return dets


def _class_filter(value) -> set[int] | None:
    if value is None:
        return None
    return {int(v) for v in value}


def _filter_dets(dets: list[dict], conf: float, classes: set[int] | None) -> list[dict]:
    return [d for d in dets if d["conf"] >= conf and (classes is None or d["cls"] in classes)]


def _cache_put(cache: "OrderedDict", key, value) -> None:
    cache[key] = value
    cache.move_to_end(key)
    while len(cache) > CACHE_LIMIT:
        cache.popitem(last=False)


class Worker:
    def __init__(self, root: Path, config_path: Path, out) -> None:
        self.root = root
        self.out = out
        self.classes = self._load_classes(config_path.with_name("classes.yaml"))
        self.class_map = {item["id"]: item for item in self.classes}
        self.app_defaults = self._load_app_defaults(config_path.with_name("frozen.yaml"))
        self.schemes = self._load_schemes(config_path, self.app_defaults)
        self.detectors: dict[tuple[str, int], Detector] = {}
        self.image_cache: "OrderedDict[tuple[str, str], dict]" = OrderedDict()
        self.video_cache: "OrderedDict[tuple[str, str], dict]" = OrderedDict()
        self.tasks: "queue.Queue[dict | None]" = queue.Queue()
        self.cancel_event = threading.Event()
        self.cancel_lock = threading.Lock()
        self.cancelled_ids: set[int] = set()
        self.current_id: int | None = None

    # ---------- 配置 ----------

    def _load_classes(self, path: Path) -> list[dict]:
        if not path.is_file():
            raise JobError(f"类别配置不存在：{path}")
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        items = raw.get("classes") if isinstance(raw, dict) else raw
        if not items:
            raise JobError(f"类别配置为空：{path}")
        classes = []
        for index, item in enumerate(items):
            classes.append({
                "id": int(item.get("id", index)),
                "name": str(item.get("name", index)),
                "name_zh": str(item.get("name_zh") or item.get("name") or index),
                "color": COLORS[int(item.get("id", index)) % len(COLORS)],
            })
        return classes

    def _load_app_defaults(self, path: Path) -> dict:
        """桌面端默认阈值来自 frozen.yaml；缺失或损坏时回退到保守值。"""
        defaults = {"conf_whole": 0.25, "conf_tiled": 0.25,
                    "max_det": DEFAULT_MAX_DET, "source": "fallback"}
        if not path.is_file():
            _log(f"未找到 {path.name}，桌面默认阈值回退为 0.25/0.25，max_det={DEFAULT_MAX_DET}")
            return defaults
        try:
            raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
            inference = raw.get("inference") or {}
            defaults.update({
                "conf_whole": float(inference.get("conf_app_whole", defaults["conf_whole"])),
                "conf_tiled": float(inference.get("conf_app_tiled", defaults["conf_tiled"])),
                "max_det": int(inference.get("max_det", defaults["max_det"])),
                "source": path.name,
            })
            _log(f"桌面默认阈值来自 {path.name}：整图 {defaults['conf_whole']}，"
                 f"分块 {defaults['conf_tiled']}，max_det {defaults['max_det']}")
        except Exception as exc:  # noqa: BLE001 - 配置损坏时退回默认值，不阻止启动
            _log(f"读取 {path.name} 失败，回退默认阈值：{exc}")
        return defaults

    def _load_schemes(self, path: Path, defaults: dict) -> dict[str, dict]:
        if not path.is_file():
            raise JobError(f"方案配置不存在：{path}")
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        if not isinstance(raw, dict):
            raise JobError(f"{path} 顶层必须是 mapping（键为方案名），当前是 {type(raw).__name__}")
        schemes: dict[str, dict] = {}
        for key, value in raw.items():
            if not isinstance(value, dict):
                continue
            model = str(value.get("model") or "")
            if not model:
                continue
            model_path = Path(model)
            if not model_path.is_absolute():
                model_path = self.root / model_path
            tile = value.get("tile")
            tile_size = int(tile) if tile else None
            default_conf = defaults["conf_tiled"] if tile_size else defaults["conf_whole"]
            schemes[str(key)] = {
                "key": str(key),
                "label": str(value.get("label") or key),
                "model": model,
                "model_abs": str(model_path),
                "imgsz": int(value.get("imgsz") or 640),
                "tile": tile_size,
                "overlap": float(value.get("overlap", 0.2)),
                "full_pass": bool(value.get("full_pass", False)),
                "nms_iou": float(value.get("nms_iou", 0.7)),
                "conf": float(value.get("conf", default_conf)),
                "max_det": int(value.get("max_det", defaults["max_det"])),
                "available": model_path.is_file(),
                "reason": None if model_path.is_file() else f"模型文件不存在：{model}",
            }
        if not schemes:
            raise JobError(f"{path} 里没有可用方案：需要 mapping 格式，"
                           f"键为方案名，每项至少包含 model 和 imgsz")
        return schemes

    def ready_payload(self) -> dict:
        schemes = [{k: v for k, v in scheme.items() if k != "model_abs"}
                   for scheme in self.schemes.values()]
        return {
            "event": "ready",
            "root": str(self.root),
            "classes": self.classes,
            "schemes": schemes,
            "font": find_cjk_font(),
            "ffmpeg": ffmpeg_available(),
        }

    # ---------- 协议 ----------

    def emit(self, payload: dict) -> None:
        self.out.write(json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n")
        self.out.flush()

    def _read_stdin(self) -> None:
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            try:
                request = json.loads(line)
            except json.JSONDecodeError:
                _log(f"忽略无法解析的请求：{line[:200]}")
                continue
            if not isinstance(request, dict):
                continue
            if request.get("op") == "cancel":
                target = request.get("target")
                with self.cancel_lock:
                    if target is None:
                        self.cancel_event.set()
                    else:
                        target_id = int(target)
                        self.cancelled_ids.add(target_id)
                        if self.current_id == target_id:
                            self.cancel_event.set()
                continue
            self.tasks.put(request)
        self.tasks.put(None)

    def run(self) -> None:
        threading.Thread(target=self._read_stdin, daemon=True).start()
        while True:
            task = self.tasks.get()
            if task is None:
                break
            job_id = task.get("id")
            already = False
            if job_id is not None:
                self.current_id = int(job_id)
                with self.cancel_lock:
                    already = self.current_id in self.cancelled_ids
                self.cancel_event.clear()
            try:
                if already:
                    self.emit({"event": "done", "id": job_id, "cancelled": True, "elapsed_ms": 0})
                else:
                    self._dispatch(task)
            except Cancelled:
                self.emit({"event": "done", "id": job_id, "cancelled": True,
                           "elapsed_ms": 0})
            except JobError as exc:
                _log(f"任务 {job_id} 失败：{exc}")
                self.emit({"event": "error", "id": job_id, "message": str(exc)})
            except Exception as exc:  # noqa: BLE001 - 不让任何异常杀死常驻进程
                traceback.print_exc(file=sys.stderr)
                self.emit({"event": "error", "id": job_id,
                           "message": f"{type(exc).__name__}: {exc}"})
            finally:
                self.current_id = None
                self.cancel_event.clear()

    def _dispatch(self, task: dict) -> None:
        op = task.get("op")
        if op == "predict_images":
            self._predict_images(task)
        elif op == "predict_video":
            self._predict_video(task)
        elif op == "export_images":
            self._export_images(task)
        elif op == "export_video":
            self._export_video(task)
        elif op == "ping":
            self.emit({"event": "pong", "id": task.get("id")})
        else:
            raise JobError(f"未知操作：{op}")

    # ---------- 推理 ----------

    def _scheme(self, key) -> dict:
        scheme = self.schemes.get(str(key))
        if scheme is None:
            raise JobError(f"未知方案：{key}")
        if not scheme["available"]:
            raise JobError(scheme["reason"] or f"方案 {key} 的模型不可用")
        return scheme

    def _detector(self, scheme: dict) -> Detector:
        cache_key = (scheme["model_abs"], scheme["imgsz"])
        detector = self.detectors.get(cache_key)
        if detector is None:
            _log(f"加载模型 {scheme['model']} (imgsz={scheme['imgsz']})")
            detector = Detector(scheme["model_abs"], scheme["imgsz"], conf=scheme["conf"],
                                nms_iou=scheme["nms_iou"], max_det=scheme["max_det"])
            self.detectors[cache_key] = detector
        return detector

    def _infer(self, detector: Detector, scheme: dict, image: np.ndarray) -> list:
        if scheme["tile"]:
            return detector.predict_tiled(image, scheme["tile"], scheme["overlap"],
                                          scheme["full_pass"], scheme["nms_iou"],
                                          DETECT_FLOOR, scheme["max_det"])
        return detector.predict(image, DETECT_FLOOR)

    def _cancelled(self) -> bool:
        return self.cancel_event.is_set()

    def _image_result(self, scheme: dict, file: str) -> dict:
        cache_key = (scheme["key"], file)
        cached = self.image_cache.get(cache_key)
        if cached is not None:
            self.image_cache.move_to_end(cache_key)
            return cached
        image = _read_image(file)
        if image is None:
            raise JobError(f"无法读取图片：{file}")
        detector = self._detector(scheme)
        start = time.perf_counter()
        dets = self._infer(detector, scheme, image)
        elapsed = (time.perf_counter() - start) * 1000
        height, width = image.shape[:2]
        payload = {
            "w": width,
            "h": height,
            "ms": round(elapsed, 1),
            "mode": "tiled" if scheme["tile"] else "single",
            "dets": _sort_dets([det.as_dict() for det in dets]),
        }
        _cache_put(self.image_cache, cache_key, payload)
        return payload

    def _video_result(self, scheme: dict, path: str, step: int, job_id) -> dict:
        cache_key = (scheme["key"], path)
        cached = self.video_cache.get(cache_key)
        if cached is not None and cached["video"]["step"] == step:
            self.video_cache.move_to_end(cache_key)
            return cached

        capture = cv2.VideoCapture(path)
        if not capture.isOpened():
            raise JobError(f"无法打开视频：{path}")
        fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        detector = self._detector(scheme)
        frames: list[dict] = []
        index = 0
        step = max(1, int(step or 1))
        report_every = max(1, (total or 300) // 50)
        try:
            while True:
                if self._cancelled():
                    raise Cancelled()
                ok, frame = capture.read()
                if not ok:
                    break
                if index % step == 0:
                    start = time.perf_counter()
                    dets = self._infer(detector, scheme, frame)
                    frames.append({
                        "frame": index,
                        "t": round(index / fps, 3),
                        "ms": round((time.perf_counter() - start) * 1000, 1),
                        "dets": _sort_dets([det.as_dict() for det in dets]),
                    })
                    if len(frames) % report_every == 0:
                        self.emit({"event": "progress", "id": job_id, "done": index + 1,
                                   "total": total, "file": str(path),
                                   "ms": frames[-1]["ms"]})
                index += 1
        finally:
            capture.release()

        result = {
            "video": {"fps": round(float(fps), 3), "width": width, "height": height,
                      "frames": index, "step": step},
            "frames": frames,
        }
        _cache_put(self.video_cache, cache_key, result)
        return result

    # ---------- 任务 ----------

    def _predict_images(self, task: dict) -> None:
        job_id = task.get("id")
        scheme = self._scheme(task.get("scheme"))
        files = [str(f) for f in task.get("files") or []]
        total = len(files)
        started = time.perf_counter()
        self.emit({"event": "progress", "id": job_id, "done": 0, "total": total,
                   "file": None, "ms": None})
        for index, file in enumerate(files, 1):
            if self._cancelled():
                raise Cancelled()
            payload: dict = {"event": "result", "id": job_id, "file": file,
                             "scheme": scheme["key"]}
            try:
                payload.update(self._image_result(scheme, file))
            except JobError as exc:
                payload.update({"w": 0, "h": 0, "ms": 0.0, "dets": [], "error": str(exc)})
            except Exception as exc:  # noqa: BLE001 - 单文件失败不影响整批
                payload.update({"w": 0, "h": 0, "ms": 0.0, "dets": [],
                                "error": f"{type(exc).__name__}: {exc}"})
            self.emit(payload)
            self.emit({"event": "progress", "id": job_id, "done": index, "total": total,
                       "file": file, "ms": payload.get("ms")})
        self.emit({"event": "done", "id": job_id, "cancelled": False,
                   "elapsed_ms": int((time.perf_counter() - started) * 1000)})

    def _predict_video(self, task: dict) -> None:
        job_id = task.get("id")
        scheme = self._scheme(task.get("scheme"))
        path = str(task.get("path"))
        step = max(1, int(task.get("step") or 1))
        started = time.perf_counter()
        result = self._video_result(scheme, path, step, job_id)
        self.emit({"event": "video", "id": job_id, "scheme": scheme["key"],
                   "path": path, **result})
        self.emit({"event": "done", "id": job_id, "cancelled": False,
                   "elapsed_ms": int((time.perf_counter() - started) * 1000)})

    def _export_images(self, task: dict) -> None:
        job_id = task.get("id")
        scheme = self._scheme(task.get("scheme"))
        files = [str(f) for f in task.get("files") or []]
        conf = float(task["conf"] if task.get("conf") is not None else scheme["conf"])
        classes = _class_filter(task.get("classes"))
        out_dir = Path(task.get("out_dir") or self.root / "runs/ui/export")
        out_dir.mkdir(parents=True, exist_ok=True)
        total = len(files)
        written = 0
        started = time.perf_counter()
        for index, file in enumerate(files, 1):
            if self._cancelled():
                raise Cancelled()
            result = self._image_result(scheme, file)
            image = _read_image(file)
            if image is None:
                raise JobError(f"无法读取图片：{file}")
            dets = _filter_dets(result["dets"], conf, classes)
            drawn = draw_detections(image, dets, self.class_map)
            target = out_dir / f"{Path(file).stem}.jpg"
            ok, buffer = cv2.imencode(".jpg", drawn, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
            if not ok:
                raise JobError(f"图片编码失败：{file}")
            buffer.tofile(str(target))
            written += 1
            self.emit({"event": "progress", "id": job_id, "done": index, "total": total,
                       "file": file, "ms": result["ms"]})
        self.emit({"event": "exported", "id": job_id, "path": str(out_dir), "count": written,
                   "elapsed_ms": int((time.perf_counter() - started) * 1000)})
        self.emit({"event": "done", "id": job_id, "cancelled": False,
                   "elapsed_ms": int((time.perf_counter() - started) * 1000)})

    def _export_video(self, task: dict) -> None:
        job_id = task.get("id")
        scheme = self._scheme(task.get("scheme"))
        path = str(task.get("path"))
        step = max(1, int(task.get("step") or 1))
        conf = float(task["conf"] if task.get("conf") is not None else scheme["conf"])
        classes = _class_filter(task.get("classes"))
        out = Path(task.get("out") or self.root / "runs/ui/export/带框视频.mp4")
        out.parent.mkdir(parents=True, exist_ok=True)
        started = time.perf_counter()

        result = self._video_result(scheme, path, step, job_id)
        info = result["video"]
        by_frame = {frame["frame"]: frame["dets"] for frame in result["frames"]}
        total = info["frames"] or 0
        report_every = max(1, total // 50)

        capture = cv2.VideoCapture(path)
        if not capture.isOpened():
            raise JobError(f"无法打开视频：{path}")
        sink = VideoSink(out, info["width"], info["height"], info["fps"], audio_source=Path(path))
        current: list[dict] = []
        index = 0
        try:
            while True:
                if self._cancelled():
                    sink.abort()
                    out.unlink(missing_ok=True)
                    raise Cancelled()
                ok, frame = capture.read()
                if not ok:
                    break
                if index in by_frame:
                    current = _filter_dets(by_frame[index], conf, classes)
                if current:
                    frame = draw_detections(frame, current, self.class_map)
                sink.write(frame)
                if index % report_every == 0:
                    self.emit({"event": "progress", "id": job_id, "done": index + 1,
                               "total": total, "file": str(out), "ms": None})
                index += 1
        except Cancelled:
            raise
        except Exception:
            sink.abort()
            raise
        finally:
            capture.release()
        sink.close()
        if sink.frames == 0:
            raise JobError("视频没有可导出的帧")
        self.emit({"event": "exported", "id": job_id, "path": str(out), "count": sink.frames,
                   "elapsed_ms": int((time.perf_counter() - started) * 1000)})
        self.emit({"event": "done", "id": job_id, "cancelled": False,
                   "elapsed_ms": int((time.perf_counter() - started) * 1000)})


def main() -> None:
    parser = argparse.ArgumentParser(description="桌面端推理 worker")
    parser.add_argument("--config", default="config/schemes.yaml")
    parser.add_argument("--root", default=".")
    args = parser.parse_args()

    out = sys.stdout
    sys.stdout = sys.stderr  # 库里任何 print 都不能污染协议

    root = Path(args.root).resolve()
    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = root / config_path

    try:
        worker = Worker(root, config_path, out)
    except Exception as exc:  # noqa: BLE001 - 配置错误要明确回报给界面
        traceback.print_exc(file=sys.stderr)
        out.write(json.dumps({"event": "error", "id": None,
                              "message": f"配置加载失败：{exc}"}, ensure_ascii=False) + "\n")
        out.flush()
        sys.exit(1)

    worker.emit(worker.ready_payload())
    _log(f"worker 就绪，根目录 {root}，方案 {list(worker.schemes)}")
    worker.run()


if __name__ == "__main__":
    main()

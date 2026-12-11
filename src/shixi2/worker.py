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
import onnxruntime as ort

from .config import load_app_defaults, load_classes, load_schemes
from .drawing import VideoSink, draw_detections, ffmpeg_available, find_cjk_font
from .engine import Detector

DETECT_FLOOR = 0.02
CACHE_LIMIT = 4000
CUSTOM_KEY = "custom"
CUSTOM_MODEL_FILE = "custom_model.json"


class JobError(Exception):
    """任务级错误：回 error 事件，进程继续可用。"""


class Cancelled(Exception):
    """用户取消当前任务。"""


def _log(message: str) -> None:
    print(f"[worker] {message}", file=sys.stderr, flush=True)


def read_image(path: str) -> np.ndarray | None:
    try:
        buffer = np.fromfile(path, dtype=np.uint8)
    except OSError:
        return None
    if buffer.size == 0:
        return None
    return cv2.imdecode(buffer, cv2.IMREAD_COLOR)


def sort_dets(dets: list[dict]) -> list[dict]:
    dets.sort(key=lambda d: d["conf"], reverse=True)
    return dets


def class_filter(value) -> set[int] | None:
    if value is None:
        return None
    return {int(v) for v in value}


def filter_dets(dets: list[dict], conf: float, classes: set[int] | None) -> list[dict]:
    return [d for d in dets if d["conf"] >= conf and (classes is None or d["cls"] in classes)]


def infer_image(detector: Detector, scheme: dict, image: np.ndarray) -> list:
    if scheme["tile"]:
        return detector.predict_tiled(image, scheme["tile"], scheme["overlap"],
                                      scheme["full_pass"], scheme["nms_iou"],
                                      DETECT_FLOOR, scheme["max_det"])
    return detector.predict(image, DETECT_FLOOR)


def _cache_put(cache: "OrderedDict", key, value) -> None:
    cache[key] = value
    cache.move_to_end(key)
    while len(cache) > CACHE_LIMIT:
        cache.popitem(last=False)


class Worker:
    def __init__(self, root: Path, config_path: Path, out) -> None:
        self.root = root
        self.out = out
        self.classes = load_classes(config_path.with_name("classes.yaml"))
        self.class_map = {item["id"]: item for item in self.classes}
        self.app_defaults = load_app_defaults(config_path.with_name("frozen.yaml"), _log)
        self.schemes = load_schemes(config_path, self.app_defaults, root)
        self.detectors: dict[tuple[str, int], Detector] = {}
        self.image_cache: "OrderedDict[tuple[str, str], dict]" = OrderedDict()
        self.video_cache: "OrderedDict[tuple[str, str], dict]" = OrderedDict()
        self.tasks: "queue.Queue[dict | None]" = queue.Queue()
        self.cancel_event = threading.Event()
        self.cancel_lock = threading.Lock()
        self.cancelled_ids: set[int] = set()
        self.current_id: int | None = None
        self._restore_custom_model()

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
        elif op == "add_custom_scheme":
            self._add_custom_scheme(task)
        elif op == "export_images":
            self._export_images(task)
        elif op == "export_video":
            self._export_video(task)
        elif op == "ping":
            self.emit({"event": "pong", "id": task.get("id")})
        else:
            raise JobError(f"未知操作：{op}")

    # ---------- 自定义模型 ----------

    @staticmethod
    def _session_imgsz(session: "ort.InferenceSession") -> int | None:
        shape = session.get_inputs()[0].shape
        if len(shape) < 2:
            return None
        height, width = shape[-2], shape[-1]
        if isinstance(height, int) and isinstance(width, int) and height > 0 and width > 0:
            return height if height == width else max(height, width)
        return None

    def _register_custom(self, task: dict, validate: bool) -> dict:
        path = Path(str(task.get("path") or "")).expanduser()
        if not path.is_file():
            raise JobError(f"模型文件不存在：{path}")
        if path.suffix.lower() != ".onnx":
            raise JobError(f"只支持 ONNX 模型（.onnx）：{path.name}")

        imgsz = int(task.get("imgsz") or 0)
        if validate:
            try:
                session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
            except Exception as exc:  # noqa: BLE001 - 任何加载失败都回给界面
                raise JobError(f"模型无法加载：{type(exc).__name__}: {exc}") from exc
            detected = self._session_imgsz(session)
            if detected:
                imgsz = detected
        if imgsz <= 0:
            raise JobError("输入尺寸无效：模型输入是动态尺寸时需要在界面填写 imgsz")

        tile = int(task["tile"]) if task.get("tile") else None
        defaults = self.app_defaults
        scheme = {
            "key": CUSTOM_KEY,
            "label": f"自定义 · {path.name}",
            "arch": "自定义模型",
            "note": f"用户选择的本地模型：{path}",
            "model": str(path),
            "model_abs": str(path),
            "imgsz": imgsz,
            "tile": tile,
            "overlap": float(task.get("overlap") or 0.2),
            "full_pass": bool(task.get("full_pass", False)),
            "nms_iou": float(task.get("nms_iou") or 0.7),
            "conf": float(task.get("conf") or (defaults["conf_tiled"] if tile else defaults["conf_whole"])),
            "max_det": int(task.get("max_det") or defaults["max_det"]),
            "available": True,
            "reason": None,
        }
        self.schemes[CUSTOM_KEY] = scheme
        for key in [k for k in self.detectors if k[0] == CUSTOM_KEY]:
            self.detectors.pop(key, None)
        return scheme

    def _custom_spec_path(self) -> Path:
        return self.root / "runs/ui" / CUSTOM_MODEL_FILE

    @staticmethod
    def _custom_spec(scheme: dict) -> dict:
        return {
            "path": scheme["model"],
            "imgsz": scheme["imgsz"],
            "tile": scheme["tile"],
            "overlap": scheme["overlap"],
            "full_pass": scheme["full_pass"],
            "conf": scheme["conf"],
            "max_det": scheme["max_det"],
            "nms_iou": scheme["nms_iou"],
        }

    def _save_custom_model(self, spec: dict) -> None:
        target = self._custom_spec_path()
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(json.dumps(spec, ensure_ascii=False), encoding="utf-8")
        except OSError as exc:
            _log(f"保存自定义模型记录失败：{exc}")

    def _restore_custom_model(self) -> None:
        spec_path = self._custom_spec_path()
        if not spec_path.is_file():
            return
        try:
            spec = json.loads(spec_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            _log(f"读取自定义模型记录失败，忽略：{exc}")
            return
        try:
            scheme = self._register_custom(spec, validate=False)
            _log(f"已恢复自定义模型 {scheme['model']} (imgsz={scheme['imgsz']})")
        except JobError as exc:
            _log(f"自定义模型不可用，已忽略：{exc}")

    def _add_custom_scheme(self, task: dict) -> None:
        scheme = self._register_custom(task, validate=True)
        self._save_custom_model(self._custom_spec(scheme))
        _log(f"注册自定义模型 {scheme['model']} (imgsz={scheme['imgsz']}, tile={scheme['tile']})")
        self.emit(self.ready_payload())
        self.emit({"event": "done", "id": task.get("id"), "elapsed_ms": 0, "custom": True})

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

    def _cancelled(self) -> bool:
        return self.cancel_event.is_set()

    def _image_result(self, scheme: dict, file: str) -> dict:
        cache_key = (scheme["key"], file)
        cached = self.image_cache.get(cache_key)
        if cached is not None:
            self.image_cache.move_to_end(cache_key)
            return cached
        image = read_image(file)
        if image is None:
            raise JobError(f"无法读取图片：{file}")
        detector = self._detector(scheme)
        start = time.perf_counter()
        dets = infer_image(detector, scheme, image)
        elapsed = (time.perf_counter() - start) * 1000
        height, width = image.shape[:2]
        payload = {
            "w": width,
            "h": height,
            "ms": round(elapsed, 1),
            "mode": "tiled" if scheme["tile"] else "single",
            "dets": sort_dets([det.as_dict() for det in dets]),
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
                    dets = infer_image(detector, scheme, frame)
                    frames.append({
                        "frame": index,
                        "t": round(index / fps, 3),
                        "ms": round((time.perf_counter() - start) * 1000, 1),
                        "dets": sort_dets([det.as_dict() for det in dets]),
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
        classes = class_filter(task.get("classes"))
        out_dir = Path(task.get("out_dir") or self.root / "runs/ui/export")
        out_dir.mkdir(parents=True, exist_ok=True)
        total = len(files)
        written = 0
        started = time.perf_counter()
        for index, file in enumerate(files, 1):
            if self._cancelled():
                raise Cancelled()
            result = self._image_result(scheme, file)
            image = read_image(file)
            if image is None:
                raise JobError(f"无法读取图片：{file}")
            dets = filter_dets(result["dets"], conf, classes)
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
        classes = class_filter(task.get("classes"))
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
                    current = filter_dets(by_frame[index], conf, classes)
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

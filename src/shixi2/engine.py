"""ONNX 推理引擎：解码、letterbox、分块、坐标还原、类别内 NMS。

云端评测、桌面端 worker 共用这一份实现，保证两边数字一致。
模型用 ultralytics 默认方式导出（不带 NMS），输出 (1, 4+nc, anchors)；
也兼容 nms=True 导出的 (1, 300, 6)。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort


@dataclass
class Detection:
    x1: float
    y1: float
    x2: float
    y2: float
    score: float
    cls: int

    def as_dict(self) -> dict:
        return {"cls": int(self.cls), "conf": round(float(self.score), 5),
                "box": [round(float(v), 2) for v in (self.x1, self.y1, self.x2, self.y2)]}


def letterbox(image: np.ndarray, size: int) -> tuple[np.ndarray, float, int, int]:
    height, width = image.shape[:2]
    ratio = min(size / height, size / width)
    new_w, new_h = round(width * ratio), round(height * ratio)
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    dw, dh = (size - new_w) / 2, (size - new_h) / 2
    top, bottom = round(dh - 0.1), round(dh + 0.1)
    left, right = round(dw - 0.1), round(dw + 0.1)
    padded = cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))
    return padded, ratio, left, top


def nms(boxes: np.ndarray, scores: np.ndarray, classes: np.ndarray, iou_thr: float, max_det: int) -> np.ndarray:
    keep: list[int] = []
    order = scores.argsort()[::-1]
    while order.size and len(keep) < max_det:
        i = int(order[0])
        keep.append(i)
        rest = order[1:]
        xx1 = np.maximum(boxes[i, 0], boxes[rest, 0])
        yy1 = np.maximum(boxes[i, 1], boxes[rest, 1])
        xx2 = np.minimum(boxes[i, 2], boxes[rest, 2])
        yy2 = np.minimum(boxes[i, 3], boxes[rest, 3])
        inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
        area_i = (boxes[i, 2] - boxes[i, 0]) * (boxes[i, 3] - boxes[i, 1])
        area_r = (boxes[rest, 2] - boxes[rest, 0]) * (boxes[rest, 3] - boxes[rest, 1])
        iou = inter / np.clip(area_i + area_r - inter, 1e-9, None)
        order = rest[(iou <= iou_thr) | (classes[rest] != classes[i])]
    return np.array(keep, dtype=int)


def decode(raw: np.ndarray, conf: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """返回输入坐标系下的 xyxy、score、cls。"""
    out = raw[0]
    if out.shape[0] <= 1000 and out.shape[1] == 6:
        keep = out[:, 4] >= conf
        return out[keep, :4], out[keep, 4], out[keep, 5].astype(np.int32)
    pred = out.T
    cls_scores = pred[:, 4:]
    cls = cls_scores.argmax(axis=1)
    score = cls_scores[np.arange(len(cls)), cls]
    keep = score >= conf
    xywh = pred[keep, :4]
    boxes = np.concatenate([xywh[:, :2] - xywh[:, 2:] / 2, xywh[:, :2] + xywh[:, 2:] / 2], axis=1)
    return boxes, score[keep], cls[keep].astype(np.int32)


class Detector:
    def __init__(self, model: Path | str, imgsz: int, conf: float = 0.25,
                 nms_iou: float = 0.7, max_det: int = 300, providers: list[str] | None = None):
        self.imgsz = imgsz
        self.conf = conf
        self.nms_iou = nms_iou
        self.max_det = max_det
        self.session = ort.InferenceSession(str(model), providers=providers or ["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name

    def _run(self, image: np.ndarray, conf: float) -> list[Detection]:
        padded, ratio, left, top = letterbox(image, self.imgsz)
        tensor = padded[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0
        raw = self.session.run(None, {self.input_name: tensor})[0]
        boxes, scores, classes = decode(raw, conf)
        height, width = image.shape[:2]
        dets = [
            Detection(min(max((x1 - left) / ratio, 0), width), min(max((y1 - top) / ratio, 0), height),
                      min(max((x2 - left) / ratio, 0), width), min(max((y2 - top) / ratio, 0), height),
                      float(score), int(cls))
            for (x1, y1, x2, y2), score, cls in zip(boxes, scores, classes)
        ]
        if not dets:
            return []
        arr = np.array([[d.x1, d.y1, d.x2, d.y2] for d in dets], dtype=np.float32)
        keep = nms(arr, np.array([d.score for d in dets], dtype=np.float32),
                   np.array([d.cls for d in dets], dtype=np.int32), self.nms_iou, self.max_det)
        return [dets[i] for i in keep]

    def predict(self, image: np.ndarray, conf: float | None = None) -> list[Detection]:
        return self._run(image, self.conf if conf is None else conf)

    def predict_tiled(self, image: np.ndarray, tile: int, overlap: float = 0.2,
                      full_pass: bool = False, nms_iou: float | None = None,
                      conf: float | None = None, max_det: int | None = None) -> list[Detection]:
        height, width = image.shape[:2]
        threshold = self.conf if conf is None else conf
        limit = self.max_det if max_det is None else max_det
        iou_thr = self.nms_iou if nms_iou is None else nms_iou
        stride = max(1, int(tile * (1 - overlap)))
        xs = list(range(0, max(width - tile, 0) + 1, stride))
        ys = list(range(0, max(height - tile, 0) + 1, stride))
        if xs[-1] != max(width - tile, 0):
            xs.append(max(width - tile, 0))
        if ys[-1] != max(height - tile, 0):
            ys.append(max(height - tile, 0))

        dets = self.predict(image, threshold) if full_pass else []
        for y in ys:
            for x in xs:
                crop = image[y:y + tile, x:x + tile]
                padded, ratio, left, top = letterbox(crop, self.imgsz)
                tensor = padded[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0
                raw = self.session.run(None, {self.input_name: tensor})[0]
                boxes, scores, classes = decode(raw, threshold)
                for (x1, y1, x2, y2), score, cls in zip(boxes, scores, classes):
                    dets.append(Detection(
                        min(max((x1 - left) / ratio + x, 0), width), min(max((y1 - top) / ratio + y, 0), height),
                        min(max((x2 - left) / ratio + x, 0), width), min(max((y2 - top) / ratio + y, 0), height),
                        float(score), int(cls),
                    ))
        if not dets:
            return []
        arr = np.array([[d.x1, d.y1, d.x2, d.y2] for d in dets], dtype=np.float32)
        keep = nms(arr, np.array([d.score for d in dets], dtype=np.float32),
                   np.array([d.cls for d in dets], dtype=np.int32), iou_thr, limit)
        return [dets[i] for i in keep]

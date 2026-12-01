"""导出不带 NMS 的 ONNX，并用引擎与 PyTorch 预测做一致性校验。

应用和评测都只吃这个 ONNX，所以导出后先证明两边框一致，再拿去跑指标。
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from .engine import Detector


def iou(a: np.ndarray, b: np.ndarray) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def check(onnx_path: Path, weights: Path, imgsz: int, list_file: Path, count: int) -> None:
    detector = Detector(onnx_path, imgsz, conf=0.25, nms_iou=0.7, max_det=300)
    model = YOLO(str(weights))
    images = [Path(line.strip()) for line in list_file.read_text(encoding="utf-8").splitlines()[:count]]
    for path in images:
        image = cv2.imread(str(path))
        dets = detector.predict(image)
        pred = model.predict(str(path), imgsz=imgsz, conf=0.25, iou=0.7, max_det=300, rect=False, verbose=False)[0]
        ref = np.concatenate([
            pred.boxes.xyxy.cpu().numpy(), pred.boxes.conf.cpu().numpy()[:, None],
            pred.boxes.cls.cpu().numpy()[:, None],
        ], axis=1) if len(pred.boxes) else np.zeros((0, 6))

        ious = []
        for box in ref:
            best = max((iou(box[:4], np.array([d.x1, d.y1, d.x2, d.y2]))
                        for d in dets if d.cls == int(box[5])), default=0.0)
            ious.append(best)
        mean_iou = float(np.mean(ious)) if ious else 1.0
        matched = int(sum(i >= 0.9 for i in ious))
        print(f"{path.name}: torch={len(ref)} onnx={len(dets)} matched={matched} meanIoU={mean_iou:.4f}")
        if mean_iou < 0.9:
            raise SystemExit("ONNX 与 PyTorch 差异过大，先查解码/letterbox/坐标还原")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--out", type=Path, help="默认 models/<权重名>.onnx")
    parser.add_argument("--check-list", type=Path, help="用于一致性校验的图片列表 txt")
    parser.add_argument("--check-count", type=int, default=5)
    args = parser.parse_args()

    out = args.out or Path("models") / f"{args.weights.parent.parent.name}_{args.imgsz}.onnx"
    out.parent.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(args.weights))
    exported = Path(model.export(format="onnx", imgsz=args.imgsz, opset=12,
                                 simplify=False, dynamic=False, batch=1))
    exported.replace(out)
    print(f"ONNX: {out} ({out.stat().st_size / 1e6:.1f} MB)")

    if args.check_list:
        check(out, args.weights, args.imgsz, args.check_list, args.check_count)


if __name__ == "__main__":
    main()

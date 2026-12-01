"""用 ONNX 引擎在测试集上生成 COCO 预测，供 evaluate.py 复用。

支持整图与分块（SAHI 思路）两种推理；分块参数在这里冻结，评测只读结果。
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

from .engine import Detector


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--data", type=Path, default=Path("data/yolo"))
    parser.add_argument("--ann", type=Path, required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--tile", type=int, default=0, help="0 表示整图推理")
    parser.add_argument("--overlap", type=float, default=0.2)
    parser.add_argument("--full-pass", action="store_true", help="分块时额外跑一次整图")
    parser.add_argument("--conf", type=float, default=0.001)
    parser.add_argument("--nms-iou", type=float, default=None,
                        help="默认整图 0.7、分块 0.5；与 frozen 记录一致")
    parser.add_argument("--max-det", type=int, default=300)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    args = parser.parse_args()

    ann_path = args.ann / "instances_val_gps_split.json" if args.ann.is_dir() else args.ann
    gt = json.loads(ann_path.read_text(encoding="utf-8"))
    id_by_name = {im["file_name"]: im["id"] for im in gt["images"]}
    files = [line.strip() for line in (args.data / f"{args.split}.txt").read_text(encoding="utf-8").splitlines()]
    files = [f for f in files if Path(f).name in id_by_name]
    if args.limit:
        files = files[: args.limit]

    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if args.device == "cuda" else None
    nms_iou = args.nms_iou if args.nms_iou is not None else (0.5 if args.tile else 0.7)
    detector = Detector(args.model, args.imgsz, conf=args.conf, nms_iou=nms_iou,
                        max_det=args.max_det, providers=providers)
    preds, times, tiles = [], [], []
    for index, path in enumerate(files, 1):
        image = cv2.imread(path)
        start = time.perf_counter()
        if args.tile:
            dets = detector.predict_tiled(image, args.tile, args.overlap, args.full_pass,
                                          nms_iou, args.conf, args.max_det)
        else:
            dets = detector.predict(image, args.conf)
        times.append(time.perf_counter() - start)
        image_id = id_by_name[Path(path).name]
        for det in dets:
            preds.append({"image_id": image_id, "category_id": det.cls,
                          "bbox": [float(det.x1), float(det.y1), float(det.x2 - det.x1), float(det.y2 - det.y1)],
                          "score": float(det.score)})
        if index % 50 == 0 or index == len(files):
            print(f"\r{index}/{len(files)}", end="", flush=True)
    print()

    out = Path("runs/preds") / f"{args.name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(preds), encoding="utf-8")
    meta = {
        "model": str(args.model), "imgsz": args.imgsz, "tile": args.tile or None,
        "overlap": args.overlap, "full_pass": args.full_pass, "conf": args.conf,
        "nms_iou": nms_iou, "max_det": args.max_det, "device": args.device,
        "images": len(files), "preds": len(preds),
        "ms_median": float(np.median(times) * 1000),
        "ms_p95": float(np.percentile(times, 95) * 1000),
    }
    (out.parent / f"{args.name}.meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"预测 {len(preds)} 条 -> {out}")
    print(f"单帧耗时 中位 {meta['ms_median']:.1f} ms，P95 {meta['ms_p95']:.1f} ms")


if __name__ == "__main__":
    main()

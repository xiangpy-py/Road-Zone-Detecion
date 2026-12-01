"""在 dev 上扫分块推理参数，按 AP50/AP_S/耗时选方案。

结果写 runs/sweep/<name>.csv 与 .md，供 config/frozen.yaml 冻结。
"""

from __future__ import annotations

import argparse
import itertools
import json
import time
from pathlib import Path

import cv2
import numpy as np

from shixi2.engine import Detector
from shixi2.evaluate import coco_stats, load_classes, remap_gt


def floats(text: str) -> list[float]:
    return [float(v) for v in text.split(",")]


def ints(text: str) -> list[int]:
    return [int(v) for v in text.split(",")]


def resolve_models(pairs: list[str], default: Path) -> dict[int, Path]:
    models = {0: default}
    for pair in pairs:
        tile, path = pair.split("=")
        models[int(tile)] = Path(path)
    return models


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="整图/默认 imgsz 的 ONNX")
    parser.add_argument("--model-by-tile", action="append", default=[], metavar="TILE=PATH",
                        help="不同 tile 用不同输入尺寸的 ONNX，如 640=models/s2_11s_640.onnx")
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--data", type=Path, default=Path("data/yolo"))
    parser.add_argument("--split", default="dev")
    parser.add_argument("--ann", type=Path, required=True)
    parser.add_argument("--classes", type=Path, default=Path("config/classes.yaml"))
    parser.add_argument("--tiles", default="0,640,960")
    parser.add_argument("--overlaps", default="0.1,0.2,0.3")
    parser.add_argument("--full-passes", default="off,on")
    parser.add_argument("--nms-ious", default="0.6")
    parser.add_argument("--confs", default="0.001")
    parser.add_argument("--max-det", type=int, default=300)
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--name", required=True)
    args = parser.parse_args()

    classes = load_classes(args.classes)
    ann_path = args.ann / "instances_val_gps_split.json" if args.ann.is_dir() else args.ann
    names = [line.strip() for line in (args.data / f"{args.split}.txt").read_text(encoding="utf-8").splitlines()]
    names = [n for n in names if Path(n).exists()]
    if args.limit:
        names = names[: args.limit]
    gt = remap_gt(json.loads(ann_path.read_text(encoding="utf-8")), classes, files={Path(n).name for n in names})
    id_by_name = {im["file_name"]: im["id"] for im in gt["images"]}
    dropped = len(names) - len(id_by_name)
    if dropped:
        print(f"跳过 {dropped} 张无标注图像")
    names = [n for n in names if Path(n).name in id_by_name]

    out = Path("runs/sweep") / args.name
    out.mkdir(parents=True, exist_ok=True)
    gt_path = out / "gt.json"
    gt_path.write_text(json.dumps(gt), encoding="utf-8")
    models = resolve_models(args.model_by_tile, args.model)
    custom_tiles = {int(pair.split("=")[0]) for pair in args.model_by_tile}

    rows = []
    configs = itertools.product(ints(args.tiles), floats(args.overlaps), args.full_passes.split(","),
                                floats(args.nms_ious), floats(args.confs))
    for tile, overlap, full_pass, nms_iou, conf in configs:
        tiled = tile > 0
        model = models.get(tile if tiled else 0) or (args.model if tiled and tile == args.imgsz else None)
        if model is None:
            raise SystemExit(f"tile={tile} 没有对应 ONNX，用 --model-by-tile {tile}=... 指定")
        # 按 tile 单独导出的 ONNX 是静态输入，输入边长必须与该 tile 一致
        imgsz = tile if tiled and tile in custom_tiles else args.imgsz
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if args.device == "cuda" else None
        detector = Detector(model, imgsz, conf=conf, nms_iou=nms_iou, max_det=args.max_det, providers=providers)
        warm = cv2.imread(names[0])
        if tiled:
            detector.predict_tiled(warm, tile, overlap, full_pass == "on", nms_iou, conf, args.max_det)
        else:
            detector.predict(warm, conf)
        preds, times = [], []
        for path in names:
            image = cv2.imread(path)
            start = time.perf_counter()
            if tiled:
                dets = detector.predict_tiled(image, tile, overlap, full_pass == "on", nms_iou, conf, args.max_det)
            else:
                dets = detector.predict(image, conf)
            times.append(time.perf_counter() - start)
            image_id = id_by_name[Path(path).name]
            for det in dets:
                preds.append({"image_id": image_id, "category_id": det.cls,
                              "bbox": [float(det.x1), float(det.y1),
                                       float(det.x2 - det.x1), float(det.y2 - det.y1)],
                              "score": float(det.score)})
        stats = coco_stats(gt_path, preds)
        row = {
            "tile": tile, "imgsz": imgsz, "overlap": overlap if tiled else None, "full_pass": full_pass if tiled else None,
            "nms_iou": nms_iou, "conf": conf, "images": len(names), "preds": len(preds),
            "ms_median": float(np.median(times) * 1000), "ms_p95": float(np.percentile(times, 95) * 1000),
            **stats,
        }
        rows.append(row)
        print(f"tile={tile} imgsz={imgsz} overlap={row['overlap']} full={row['full_pass']} iou={nms_iou} conf={conf} "
              f"-> AP50 {stats['AP50']:.4f} AP {stats['AP']:.4f} AP_S {stats['AP_S']:.4f} "
              f"{row['ms_median']:.0f}ms", flush=True)

    rows.sort(key=lambda r: (r["AP50"], r["AP_S"]), reverse=True)
    keys = ["tile", "imgsz", "overlap", "full_pass", "nms_iou", "conf", "AP", "AP50", "AP75",
            "AP_S", "AP_M", "AP_L", "ms_median", "ms_p95", "preds"]
    (out / "sweep.csv").write_text(
        ",".join(keys) + "\n" + "\n".join(
            ",".join("" if r[k] is None else (f"{r[k]:.4f}" if isinstance(r[k], float) else str(r[k])) for k in keys)
            for r in rows), encoding="utf-8")
    lines = [f"# {args.name}（split={args.split}，{len(names)} 张，耗时列为 {args.device}）", "",
             "| tile | imgsz | overlap | full | nms_iou | conf | AP | AP50 | AP75 | AP_S | AP_M | AP_L | ms |",
             "|---:|---:|---:|:--:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        lines.append(f"| {r['tile']} | {r['imgsz']} | {r['overlap'] or '-'} | {r['full_pass'] or '-'} | {r['nms_iou']} | "
                     f"{r['conf']} | {r['AP']:.3f} | {r['AP50']:.3f} | {r['AP75']:.3f} | {r['AP_S']:.3f} | "
                     f"{r['AP_M']:.3f} | {r['AP_L']:.3f} | {r['ms_median']:.0f} |")
    (out / "sweep.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"\n{out / 'sweep.md'}")


if __name__ == "__main__":
    main()

"""在已缓存的预测上扫置信度阈值，给出 P/R/F1，用于定桌面端默认阈值。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from shixi2.evaluate import load_classes, prf, remap_gt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pred", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("data/yolo"))
    parser.add_argument("--ann", type=Path, required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--classes", type=Path, default=Path("config/classes.yaml"))
    parser.add_argument("--confs", default="0.15,0.2,0.25,0.3,0.35,0.4,0.45,0.5,0.6,0.7")
    args = parser.parse_args()

    classes = load_classes(args.classes)
    ann_path = args.ann / "instances_val_gps_split.json" if args.ann.is_dir() else args.ann
    files = [line.strip() for line in (args.data / f"{args.split}.txt").read_text(encoding="utf-8").splitlines()]
    gt = remap_gt(json.loads(ann_path.read_text(encoding="utf-8")), classes,
                  files={Path(f).name for f in files})
    ids = {im["id"] for im in gt["images"]}
    preds = [p for p in json.loads(args.pred.read_text(encoding="utf-8")) if p["image_id"] in ids]

    print(f"{args.pred.name}（{len(preds)} 框 / {len(gt['images'])} 图）")
    print("| conf | P | R | F1 | 宏平均 F1 |")
    print("|---:|---:|---:|---:|---:|")
    for conf in (float(v) for v in args.confs.split(",")):
        rows = prf(gt, preds, conf, len(classes))
        tp = sum(r["tp"] for r in rows.values())
        fp = sum(r["fp"] for r in rows.values())
        fn = sum(r["fn"] for r in rows.values())
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        macro = sum(r["F1"] for r in rows.values()) / len(rows)
        print(f"| {conf:.2f} | {precision:.3f} | {recall:.3f} | {f1:.3f} | {macro:.3f} |")


if __name__ == "__main__":
    main()

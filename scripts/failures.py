"""挑漏检/误检案例并画图，供报告失败分析用。"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

from shixi2.evaluate import load_classes, match_dets, remap_gt

GREEN = (80, 200, 80)
BLUE = (220, 160, 60)
RED = (40, 40, 230)
ORANGE = (0, 165, 255)


def draw(image, anns, tps, target, kind: str, label: str, path: Path) -> None:
    for ann in anns:
        x, y, w, h = (int(v) for v in ann["bbox"])
        cv2.rectangle(image, (x, y), (x + w, y + h), GREEN, 1)
    for det in tps:
        x, y, w, h = (int(v) for v in det["bbox"])
        cv2.rectangle(image, (x, y), (x + w, y + h), BLUE, 1)
    color = RED if kind == "FN" else ORANGE
    x, y, w, h = (int(v) for v in target["bbox"])
    cv2.rectangle(image, (x, y), (x + w, y + h), color, 3)
    cv2.putText(image, label, (max(x, 4), max(y - 6, 16)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    cv2.imwrite(str(path), image, [cv2.IMWRITE_JPEG_QUALITY, 88])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pred", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("data/yolo"))
    parser.add_argument("--ann", type=Path, required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--classes", type=Path, default=Path("config/classes.yaml"))
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.5)
    parser.add_argument("--per-class", type=int, default=2)
    parser.add_argument("--max-area-ratio", type=float, default=0.1,
                        help="漏检排除面积超过图像 10%% 的框；0 表示不过滤")
    parser.add_argument("--area-percentile", type=float, default=95,
                        help="漏检排除大于该类 GT 面积该分位的框，避免挑到离谱标注；0 表示不过滤")
    parser.add_argument("--out", type=Path, default=Path("runs/figures/failures"))
    args = parser.parse_args()

    classes = load_classes(args.classes)
    name_by_id = {c["id"]: c["name"] for c in classes}
    ann_path = args.ann / "instances_val_gps_split.json" if args.ann.is_dir() else args.ann
    files = [line.strip() for line in (args.data / f"{args.split}.txt").read_text(encoding="utf-8").splitlines()]
    path_by_name = {Path(f).name: f for f in files}
    gt = remap_gt(json.loads(ann_path.read_text(encoding="utf-8")), classes, files=set(path_by_name))
    preds = [p for p in json.loads(args.pred.read_text(encoding="utf-8"))
             if p["score"] >= args.conf and p["image_id"] in {im["id"] for im in gt["images"]}]
    matched = match_dets(gt, preds, args.iou)
    print(f"conf>={args.conf}: TP {len(matched['tp'])} FP {len(matched['fp'])} FN {len(matched['fn'])}")
    print("漏检按类:", dict(Counter(name_by_id[a["category_id"]] for a in matched["fn"])))
    print("误检按类:", dict(Counter(name_by_id[d["category_id"]] for d in matched["fp"])))

    area_by_image = {im["id"]: im["width"] * im["height"] for im in gt["images"]}
    anns_by_image = defaultdict(list)
    for ann in gt["annotations"]:
        anns_by_image[ann["image_id"]].append(ann)
    tp_by_image = defaultdict(list)
    for det in matched["tp"]:
        tp_by_image[det["image_id"]].append(det)
    name_by_image = {im["id"]: im["file_name"] for im in gt["images"]}

    args.out.mkdir(parents=True, exist_ok=True)
    rows, used = [], Counter()
    fns = matched["fn"]
    if args.max_area_ratio:
        fns = [a for a in fns
               if a["bbox"][2] * a["bbox"][3] <= args.max_area_ratio * area_by_image[a["image_id"]]]
    if args.area_percentile:
        areas_by_class = defaultdict(list)
        for ann in gt["annotations"]:
            areas_by_class[ann["category_id"]].append(ann["bbox"][2] * ann["bbox"][3])
        cap = {cid: float(np.percentile(v, args.area_percentile)) for cid, v in areas_by_class.items()}
        fns = [a for a in fns if a["bbox"][2] * a["bbox"][3] <= cap[a["category_id"]]]
    for kind, items, order in (("FN", fns, lambda a: -a["bbox"][2] * a["bbox"][3]),
                               ("FP", matched["fp"], lambda d: -d["score"])):
        picked = Counter()
        for item in sorted(items, key=order):
            cid = item["category_id"]
            if picked[cid] >= args.per_class:
                continue
            image_id = item["image_id"]
            if used[image_id] >= 2:
                continue
            picked[cid] += 1
            used[image_id] += 1
            name = name_by_image[image_id]
            image = cv2.imread(path_by_name[name])
            if kind == "FN":
                label = f"MISS {name_by_id[cid]}"
            else:
                label = f"FP {name_by_id[cid]} {item['score']:.2f}"
            out = args.out / f"{kind}_{name_by_id[cid]}_{len(rows):02d}.jpg"
            draw(image.copy(), anns_by_image[image_id], tp_by_image[image_id], item, kind, label, out)
            rows.append({"file": out.name, "image": name, "kind": kind, "class": name_by_id[cid],
                         "conf": f"{item.get('score', 1.0):.3f}",
                         "bbox": " ".join(f"{v:.0f}" for v in item["bbox"])})

    with (args.out / "index.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["file", "image", "kind", "class", "conf", "bbox"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} 张图写到 {args.out}")


if __name__ == "__main__":
    main()

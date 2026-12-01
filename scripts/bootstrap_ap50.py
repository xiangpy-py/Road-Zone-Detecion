"""按图 bootstrap AP50 与固定阈值 F1 的置信区间。

匹配是逐图独立的：先算好每张图每个框在 IoU 0.5 下是否命中，重采样时只给图加权做累积，
比每次重跑 COCOeval 快两个数量级。AP50 用 COCO 的 101 点插值。
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from shixi2.evaluate import load_classes, remap_gt

RECALLS = np.linspace(0.0, 1.0, 101)


def match_image(anns: list[dict], dets: list[dict], iou_thr: float = 0.5) -> np.ndarray:
    """返回与该图预测同序的布尔数组（是否命中 GT）。"""
    used = set()
    hit = np.zeros(len(dets), dtype=bool)
    for det in sorted(range(len(dets)), key=lambda j: -dets[j]["score"]):
        best, best_idx = 0.0, -1
        dx, dy, dw, dh = dets[det]["bbox"]
        for j, ann in enumerate(anns):
            if j in used or ann["category_id"] != dets[det]["category_id"]:
                continue
            ax, ay, aw, ah = ann["bbox"]
            x1, y1 = max(dx, ax), max(dy, ay)
            x2, y2 = min(dx + dw, ax + aw), min(dy + dh, ay + ah)
            inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
            union = dw * dh + aw * ah - inter
            iou = inter / union if union > 0 else 0.0
            if iou > best:
                best, best_idx = iou, j
        if best >= iou_thr:
            used.add(best_idx)
            hit[det] = True
    return hit


def ap50_from_curve(tp: np.ndarray, fp: np.ndarray, n_gt: float) -> float:
    if n_gt <= 0 or tp[-1] + fp[-1] <= 0:
        return 0.0
    recall = tp / n_gt
    precision = tp / np.maximum(tp + fp, 1e-9)
    envelope = np.maximum.accumulate(precision[::-1])[::-1]
    idx = np.searchsorted(recall, RECALLS, side="left")
    values = np.where(idx < len(recall), envelope[np.clip(idx, 0, len(recall) - 1)], 0.0)
    return float(values.mean())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pred", type=Path, action="append", required=True)
    parser.add_argument("--data", type=Path, default=Path("data/yolo"))
    parser.add_argument("--ann", type=Path, required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--classes", type=Path, default=Path("config/classes.yaml"))
    parser.add_argument("--n", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--conf-f1", type=float, nargs="*", default=[0.35, 0.5])
    parser.add_argument("--iou", type=float, default=0.5)
    parser.add_argument("--out", type=Path, default=Path("runs/eval/bootstrap.md"))
    args = parser.parse_args()

    classes = load_classes(args.classes)
    ann_path = args.ann / "instances_val_gps_split.json" if args.ann.is_dir() else args.ann
    files = [line.strip() for line in (args.data / f"{args.split}.txt").read_text(encoding="utf-8").splitlines()]
    gt = remap_gt(json.loads(ann_path.read_text(encoding="utf-8")), classes,
                  files={Path(f).name for f in files})
    images = gt["images"]
    image_order = {im["id"]: i for i, im in enumerate(images)}
    anns_by_image = defaultdict(list)
    for ann in gt["annotations"]:
        anns_by_image[ann["image_id"]].append(ann)
    n_gt = np.array([len(anns_by_image.get(im["id"], ())) for im in images], dtype=np.float64)
    n_gt_cls = {}
    for cls in classes:
        n_gt_cls[cls["id"]] = np.array(
            [sum(1 for a in anns_by_image.get(im["id"], ()) if a["category_id"] == cls["id"]) for im in images],
            dtype=np.float64)

    rng = np.random.default_rng(args.seed)
    lines = [f"# bootstrap（{len(images)} 张图，{args.n} 次重采样，IoU {args.iou}）", "",
             "| 方案 | AP50 | 95% CI | " + " | ".join(f"F1@{c:.2f}" for c in args.conf_f1) +
             " | " + " | ".join(f"CI@{c:.2f}" for c in args.conf_f1) + " |",
             "|---|---:|---|" + "---:|" * len(args.conf_f1) + "---|" * len(args.conf_f1)]

    for path in args.pred:
        preds = json.loads(path.read_text(encoding="utf-8"))
        by_image = defaultdict(list)
        for det in preds:
            if det["image_id"] in image_order:
                by_image[det["image_id"]].append(det)
        scores, hits, owner, cls_of = [], [], [], []
        for image in images:
            dets = sorted(by_image.get(image["id"], []), key=lambda d: -d["score"])
            hit = match_image(anns_by_image.get(image["id"], []), dets, args.iou)
            for det, ok in zip(dets, hit):
                scores.append(det["score"])
                hits.append(ok)
                owner.append(image_order[image["id"]])
                cls_of.append(det["category_id"])
        scores = np.array(scores, dtype=np.float64)
        hits = np.array(hits, dtype=np.float64).astype(np.float32)
        owner = np.array(owner, dtype=np.int64)
        order = np.argsort(-scores, kind="stable")
        scores, hits, owner = scores[order], hits[order], owner[order]
        pred_cls = np.array(cls_of, dtype=np.int16)[order]

        # COCO 的 AP 是逐类平均，不是全局合并
        cls_index = {}
        for cls in classes:
            idx = np.where(pred_cls == cls["id"])[0]
            cls_index[cls["id"]] = (idx[np.argsort(-scores[idx], kind="stable")], None)

        ap50s = np.empty(args.n)
        f1s = {c: np.empty(args.n) for c in args.conf_f1}
        for i in range(args.n):
            pick = rng.integers(0, len(images), len(images))
            weight = np.bincount(pick, minlength=len(images)).astype(np.float64)
            ap_c = []
            for cls in classes:
                idx, _ = cls_index[cls["id"]]
                w = weight[owner[idx]]
                tp = np.cumsum(hits[idx] * w)
                fp = np.cumsum((1.0 - hits[idx]) * w)
                ap_c.append(ap50_from_curve(tp, fp, float((weight * n_gt_cls[cls["id"]]).sum())))
            ap50s[i] = float(np.mean(ap_c))
            w = weight[owner]
            total_gt = float((weight * n_gt).sum())
            for conf in args.conf_f1:
                mask = scores >= conf
                tp_c = float((hits[mask] * w[mask]).sum())
                fp_c = float(((1.0 - hits[mask]) * w[mask]).sum())
                fn_c = total_gt - tp_c
                p = tp_c / (tp_c + fp_c) if tp_c + fp_c else 0.0
                r = tp_c / total_gt if total_gt else 0.0
                f1s[conf][i] = 2 * p * r / (p + r) if p + r else 0.0

        ap_c = []
        for cls in classes:
            idx, _ = cls_index[cls["id"]]
            tp = np.cumsum(hits[idx])
            fp = np.cumsum(1.0 - hits[idx])
            ap_c.append(ap50_from_curve(tp, fp, n_gt_cls[cls["id"]].sum()))
        point_ap = float(np.mean(ap_c))
        ci = np.percentile(ap50s, [2.5, 97.5])
        cells = [f"{point_ap:.3f}", f"[{ci[0]:.3f}, {ci[1]:.3f}]"]
        for conf in args.conf_f1:
            tp_c = float(hits[scores >= conf].sum())
            fp_c = float((1.0 - hits[scores >= conf]).sum())
            p = tp_c / (tp_c + fp_c) if tp_c + fp_c else 0.0
            r = tp_c / n_gt.sum() if n_gt.sum() else 0.0
            cells.append(f"{2 * p * r / (p + r) if p + r else 0.0:.3f}")
        for conf in args.conf_f1:
            lo, hi = np.percentile(f1s[conf], [2.5, 97.5])
            cells.append(f"[{lo:.3f}, {hi:.3f}]")
        lines.append(f"| {path.stem} | " + " | ".join(cells) + " |")
        print(lines[-1], flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines), encoding="utf-8")
    print(f"\n写入 {args.out}")


if __name__ == "__main__":
    main()

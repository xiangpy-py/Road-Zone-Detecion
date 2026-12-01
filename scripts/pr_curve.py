"""从缓存预测画 PR 曲线（总体多方案叠加 + 逐类小图）。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from shixi2.evaluate import load_classes, match_dets, remap_gt  # noqa: E402


def curve(gt: dict, preds: list[dict], n_gt: int, confs: list[float]) -> tuple[list[float], list[float]]:
    matched = match_dets(gt, preds)
    tp_scores = np.array([d["score"] for d in matched["tp"]])
    fp_scores = np.array([d["score"] for d in matched["fp"]])
    recalls, precisions = [], []
    for conf in confs:
        tp = int((tp_scores >= conf).sum())
        fp = int((fp_scores >= conf).sum())
        recalls.append(tp / n_gt if n_gt else 0.0)
        precisions.append(tp / (tp + fp) if tp + fp else 1.0)
    return recalls, precisions


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pred", type=Path, action="append", required=True)
    parser.add_argument("--label", action="append", default=[])
    parser.add_argument("--data", type=Path, default=Path("data/yolo"))
    parser.add_argument("--ann", type=Path, required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--classes", type=Path, default=Path("config/classes.yaml"))
    parser.add_argument("--out", type=Path, default=Path("runs/figures/pr"))
    args = parser.parse_args()

    classes = load_classes(args.classes)
    ann_path = args.ann / "instances_val_gps_split.json" if args.ann.is_dir() else args.ann
    files = [line.strip() for line in (args.data / f"{args.split}.txt").read_text(encoding="utf-8").splitlines()]
    gt = remap_gt(json.loads(ann_path.read_text(encoding="utf-8")), classes, files={Path(f).name for f in files})
    confs = [i / 100 for i in range(1, 100)]
    labels = args.label or [p.stem for p in args.pred]
    args.out.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(6, 5))
    for path, label in zip(args.pred, labels):
        preds = json.loads(path.read_text(encoding="utf-8"))
        recalls, precisions = curve(gt, preds, len(gt["annotations"]), confs)
        ax.plot(recalls, precisions, label=label)
    ax.set_xlabel("recall")
    ax.set_ylabel("precision")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.3)
    ax.legend()
    ax.set_title(f"PR (IoU 0.5, {args.split})")
    fig.tight_layout()
    fig.savefig(args.out / "pr_overall.png", dpi=150)
    plt.close(fig)

    for path, label in zip(args.pred, labels):
        preds = json.loads(path.read_text(encoding="utf-8"))
        fig, axes = plt.subplots(3, 3, figsize=(11, 10), sharex=True, sharey=True)
        for cls, ax in zip(classes, axes.ravel()):
            cls_preds = [p for p in preds if p["category_id"] == cls["id"]]
            cls_gt = {"images": gt["images"], "categories": gt["categories"],
                      "annotations": [a for a in gt["annotations"] if a["category_id"] == cls["id"]]}
            recalls, precisions = curve(cls_gt, cls_preds, len(cls_gt["annotations"]), confs)
            ax.plot(recalls, precisions, color="tab:blue")
            ax.set_title(cls["name"], fontsize=10)
            ax.grid(alpha=0.3)
        fig.suptitle(f"{label} PR per class (IoU 0.5)")
        fig.tight_layout()
        fig.savefig(args.out / f"pr_{label}.png", dpi=150)
        plt.close(fig)
    print(f"图写到 {args.out}")


if __name__ == "__main__":
    main()

"""在云端训练一个 YOLO11 检测模型。

数据划分与标签由 shixi2.prepare 生成；这里只负责训练参数和产物路径。
"""

from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics import YOLO


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/yolo/data.yaml"))
    parser.add_argument("--weights", default="yolo11s.pt")
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default="0")
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--cache", default="ram", choices=["ram", "disk", "none"])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--project", type=Path, default=Path("runs"))
    parser.add_argument("--name", required=True)
    parser.add_argument("--tile", type=int, default=0,
                        help="训练切片边长；0 表示整图训练，960 表示按 960 窗口切图")
    parser.add_argument("--tile-overlap", type=float, default=0.2)
    parser.add_argument("--multi-scale", type=float, default=0.0,
                        help="每批随机缩放 imgsz 的比例，0 表示关闭")
    parser.add_argument("--cos-lr", action="store_true")
    parser.add_argument("--mosaic", type=float, default=1.0)
    parser.add_argument("--close-mosaic", type=int, default=10)
    parser.add_argument("--scale", type=float, default=0.5)
    parser.add_argument("--smoke", action="store_true", help="用 data_smoke.yaml 跑 2 个 epoch")
    args = parser.parse_args()

    data = args.data.with_name("data_smoke.yaml") if args.smoke else args.data
    if args.smoke:
        args.epochs, args.batch, args.cache = 2, 8, "none"
        args.name = f"{args.name}_smoke"
        args.project = Path("runs/smoke")
    args.project = Path(args.project).resolve()

    model = YOLO(args.weights)
    train_args = {
        "data": str(data),
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "device": args.device,
        "workers": args.workers,
        "cache": False if args.cache == "none" else args.cache,
        "seed": args.seed,
        "patience": args.patience,
        "project": str(args.project),
        "name": args.name,
        "exist_ok": True,
        "pretrained": True,
        "optimizer": "auto",
        "amp": True,
        "mosaic": args.mosaic,
        "close_mosaic": args.close_mosaic if args.epochs > 20 else 0,
        "scale": args.scale,
        "plots": True,
        "save": True,
        "val": True,
        "verbose": True,
    }
    if args.tile:
        train_args["tile"] = args.tile
        train_args["tile_overlap"] = args.tile_overlap
    if args.multi_scale:
        train_args["multi_scale"] = args.multi_scale
    if args.cos_lr:
        train_args["cos_lr"] = True
    model.train(**train_args)
    best = Path(model.trainer.save_dir) / "weights" / "best.pt"
    print(f"训练完成，权重: {best}")


if __name__ == "__main__":
    main()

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
    parser.add_argument("--smoke", action="store_true", help="用 data_smoke.yaml 跑 2 个 epoch")
    args = parser.parse_args()

    data = args.data.with_name("data_smoke.yaml") if args.smoke else args.data
    if args.smoke:
        args.epochs, args.batch, args.cache = 2, 8, "none"
        args.name = f"{args.name}_smoke"
        args.project = Path("runs/smoke")
    args.project = Path(args.project).resolve()

    model = YOLO(args.weights)
    model.train(
        data=str(data),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        cache=False if args.cache == "none" else args.cache,
        seed=args.seed,
        patience=args.patience,
        project=str(args.project),
        name=args.name,
        exist_ok=True,
        pretrained=True,
        optimizer="auto",
        amp=True,
        close_mosaic=10 if args.epochs > 20 else 0,
        plots=True,
        save=True,
        val=True,
        verbose=True,
    )
    best = Path(model.trainer.save_dir) / "weights" / "best.pt"
    print(f"训练完成，权重: {best}")


if __name__ == "__main__":
    main()

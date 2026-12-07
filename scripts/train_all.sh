#!/usr/bin/env bash
# 云端训练入口：先 smoke 验证数据与显存，再跑 S1/S2 两条完整训练并导出 ONNX。
# 用法：./scripts/train_all.sh smoke | ./scripts/train_all.sh full
set -euo pipefail
cd "$(dirname "$0")/.."

PY=${PYTHON:-/root/miniconda3/bin/python}
ROOT=${ROADWORK_ROOT:-/root/autodl-tmp/roadwork}
MODE=${1:-smoke}
export PYTHONPATH=src

if [[ "$MODE" == "smoke" ]]; then
  "$PY" -m shixi2.train --weights weights/yolo11n.pt --imgsz 640 --name s1 \
    --data data/yolo/data.yaml --smoke
  exit 0
fi

"$PY" -m shixi2.train --weights weights/yolo11n.pt --imgsz 640 --epochs 100 --batch 64 \
  --name s1_11n_640 --data data/yolo/data.yaml
"$PY" -m shixi2.export --weights runs/s1_11n_640/weights/best.pt --imgsz 640 \
  --out models/s1_11n_640.onnx --check-list data/yolo/dev.txt

"$PY" -m shixi2.train --weights weights/yolo11s.pt --imgsz 960 --epochs 100 --batch 16 \
  --name s2_11s_960 --data data/yolo/data.yaml
"$PY" -m shixi2.export --weights runs/s2_11s_960/weights/best.pt --imgsz 960 \
  --out models/s2_11s_960.onnx --check-list data/yolo/dev.txt

# S4: 用 960 原生切片训练，和 S3 的分块推理对齐
"$PY" -m shixi2.train --weights weights/yolo11s.pt --imgsz 960 --epochs 60 --batch 16 \
  --tile 960 --tile-overlap 0.1 --cos-lr --patience 20 \
  --name s4_11s_960_tileft --data data/yolo/data.yaml
"$PY" -m shixi2.export --weights runs/s4_11s_960_tileft/weights/best.pt --imgsz 960 \
  --out models/s4_11s_960_tileft.onnx --check-list data/yolo/dev.txt

"$PY" -m shixi2.evaluate --weights runs/s1_11n_640/weights/best.pt --imgsz 640 \
  --ann "$ROOT/annotations/annotations" --name s1_11n_640
"$PY" -m shixi2.evaluate --weights runs/s2_11s_960/weights/best.pt --imgsz 960 \
  --ann "$ROOT/annotations/annotations" --name s2_11s_960

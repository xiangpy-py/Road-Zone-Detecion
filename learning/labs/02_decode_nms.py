"""实验 02：伪造一份 YOLO 原始输出，验证 decode 与按类 NMS。

运行：
    .venv/bin/python learning/labs/02_decode_nms.py

YOLO 导出的 ONNX 输出形状是 (1, 4+nc, anchors)，前四行是 cx,cy,w,h（输入坐标系，
单位是像素），后面每一行是一个类别的分数。这里直接手写张量，不跑模型。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from shixi2.engine import decode, nms  # noqa: E402

NUM_CLASSES = 3


def make_raw(items: list[tuple[float, float, float, float, float, int]]) -> np.ndarray:
    """items 是 (cx, cy, w, h, score, cls)，返回 (1, 4+nc, N) 的 float32 张量。"""
    raw = np.zeros((1, 4 + NUM_CLASSES, len(items)), dtype=np.float32)
    for index, (cx, cy, w, h, score, cls) in enumerate(items):
        raw[0, :4, index] = (cx, cy, w, h)
        raw[0, 4 + cls, index] = score
    return raw


def describe(boxes: np.ndarray, scores: np.ndarray, classes: np.ndarray) -> list[str]:
    rows = []
    for (x1, y1, x2, y2), score, cls in zip(boxes, scores, classes):
        rows.append(f"cls={int(cls)} score={score:.2f} box=({x1:.0f},{y1:.0f},{x2:.0f},{y2:.0f})")
    return rows


def main() -> None:
    # A/B：同类、IOU 约 0.72，阈值 0.7 时 B 会被压掉。
    # C：与 A 完全重合，但类别不同，必须保留。
    # D/G：同类、IOU 约 0.60，阈值 0.7 保留两个，阈值 0.5 只剩一个。
    # E：score=0.05，conf=0.1 解码时就过滤掉。
    items = [
        (100, 100, 60, 60, 0.90, 0),
        (105, 105, 60, 60, 0.80, 0),
        (105, 105, 60, 60, 0.85, 1),
        (300, 300, 100, 100, 0.50, 0),
        (325, 300, 100, 100, 0.45, 0),
        (500, 500, 40, 40, 0.30, 2),
        (700, 700, 40, 40, 0.05, 0),
    ]
    raw = make_raw(items)
    print(f"原始张量 shape={raw.shape}  (1, 4+{NUM_CLASSES}, {len(items)})")

    boxes, scores, classes = decode(raw, conf=0.1)
    print(f"\nconf=0.1 解码后 {len(boxes)} 个框：")
    for row in describe(boxes, scores, classes):
        print("  " + row)

    assert len(boxes) == 6, "score=0.05 的框应在解码阶段被过滤"
    assert np.allclose(sorted(scores), [0.3, 0.45, 0.5, 0.8, 0.85, 0.9], atol=1e-6)

    def run_nms(iou_thr: float, max_det: int = 300) -> list[str]:
        keep = nms(
            boxes.astype(np.float32),
            scores.astype(np.float32),
            classes.astype(np.int32),
            iou_thr,
            max_det,
        )
        return [f"score={scores[i]:.2f} cls={int(classes[i])}" for i in keep]

    kept_07 = run_nms(0.7)
    kept_05 = run_nms(0.5)
    kept_top2 = run_nms(0.7, max_det=2)

    print(f"\nNMS IoU=0.7 保留 {len(kept_07)} 个：")
    for row in kept_07:
        print("  " + row)
    print(f"\nNMS IoU=0.5 保留 {len(kept_05)} 个：")
    for row in kept_05:
        print("  " + row)
    print(f"\nNMS IoU=0.7 但 max_det=2 保留 {len(kept_top2)} 个：")
    for row in kept_top2:
        print("  " + row)

    assert len(kept_07) == 5, "0.72 的同类框应被压掉，0.60 的应保留"
    assert len(kept_05) == 4, "阈值降到 0.5 后，0.60 的同类框也会被压掉"
    assert len(kept_top2) == 2, "max_det 限制保留数量"

    # 同坐标不同类：C 一定保留，证明 NMS 是类别内抑制。
    assert any("cls=1" in row and "0.85" in row for row in kept_05), "不同类别不能被抑制"

    print("\nPASS 02：decode 阈值、类别内 NMS、IoU 与 max_det 都符合预期")


if __name__ == "__main__":
    main()

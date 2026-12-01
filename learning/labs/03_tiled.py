"""实验 03：用假 ONNX session 验证分块推理的坐标还原和跨块去重。

运行：
    .venv/bin/python learning/labs/03_tiled.py

思路：造一张黑色图，上面画白色小方块；假 session 不做卷积，只用
threshold + connectedComponents 找白块，按 YOLO 的 (1,4+1,N) 格式返回。
这样不用模型也能走完 engine.predict_tiled 的整条路径。
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from shixi2.engine import Detector  # noqa: E402

MIN_AREA = 10  # 白块最小面积；小方块在整图缩放后会小于它


class FakeSession:
    """假的 onnxruntime.InferenceSession，只实现 run()。"""

    def __init__(self) -> None:
        self.calls = 0

    def run(self, _inputs, feed):
        tensor = next(iter(feed.values()))
        self.calls += 1
        mask = (tensor[0].max(axis=0) > 0.5).astype(np.uint8)
        count, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        boxes = []
        for index in range(1, count):
            x, y, w, h, area = stats[index]
            if area < MIN_AREA:
                continue
            # 输入坐标系的 cx, cy, w, h；只有一个类别，score 固定 0.9。
            boxes.append((x + w / 2, y + h / 2, w, h, 0.9, 0))

        # 至少补到 12 个 anchor。原因见 engine.decode：当输出列数恰好为 6 时，
        # 它会把 (4+nc, 6) 误判成“已做 NMS 的 (N, 6)”格式。真模型有几千个 anchor，
        # 不会撞上；假 session 的 anchor 很少，必须主动避开这个巧合。
        raw = np.zeros((1, 5, max(len(boxes), 12)), dtype=np.float32)
        for index, (cx, cy, w, h, score, cls) in enumerate(boxes):
            raw[0, :4, index] = (cx, cy, w, h)
            raw[0, 4, index] = score
        return [raw]


def make_detector() -> Detector:
    detector = object.__new__(Detector)  # 跳过 __init__，不加载真模型
    detector.imgsz = 640
    detector.conf = 0.1
    detector.nms_iou = 0.5
    detector.max_det = 300
    detector.session = FakeSession()
    detector.input_name = "images"
    return detector


def make_image() -> tuple[np.ndarray, list[tuple[int, int, int]]]:
    """返回图像和期望目标 (cx, cy, 边长)。"""
    width, height = 1920, 1080
    image = np.zeros((height, width, 3), dtype=np.uint8)
    squares = [
        (100, 100, 40),
        (600, 100, 40),    # 跨 tile x=0 / x=320
        (610, 290, 40),    # 跨块
        (900, 500, 40),    # 跨块
        (1300, 700, 40),   # 跨块
        (1800, 900, 40),
    ]
    for cx, cy, size in squares:
        cv2.rectangle(image, (cx - size // 2, cy - size // 2),
                      (cx + size // 2, cy + size // 2), (255, 255, 255), -1)

    # 一个小目标：整图缩到 640 后约 1.3 px，分块在原始像素上是 4x4。
    small = (1520, 200, 4)
    cv2.rectangle(image, (small[0] - small[2] // 2, small[1] - small[2] // 2),
                  (small[0] + small[2] // 2, small[1] + small[2] // 2), (255, 255, 255), -1)
    return image, squares + [small]


def centers(dets) -> list[tuple[float, float]]:
    return [((d.x1 + d.x2) / 2, (d.y1 + d.y2) / 2) for d in dets]


def main() -> None:
    image, expected = make_image()
    detector = make_detector()

    height, width = image.shape[:2]
    tile, overlap = 640, 0.5
    stride = max(1, int(tile * (1 - overlap)))
    xs = list(range(0, max(width - tile, 0) + 1, stride))
    ys = list(range(0, max(height - tile, 0) + 1, stride))
    if xs[-1] != max(width - tile, 0):
        xs.append(max(width - tile, 0))
    if ys[-1] != max(height - tile, 0):
        ys.append(max(height - tile, 0))
    print(f"图像 {width}x{height}，tile={tile}，overlap={overlap}，stride={stride}")
    print(f"xs={xs}")
    print(f"ys={ys}  共 {len(xs) * len(ys)} 块")

    tiled = detector.predict_tiled(image, tile, overlap, full_pass=False, conf=0.1)
    print(f"\n分块推理返回 {len(tiled)} 个框，假 session 被调用 {detector.session.calls} 次")
    assert detector.session.calls == len(xs) * len(ys), "每块应推理一次"
    assert len(tiled) == len(expected), (
        f"去重后应有 {len(expected)} 个目标，实际 {len(tiled)}；"
        "检查跨块重复框是否被 NMS 合并"
    )

    got = centers(tiled)
    for cx, cy, size in expected:
        distance = min(((gx - cx) ** 2 + (gy - cy) ** 2) ** 0.5 for gx, gy in got)
        print(f"  期望中心 ({cx:>4},{cy:>4}) 边长 {size:>2} -> 最近检测中心偏差 {distance:.2f}px")
        assert distance <= 2.0, "分块坐标还原偏差超过 2px"

    full = detector.predict(image, conf=0.1)
    small_found_tiled = any(abs(gx - expected[-1][0]) <= 2 and abs(gy - expected[-1][1]) <= 2
                            for gx, gy in centers(tiled))
    small_found_full = any(abs((d.x1 + d.x2) / 2 - expected[-1][0]) <= 2
                           and abs((d.y1 + d.y2) / 2 - expected[-1][1]) <= 2
                           for d in full)
    print(f"\n整图缩放推理返回 {len(full)} 个框（小目标 4x4 是否找到：{small_found_full}）")
    print(f"分块推理小目标是否找到：{small_found_tiled}")
    assert small_found_tiled and not small_found_full, "小目标应只在分块推理中出现"

    print("\nPASS 03：分块网格、坐标还原、跨块 NMS、小目标收益都符合预期")
    print("说明：假 session 只是替身，换成真 ONNX 后流程完全一样")


if __name__ == "__main__":
    main()

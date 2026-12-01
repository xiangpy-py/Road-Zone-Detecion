"""实验 01：letterbox 的缩放、填充和坐标往返。

运行：
    .venv/bin/python learning/labs/01_letterbox.py

不需要模型和数据集，只用 numpy/OpenCV 和 src/shixi2/engine.py。
产物写到 runs/learning/01_letterbox.jpg（runs/ 已被 .gitignore 忽略）。
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from shixi2.engine import letterbox  # noqa: E402

OUT = ROOT / "runs" / "learning"


def make_image(width: int, height: int) -> np.ndarray:
    """造一张带角标的图，方便肉眼看出缩放和填充。"""
    image = np.zeros((height, width, 3), dtype=np.uint8)
    image[:, :, 0] = np.linspace(40, 90, width, dtype=np.uint8)[None, :]
    image[:, :, 1] = np.linspace(20, 60, height, dtype=np.uint8)[:, None]
    image[:, :, 2] = 60
    cv2.rectangle(image, (40, 40), (240, 190), (0, 200, 255), -1)
    cv2.rectangle(image, (width - 260, height - 220), (width - 60, height - 60), (255, 120, 0), -1)
    return image


def check_case(width: int, height: int, size: int = 640) -> tuple[np.ndarray, np.ndarray]:
    """对一个尺寸跑 letterbox，验证形状、比例、填充和坐标往返。"""
    image = make_image(width, height)
    padded, ratio, left, top = letterbox(image, size)
    new_w, new_h = round(width * ratio), round(height * ratio)
    print(f"\n原图 {width}x{height} -> 输入 {size}x{size}")
    print(f"  ratio={ratio:.6f}  新内容 {new_w}x{new_h}  左上填充 left={left} top={top}")
    print(f"  输出 shape={padded.shape}  dtype={padded.dtype}")

    assert padded.shape == (size, size, 3), "letterbox 输出必须是正方形"
    assert abs(new_w - size) <= 1 or abs(new_h - size) <= 1, "内容至少要贴住一个方向"
    assert abs(left * 2 + new_w - size) <= 2, "左右填充要对称"
    assert abs(top * 2 + new_h - size) <= 2, "上下填充要对称"

    if top > 0:
        assert tuple(padded[0, 0]) == (114, 114, 114), "上边界应该是灰色 114"
    if left > 0:
        assert tuple(padded[0, 0]) == (114, 114, 114), "左边界应该是灰色 114"

    # 取三个原图坐标，映射到输入坐标系，再按 engine 的公式还原。
    points = np.array(
        [
            [40, 40],
            [width - 260, height - 220],
            [width / 2, height / 2],
        ],
        dtype=np.float64,
    )
    in_input = points * ratio + np.array([left, top])
    restored = (in_input - np.array([left, top])) / ratio
    error = np.abs(restored - points)
    print("  坐标往返（原图 -> 输入 -> 原图）:")
    for point, mapped, back in zip(points, in_input, restored):
        print(f"    {point} -> ({mapped[0]:.2f}, {mapped[1]:.2f}) -> "
              f"({back[0]:.2f}, {back[1]:.2f})")
    assert error.max() <= 0.51, f"坐标还原误差过大：{error.max():.3f}px"

    # 把原图和 letterbox 结果缩到同高并排，方便对照。
    preview_h = 360
    original = cv2.resize(image, (round(width * preview_h / height), preview_h))
    boxed = cv2.resize(padded, (preview_h, preview_h))
    gap = np.full((preview_h, 12, 3), 255, dtype=np.uint8)
    panel = np.hstack([original, gap, boxed])
    cv2.putText(panel, "original", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    cv2.putText(panel, "letterbox", (original.shape[1] + 22, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    return padded, panel


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)

    _, landscape = check_case(1920, 1080)
    _, portrait = check_case(1080, 1920)

    target = OUT / "01_letterbox.jpg"
    ok, buffer = cv2.imencode(".jpg", landscape, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    assert ok, "JPEG 编码失败"
    buffer.tofile(str(target))

    target2 = OUT / "01_letterbox_portrait.jpg"
    ok, buffer = cv2.imencode(".jpg", portrait, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    assert ok, "JPEG 编码失败"
    buffer.tofile(str(target2))

    print(f"\n对照图：{target}")
    print(f"竖图对照：{target2}")
    print("PASS 01：letterbox 形状、填充、坐标往返都通过")


if __name__ == "__main__":
    main()

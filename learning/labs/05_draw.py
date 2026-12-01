"""实验 05：中文标签绘制与带框视频编码。

运行：
    .venv/bin/python learning/labs/05_draw.py

用 drawing.draw_detections 在合成图上画中文类别和置信度，再用 VideoSink
编码一小段 H.264 视频（有 ffmpeg 时）。产物在 runs/learning/。
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from shixi2.drawing import (  # noqa: E402
    COLORS,
    VideoSink,
    draw_detections,
    ffmpeg_available,
    find_cjk_font,
)

OUT = ROOT / "runs" / "learning"


def load_classes() -> dict[int, dict]:
    raw = yaml.safe_load((ROOT / "config" / "classes.yaml").read_text(encoding="utf-8"))
    classes = {}
    for item in raw["classes"]:
        classes[item["id"]] = {
            **item,
            "color": COLORS[item["id"] % len(COLORS)],
        }
    return classes


def make_still(classes: dict[int, dict]) -> Path:
    width, height = 1280, 720
    image = np.zeros((height, width, 3), dtype=np.uint8)
    image[:, :, 0] = np.linspace(30, 70, width, dtype=np.uint8)[None, :]
    image[:, :, 1] = np.linspace(20, 50, height, dtype=np.uint8)[:, None]
    image[:, :, 2] = 45

    dets = [
        {"cls": 0, "conf": 0.91, "box": [90, 120, 310, 420]},
        {"cls": 1, "conf": 0.78, "box": [400, 180, 560, 400]},
        {"cls": 5, "conf": 0.63, "box": [700, 140, 860, 380]},
        {"cls": 8, "conf": 0.42, "box": [940, 260, 1180, 420]},
    ]
    drawn = draw_detections(image, dets, classes)
    target = OUT / "05_draw.jpg"
    ok, buffer = cv2.imencode(".jpg", drawn, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    assert ok
    buffer.tofile(str(target))
    print(f"静态标注图：{target}")
    return target


def make_video(classes: dict[int, dict]) -> Path:
    width, height, fps, frames = 320, 180, 12, 24
    target = OUT / "05_draw.mp4"
    sink = VideoSink(target, width, height, fps)
    try:
        for index in range(frames):
            frame = np.full((height, width, 3), 35, dtype=np.uint8)
            x = 20 + index * 9
            dets = [{"cls": 0, "conf": 0.9, "box": [x, 60, x + 50, 120]}]
            sink.write(draw_detections(frame, dets, classes))
    finally:
        sink.close()

    assert target.is_file() and target.stat().st_size > 1000, "视频文件没有正常写出"
    print(f"带框视频：{target}（{sink.frames} 帧，{target.stat().st_size / 1024:.1f} KB）")

    probe = shutil.which("ffprobe")
    if probe:
        result = subprocess.run(
            [probe, "-v", "error", "-show_entries", "format=duration",
             "-of", "default=nw=1:nk=1", str(target)],
            capture_output=True, text=True, timeout=15,
        )
        print(f"ffprobe 时长：{result.stdout.strip() or result.stderr.strip()} 秒")
    return target


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    classes = load_classes()
    print(f"中文字体：{find_cjk_font() or '未找到，标签会退回默认字体'}")
    print(f"ffmpeg 可用：{ffmpeg_available()}")

    make_still(classes)
    make_video(classes)

    print("\nPASS 05：中文标签绘制和视频编码都成功")
    print("提示：字体缺失时框仍会画，只是中文可能变方框；先看 find_cjk_font() 的返回值")


if __name__ == "__main__":
    main()

"""导出绘制：Pillow 画中文标签，ffmpeg 编码带框视频。"""

from __future__ import annotations

import functools
import os
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONT_CANDIDATES = [
    "/usr/share/fonts/google-noto-sans-cjk-vf-fonts/NotoSansCJK-VF.ttc",
    "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
    "/usr/share/fonts/wqy-microhei-fonts/wqy-microhei.ttc",
    "/usr/share/fonts/wqy-zenhei/wqy-zenhei.ttc",
    "/System/Library/Fonts/PingFang.ttc",
    "C:/Windows/Fonts/msyh.ttc",
    "C:/Windows/Fonts/simhei.ttf",
    "C:/Windows/Fonts/simsun.ttc",
]

COLORS = ["#2f6fed", "#0e9384", "#c4320a", "#7a5af8", "#dc6803",
          "#0b9ed9", "#a15c00", "#d6336c", "#475467"]


@functools.lru_cache(maxsize=1)
def find_cjk_font() -> str | None:
    windir = os.environ.get("WINDIR")
    if windir:
        for name in ("msyh.ttc", "simhei.ttf", "simsun.ttc"):
            candidate = Path(windir) / "Fonts" / name
            if candidate.is_file():
                return str(candidate)
    for candidate in FONT_CANDIDATES:
        if Path(candidate).is_file():
            return candidate
    return None


def ffmpeg_available() -> bool:
    return shutil.which("ffmpeg") is not None


@functools.lru_cache(maxsize=16)
def _font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    path = find_cjk_font()
    if path:
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            pass
    return ImageFont.load_default()


def _hex_to_rgb(value: str) -> tuple[int, int, int]:
    value = value.lstrip("#")
    return (int(value[0:2], 16), int(value[2:4], 16), int(value[4:6], 16))


def draw_detections(image: np.ndarray, dets: list[dict], classes: dict[int, dict],
                    show_labels: bool = True) -> np.ndarray:
    """在原图副本上画框和中文标签，输入输出都是 BGR。"""
    height, width = image.shape[:2]
    canvas = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(canvas)
    short = min(width, height)
    line_width = max(2, round(short * 0.0035))
    font_size = max(13, round(short * 0.019))
    font = _font(font_size)
    pad = max(3, font_size // 5)

    for det in dets:
        index = int(det["cls"])
        info = classes.get(index) or {"name_zh": str(index), "color": COLORS[index % len(COLORS)]}
        color = _hex_to_rgb(info.get("color") or COLORS[index % len(COLORS)])
        x1, y1, x2, y2 = (float(v) for v in det["box"])
        draw.rectangle([x1, y1, x2, y2], outline=color, width=line_width)
        if not show_labels:
            continue
        label = f'{info.get("name_zh", index)} {float(det["conf"]):.2f}'
        left, top, right, bottom = draw.textbbox((0, 0), label, font=font)
        text_w, text_h = right - left, bottom - top
        box_w, box_h = text_w + pad * 2, text_h + pad * 2
        lx = min(max(x1, 0.0), max(width - box_w, 0.0))
        ly = y1 - box_h
        if ly < 0:
            ly = min(y1, max(height - box_h, 0.0))
        draw.rectangle([lx, ly, lx + box_w, ly + box_h], fill=color)
        draw.text((lx + pad - left, ly + pad - top), label, fill=(255, 255, 255), font=font)

    return cv2.cvtColor(np.asarray(canvas), cv2.COLOR_RGB2BGR)


def _has_audio(path: Path) -> bool:
    probe = shutil.which("ffprobe")
    if not probe:
        return False
    try:
        proc = subprocess.run(
            [probe, "-v", "error", "-select_streams", "a", "-show_entries", "stream=index",
             "-of", "csv=p=0", str(path)],
            capture_output=True, text=True, timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return bool(proc.stdout.strip())


class VideoSink:
    """优先用 ffmpeg 编 H.264（顺带复制源音频），没有 ffmpeg 时退回 cv2.VideoWriter。"""

    def __init__(self, path: Path, width: int, height: int, fps: float,
                 audio_source: Path | None = None) -> None:
        self.path = path
        self.frames = 0
        self._proc: subprocess.Popen | None = None
        self._writer: cv2.VideoWriter | None = None
        fps = fps if fps and fps > 0 else 25.0
        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg:
            command = [ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo",
                       "-pix_fmt", "bgr24", "-s", f"{width}x{height}", "-r", f"{fps}", "-i", "-"]
            if audio_source is not None and _has_audio(audio_source):
                command += ["-i", str(audio_source), "-map", "0:v:0", "-map", "1:a:0?",
                            "-c:a", "copy", "-shortest"]
            command += ["-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
                        "-pix_fmt", "yuv420p", str(path)]
            self._proc = subprocess.Popen(command, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        else:
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            self._writer = cv2.VideoWriter(str(path), fourcc, fps, (width, height))
            if not self._writer.isOpened():
                self._writer = None
                raise RuntimeError("ffmpeg 不可用，且 OpenCV 无法创建视频文件")

    def write(self, frame: np.ndarray) -> None:
        if self._proc is not None:
            assert self._proc.stdin is not None
            self._proc.stdin.write(np.ascontiguousarray(frame, dtype=np.uint8).tobytes())
        else:
            assert self._writer is not None
            self._writer.write(frame)
        self.frames += 1

    def close(self) -> None:
        if self._proc is not None:
            assert self._proc.stdin is not None
            try:
                self._proc.stdin.close()
            except OSError:
                pass
            stderr = self._proc.stderr.read() if self._proc.stderr else b""
            code = self._proc.wait()
            self._proc = None
            if code != 0:
                raise RuntimeError("ffmpeg 编码失败：" + stderr.decode("utf-8", "ignore").strip()[:400])
        if self._writer is not None:
            self._writer.release()
            self._writer = None

    def abort(self) -> None:
        if self._proc is not None:
            self._proc.kill()
            if self._proc.stderr:
                self._proc.stderr.close()
            self._proc = None
        if self._writer is not None:
            self._writer.release()
            self._writer = None

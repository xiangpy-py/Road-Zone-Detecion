"""终端接口：不启动图形界面也能检测图片、视频和导出结果。

示例：
    shixi2 list
    shixi2 image --scheme s2_960 --out runs/cli/images runs/ui/smoke_images
    shixi2 image --scheme s1_640 --conf 0.5 --classes 0,3 --csv runs/cli/dets.csv a.jpg b.jpg
    shixi2 video --scheme s3_tiled --step 5 --out runs/cli/out.mp4 input.mp4
    shixi2 worker

检测逻辑与桌面 worker 共用 engine.Detector、config 加载和 drawing 绘制，
默认阈值同样取自 config/frozen.yaml。
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import cv2

from .config import (
    ConfigError,
    load_app_defaults,
    load_classes,
    load_schemes,
)
from .drawing import VideoSink, draw_detections
from .engine import Detector
from .worker import DETECT_FLOOR, filter_dets, infer_image, read_image, sort_dets

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
CSV_HEADER = ["文件", "类别ID", "类别", "置信度", "x1", "y1", "x2", "y2", "耗时ms"]


class CliError(Exception):
    """可预期的使用错误，打印后以非零码退出。"""


def log(message: str) -> None:
    print(f"[cli] {message}", file=sys.stderr, flush=True)


def emit(args: argparse.Namespace, message: str = "") -> None:
    """人类可读输出走 stdout；--json 时改走 stderr，保证 stdout 只有 JSON。"""
    print(message, file=sys.stderr if getattr(args, "json", False) else sys.stdout)


def is_root(path: Path) -> bool:
    return (path / "pyproject.toml").is_file() and (path / "src/shixi2/worker.py").is_file()


def find_root(explicit: str | None) -> Path:
    if explicit:
        root = Path(explicit).expanduser().resolve()
        if not is_root(root):
            raise CliError(f"{root} 不是仓库根目录（需要 pyproject.toml 与 src/shixi2/worker.py）")
        return root

    env = os.environ.get("SHIXI2_ROOT")
    starts = [Path(env).expanduser()] if env else [Path.cwd(), Path(__file__).resolve().parent]
    for start in starts:
        for directory in [start, *start.parents]:
            if is_root(directory):
                return directory
    raise CliError("找不到仓库根目录，请在仓库内执行或设置 SHIXI2_ROOT")


@dataclass
class Session:
    root: Path
    classes: list[dict]
    class_map: dict[int, dict]
    schemes: dict[str, dict]


def load_session(root: Path) -> Session:
    config_dir = root / "config"
    classes = load_classes(config_dir / "classes.yaml")
    defaults = load_app_defaults(config_dir / "frozen.yaml", log)
    schemes = load_schemes(config_dir / "schemes.yaml", defaults, root)
    return Session(root, classes, {item["id"]: item for item in classes}, schemes)


def pick_scheme(session: Session, key: str) -> dict:
    scheme = session.schemes.get(key)
    if scheme is None:
        names = "、".join(session.schemes)
        raise CliError(f"未知方案 {key}，可用方案：{names}")
    if not scheme["available"]:
        raise CliError(scheme["reason"] or f"方案 {key} 的模型不可用")
    return scheme


def make_detector(scheme: dict) -> Detector:
    log(f"加载模型 {scheme['model']} (imgsz={scheme['imgsz']})")
    return Detector(scheme["model_abs"], scheme["imgsz"], conf=scheme["conf"],
                    nms_iou=scheme["nms_iou"], max_det=scheme["max_det"])


def parse_classes(spec: str, session: Session) -> set[int] | None:
    if not spec or spec.strip().lower() == "all":
        return None
    lookup: dict[str, int] = {}
    for item in session.classes:
        lookup[str(item["id"])] = item["id"]
        lookup[item["name"].lower()] = item["id"]
        lookup[item["name_zh"].lower()] = item["id"]
    allowed: set[int] = set()
    for token in spec.split(","):
        key = token.strip()
        if not key:
            continue
        if key.lower() not in lookup:
            raise CliError(f"未知类别：{key}")
        allowed.add(lookup[key.lower()])
    return allowed or None


def expand_images(paths: list[str]) -> list[Path]:
    files: list[Path] = []
    seen: set[Path] = set()

    def add(path: Path) -> None:
        resolved = path.resolve()
        if resolved not in seen and resolved.suffix.lower() in IMAGE_EXTS:
            seen.add(resolved)
            files.append(resolved)

    for raw in paths:
        path = Path(raw).expanduser()
        if path.is_dir():
            for child in sorted(path.rglob("*")):
                if child.is_file():
                    add(child)
        elif path.is_file():
            add(path)
        else:
            for match in sorted(glob.glob(raw)):
                candidate = Path(match)
                if candidate.is_file():
                    add(candidate)
    return files


def csv_row(file: str, det: dict, ms: float, class_map: dict[int, dict]) -> list[str]:
    name = class_map.get(det["cls"], {}).get("name_zh", str(det["cls"]))
    return [file, str(det["cls"]), str(name), f'{float(det["conf"]):.4f}',
            *[str(round(float(v))) for v in det["box"]], f"{ms:.1f}"]


def write_csv(path: Path, rows: list[list[str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(CSV_HEADER)
        writer.writerows(rows)


def describe(session: Session, scheme: dict, conf: float, classes: set[int] | None) -> str:
    mode = f"分块 {scheme['tile']}px" if scheme["tile"] else f"整图 {scheme['imgsz']}px"
    chosen = "全部" if classes is None else ",".join(str(v) for v in sorted(classes))
    arch = scheme.get("arch") or "未知架构"
    return (f"方案 {scheme['label']} ({scheme['key']}) · {arch} · {mode} · "
            f"conf≥{conf:.2f} · 类别 {chosen}")


def cmd_list(args: argparse.Namespace, session: Session) -> int:
    print(f"类别 {len(session.classes)}：")
    for item in session.classes:
        print(f"  {item['id']:>2}  {item['name_zh']:<10} {item['name']}")
    print(f"\n方案 {len(session.schemes)}：")
    for scheme in session.schemes.values():
        mode = f"分块 {scheme['tile']}px" if scheme["tile"] else "整图"
        state = "可用" if scheme["available"] else (scheme["reason"] or "不可用")
        arch = scheme.get("arch") or "未知"
        print(f"  {scheme['key']:<15} {scheme['label']:<12} {arch:<8} {mode:<10} "
              f"imgsz={scheme['imgsz']:<4} conf={scheme['conf']:.2f}  {state}")
    return 0


def cmd_image(args: argparse.Namespace, session: Session) -> int:
    scheme = pick_scheme(session, args.scheme)
    conf = scheme["conf"] if args.conf is None else args.conf
    classes = parse_classes(args.classes, session)
    files = expand_images(args.paths)
    if not files:
        raise CliError("没有找到可检测的图片")

    if args.max_det is not None:
        scheme = {**scheme, "max_det": int(args.max_det)}
    detector = make_detector(scheme)
    out_dir = Path(args.out).expanduser() if args.out else None
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)

    emit(args, describe(session, scheme, conf, classes))
    records: list[dict] = []
    rows: list[list[str]] = []
    failed = 0
    total_ms = 0.0
    total_dets = 0
    started = time.perf_counter()

    for path in files:
        image = read_image(str(path))
        if image is None:
            failed += 1
            log(f"跳过无法读取的图片：{path}")
            records.append({"file": str(path), "error": "无法读取图片"})
            continue
        height, width = image.shape[:2]
        begin = time.perf_counter()
        dets = infer_image(detector, scheme, image)
        elapsed = (time.perf_counter() - begin) * 1000
        kept = filter_dets(sort_dets([det.as_dict() for det in dets]), conf, classes)
        total_ms += elapsed
        total_dets += len(kept)
        records.append({"file": str(path), "w": width, "h": height,
                        "ms": round(elapsed, 1),
                        "mode": "tiled" if scheme["tile"] else "single",
                        "dets": kept})
        for det in kept:
            rows.append(csv_row(str(path), det, elapsed, session.class_map))
        if out_dir:
            target = out_dir / f"{path.stem}.jpg"
            drawn = draw_detections(image, kept, session.class_map)
            ok, buffer = cv2.imencode(".jpg", drawn, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
            if not ok:
                raise CliError(f"图片编码失败：{path}")
            buffer.tofile(str(target))
        if not args.quiet:
            emit(args, f"  {path.name}  {width}x{height}  {len(kept)} 个目标  {elapsed:.1f} ms")

    if not args.quiet:
        count = len(files) - failed
        average = total_ms / count if count else 0.0
        emit(args, f"合计 {count} 张，{total_dets} 个目标，平均 {average:.1f} ms，"
                  f"总耗时 {(time.perf_counter() - started):.1f} s")
    if failed:
        log(f"{failed} 张图片读取失败")
    if args.csv:
        write_csv(Path(args.csv).expanduser(), rows)
        log(f"CSV 已写入 {Path(args.csv).expanduser()}")
    if out_dir:
        log(f"标注图片已写入 {out_dir}")

    if args.json:
        print(json.dumps({"scheme": scheme["key"], "conf": conf,
                          "classes": None if classes is None else sorted(classes),
                          "images": records}, ensure_ascii=False))
    return 1 if failed else 0


def cmd_video(args: argparse.Namespace, session: Session) -> int:
    scheme = pick_scheme(session, args.scheme)
    conf = scheme["conf"] if args.conf is None else args.conf
    classes = parse_classes(args.classes, session)
    path = Path(args.path).expanduser().resolve()
    if not path.is_file():
        raise CliError(f"视频不存在：{path}")
    step = max(1, int(args.step))
    if args.max_det is not None:
        scheme = {**scheme, "max_det": int(args.max_det)}

    detector = make_detector(scheme)
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise CliError(f"无法打开视频：{path}")
    fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if width <= 0 or height <= 0:
        capture.release()
        raise CliError(f"无法读取视频尺寸：{path}")

    out = Path(args.out).expanduser().resolve() if args.out else None
    sink = VideoSink(out, width, height, fps, audio_source=path) if out else None
    emit(args, describe(session, scheme, conf, classes))
    frames: list[dict] = []
    rows: list[list[str]] = []
    current: list[dict] = []
    index = 0
    report_every = max(1, (total or 300) // 50)
    started = time.perf_counter()

    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if index % step == 0:
                begin = time.perf_counter()
                dets = infer_image(detector, scheme, frame)
                elapsed = (time.perf_counter() - begin) * 1000
                current = filter_dets(sort_dets([det.as_dict() for det in dets]), conf, classes)
                frames.append({"frame": index, "t": round(index / fps, 3),
                               "ms": round(elapsed, 1), "dets": current})
                for det in current:
                    rows.append(csv_row(f"{path}#frame={index}", det, elapsed, session.class_map))
            if sink is not None:
                sink.write(draw_detections(frame, current, session.class_map) if current else frame)
            index += 1
            if index % report_every == 0:
                print(f"\r检测视频 {index}/{total or '?'}", end="", file=sys.stderr, flush=True)
    except Exception:
        if sink is not None:
            sink.abort()
            out.unlink(missing_ok=True)
        raise
    finally:
        capture.release()

    print(file=sys.stderr)
    if sink is not None:
        sink.close()
        if sink.frames == 0:
            raise CliError("视频没有可导出的帧")
        log(f"带框视频已写入 {out}（{sink.frames} 帧）")
    if args.csv:
        write_csv(Path(args.csv).expanduser(), rows)
        log(f"CSV 已写入 {Path(args.csv).expanduser()}")
    emit(args, f"视频 {path.name}  {width}x{height} @ {fps:.2f} fps  "
              f"{total or index} 帧，抽样 {len(frames)} 帧，"
              f"耗时 {(time.perf_counter() - started):.1f} s")

    if args.json:
        print(json.dumps({"scheme": scheme["key"], "conf": conf,
                          "classes": None if classes is None else sorted(classes),
                          "path": str(path),
                          "video": {"fps": round(float(fps), 3), "width": width,
                                    "height": height, "frames": index, "step": step},
                          "frames": frames,
                          "out": str(out) if out else None}, ensure_ascii=False))
    return 0


def cmd_worker(args: argparse.Namespace, root: Path) -> int:
    from . import worker
    sys.argv = [sys.argv[0], "--config", str(root / "config/schemes.yaml"),
                "--root", str(root)]
    worker.main()
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="shixi2", description="道路施工路障检测：终端接口（不启动图形界面）")
    parser.add_argument("--root", default=None,
                        help="仓库根目录，默认向上查找 pyproject.toml 与 src/shixi2/worker.py")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("list", help="列出类别与检测方案")

    image = sub.add_parser("image", help="检测图片")
    image.add_argument("paths", nargs="+", help="图片文件、目录或 glob")
    image.add_argument("--scheme", required=True, help="方案名，如 s1_640 / s2_960 / s3_tiled")
    image.add_argument("--conf", type=float, default=None, help="置信度阈值，默认取方案默认值")
    image.add_argument("--classes", default="all",
                       help="类别过滤，逗号分隔的 id 或名称；all 表示全部")
    image.add_argument("--max-det", type=int, default=None, help="覆盖方案的 max_det")
    image.add_argument("--out", default=None, help="标注图片输出目录")
    image.add_argument("--csv", default=None, help="检测结果 CSV 路径")
    image.add_argument("--json", action="store_true", help="stdout 输出 JSON 结果")
    image.add_argument("--quiet", action="store_true", help="不打印逐张明细")

    video = sub.add_parser("video", help="检测视频并可选导出带框视频")
    video.add_argument("path", help="视频文件")
    video.add_argument("--scheme", required=True, help="方案名")
    video.add_argument("--conf", type=float, default=None, help="置信度阈值")
    video.add_argument("--classes", default="all", help="类别过滤，逗号分隔的 id 或名称")
    video.add_argument("--step", type=int, default=1, help="抽帧步长，默认 1")
    video.add_argument("--max-det", type=int, default=None, help="覆盖方案的 max_det")
    video.add_argument("--out", default=None, help="带框视频输出路径")
    video.add_argument("--csv", default=None, help="检测结果 CSV 路径")
    video.add_argument("--json", action="store_true", help="stdout 输出 JSON 结果")

    sub.add_parser("worker", help="以 stdio NDJSON 协议启动常驻 worker")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        root = find_root(args.root)
        if args.command == "worker":
            return cmd_worker(args, root)
        session = load_session(root)
        if args.command == "list":
            return cmd_list(args, session)
        if args.command == "image":
            return cmd_image(args, session)
        if args.command == "video":
            return cmd_video(args, session)
        parser.error(f"未知命令：{args.command}")
    except (CliError, ConfigError) as exc:
        print(f"错误：{exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("\n已中断", file=sys.stderr)
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())

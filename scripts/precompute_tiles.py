"""把训练集按推理切片几何预切成静态 YOLO 数据集。

动态 tile 训练（--tile）每个样本都要解码 1920x1080 原图再裁 960 窗口，
CPU 解码是吞吐瓶颈；预切片后每个样本是一张 960 图，训练管线走标准流程。
切片位置与 shixi2.engine.predict_tiled 完全一致（含边缘对齐）。

用法（服务器）：
  python scripts/precompute_tiles.py --data data/yolo --splits train,dev \
      --tile 960 --overlap 0.1 --out data/yolo_tiles960 --workers 14

产出：
  <out>/images/*.jpg  <out>/labels/*.txt
  <out>/train_tiles.txt  <out>/dev_tiles.txt  <out>/data_tiled.yaml
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2


def tile_positions(size: int, edge: int, overlap: float) -> list[int]:
    """与 engine.predict_tiled 相同的窗口起点序列。"""
    stride = max(1, int(size * (1 - overlap)))
    xs = list(range(0, max(edge - size, 0) + 1, stride))
    if xs[-1] != max(edge - size, 0):
        xs.append(max(edge - size, 0))
    return xs


def process_image(args: tuple) -> list[tuple[str, int]]:
    """返回 [(tile_stem, n_boxes), ...]；空切片也保留（背景样本）。"""
    line, src_root, out_root, tile, overlap = args
    path = Path(line)
    image = cv2.imread(str(path))
    if image is None:
        return []
    h, w = image.shape[:2]
    label_path = Path(src_root) / "labels" / f"{path.stem}.txt"
    boxes = []
    if label_path.exists():
        for row in label_path.read_text().splitlines():
            parts = row.split()
            if len(parts) != 5:
                continue
            boxes.append((int(parts[0]), *(float(v) for v in parts[1:])))  # cls cx cy w h (归一化)

    stem_out = []
    for x in tile_positions(tile, w, overlap):
        for y in tile_positions(tile, h, overlap):
            tw = min(tile, w - x)
            th = min(tile, h - y)
            name = f"{path.stem}_t{x}_{y}"
            out_img = Path(out_root) / "images" / f"{name}.jpg"
            out_lbl = Path(out_root) / "labels" / f"{name}.txt"
            crop = image[y:y + th, x:x + tw]
            cv2.imwrite(str(out_img), crop, [cv2.IMWRITE_JPEG_QUALITY, 90])
            lines = []
            for cls, cx, cy, bw, bh in boxes:
                bx1, by1 = (cx - bw / 2) * w, (cy - bh / 2) * h
                bx2, by2 = (cx + bw / 2) * w, (cy + bh / 2) * h
                ix1, iy1 = max(bx1, x), max(by1, y)
                ix2, iy2 = min(bx2, x + tw), min(by2, y + th)
                if ix2 - ix1 <= 1 or iy2 - iy1 <= 1:
                    continue
                ncx = ((ix1 + ix2) / 2 - x) / tw
                ncy = ((iy1 + iy2) / 2 - y) / th
                nbw = (ix2 - ix1) / tw
                nbh = (iy2 - iy1) / th
                lines.append(f"{cls} {ncx:.6f} {ncy:.6f} {nbw:.6f} {nbh:.6f}")
            out_lbl.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
            stem_out.append((name, len(lines)))
    return stem_out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/yolo"))
    parser.add_argument("--splits", default="train,dev")
    parser.add_argument("--tile", type=int, default=960)
    parser.add_argument("--overlap", type=float, default=0.1)
    parser.add_argument("--out", type=Path, default=Path("data/yolo_tiles960"))
    parser.add_argument("--workers", type=int, default=14)
    args = parser.parse_args()

    (args.out / "images").mkdir(parents=True, exist_ok=True)
    (args.out / "labels").mkdir(parents=True, exist_ok=True)
    data_yaml = (args.data / "data.yaml").read_text(encoding="utf-8").splitlines()

    manifest = {}
    for split in args.splits.split(","):
        lines = [l.strip() for l in (args.data / f"{split}.txt").read_text(encoding="utf-8").splitlines() if l.strip()]
        # 图片绝对路径形如 <root>/images/xxx.jpg，标签在 <root>/labels/xxx.txt
        src_root = Path(lines[0]).resolve().parent.parent
        jobs = [(l, src_root, args.out, args.tile, args.overlap) for l in lines]
        names, n_boxes, n_empty = [], 0, 0
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for stem_out in pool.map(process_image, jobs, chunksize=8):
                for name, n in stem_out:
                    names.append(f"{args.out.resolve()}/images/{name}.jpg")
                    n_boxes += n
                    n_empty += 1 if n == 0 else 0
        list_path = args.out / f"{split}_tiles.txt"
        list_path.write_text("\n".join(names) + "\n", encoding="utf-8")
        manifest[split] = {"images": len(names), "boxes": n_boxes, "empty": n_empty}
        print(f"{split}: {len(names)} tiles, {n_boxes} boxes, {n_empty} empty tiles", flush=True)

    names_block = "\n".join(
        l for l in data_yaml if l.startswith("- ") or l.startswith("nc:"))
    yaml = args.out / "data_tiled.yaml"
    yaml.write_text(
        f"path: {args.out.resolve()}\nnames:\n{names_block}\n"
        f"train: train_tiles.txt\nval: dev_tiles.txt\n",
        encoding="utf-8")
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"数据集配置: {yaml}")


if __name__ == "__main__":
    main()

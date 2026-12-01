"""把 ROADWork 的 COCO 标注转成 YOLO 标签，并切出 train/dev/test/stress。

只读标注 JSON，不读图片：图片宽高、场景标签都在 JSON 里。
图片与标签目录必须是同级（.../images/foo.jpg -> .../labels/foo.txt），
Ultralytics 就是按这个规则找标签的。
"""

from __future__ import annotations

import argparse
import json
import random
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import yaml

TRAIN_JSON = "instances_train_gps_split.json"
VAL_JSON = "instances_val_gps_split.json"
ANN_PREFIX = "annotations/"
SIZE_BINS = ((0, 32 * 32, "s"), (32 * 32, 96 * 96, "m"), (96 * 96, float("inf"), "l"))


def load_classes(path: Path) -> list[dict]:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    classes = data["classes"]
    ids = [c["id"] for c in classes]
    if ids != list(range(len(classes))):
        raise ValueError(f"类别 id 必须从 0 连续编号，实际为 {ids}")
    return classes


def read_annotations(root: Path, name: str) -> dict:
    """root 可以是解压后的 annotations 目录，也可以是 annotations.zip。"""
    if root.is_dir():
        return json.loads((root / name).read_text(encoding="utf-8"))
    with zipfile.ZipFile(root) as zf:
        return json.loads(zf.read(ANN_PREFIX + name))


def video_group(image: dict) -> tuple | None:
    info = image.get("video_info") or {}
    if info.get("vid_id") is None:
        return None
    return (image.get("city_name"), info.get("vid_id"), info.get("seq_id"))


def is_stress(image: dict) -> bool:
    tags = image.get("scene_level_tags") or {}
    if tags.get("daytime") in ("Dark", "Twilight"):
        return True
    return bool(set(tags.get("weather") or []) & {"Rain", "Snow"})


def size_bin(width: float, height: float) -> str:
    area = width * height
    for low, high, tag in SIZE_BINS:
        if low <= area < high:
            return tag
    return "l"


def yolo_lines(image: dict, anns: list[dict], cat_to_id: dict[int, int]) -> list[str]:
    """转成 YOLO 行；同一张图里完全重复的框只保留一条（val 9 类有 391 个重复标注，train 有 4167 个）。"""
    width, height = image["width"], image["height"]
    lines, seen = [], set()
    for ann in anns:
        if ann["category_id"] not in cat_to_id:
            continue
        x, y, w, h = ann["bbox"]
        x1, y1 = max(0.0, x), max(0.0, y)
        x2, y2 = min(width, x + w), min(height, y + h)
        if x2 - x1 < 1 or y2 - y1 < 1:
            continue
        cx, cy = (x1 + x2) / 2 / width, (y1 + y2) / 2 / height
        key = (cat_to_id[ann["category_id"]], round(cx, 6), round(cy, 6),
               round((x2 - x1) / width, 6), round((y2 - y1) / height, 6))
        if key in seen:
            continue
        seen.add(key)
        lines.append(
            f"{cat_to_id[ann['category_id']]} {cx:.6f} {cy:.6f} "
            f"{(x2 - x1) / width:.6f} {(y2 - y1) / height:.6f}"
        )
    return lines


def split_train(train: dict, dev_frac: float, seed: int) -> tuple[list[str], list[str], list[str]]:
    """返回 (train, dev, stress) 三组 file_name。

    dev 只从有视频序列的图像里按组抽，pghXX 自采集图（无 video_info）全部留在 train。
    """
    rng = random.Random(seed)
    stress, plain, grouped = [], [], defaultdict(list)
    for image in train["images"]:
        name = image["file_name"]
        if is_stress(image):
            stress.append(name)
        elif (key := video_group(image)) is None:
            plain.append(name)
        else:
            grouped[key].append(name)

    groups = sorted(grouped)
    rng.shuffle(groups)
    target = dev_frac * sum(len(v) for v in grouped.values())
    dev: list[str] = []
    for key in groups:
        if len(dev) >= target:
            break
        dev.extend(grouped[key])
    dev_set = set(dev)
    train_files = plain + [n for key in groups for n in grouped[key] if n not in dev_set]
    return sorted(train_files), sorted(dev), sorted(stress)


def collect_stats(images: list[dict], anns: list[dict], classes: list[dict]) -> dict:
    roadwork_to_name = {c["roadwork_id"]: c["name_zh"] for c in classes}
    by_class = Counter()
    by_size = Counter()
    occluded = 0
    for ann in anns:
        if ann["category_id"] in roadwork_to_name:
            by_class[roadwork_to_name[ann["category_id"]]] += 1
            by_size[size_bin(ann["bbox"][2], ann["bbox"][3])] += 1
            occluded += int(bool((ann.get("attributes") or {}).get("occluded")))
    daytime = Counter(((im.get("scene_level_tags") or {}).get("daytime")) for im in images)
    weather = Counter()
    for im in images:
        for w in (im.get("scene_level_tags") or {}).get("weather") or ["unknown"]:
            weather[w] += 1
    return {
        "images": len(images),
        "instances": dict(by_class),
        "size_s/ml": {k: by_size[k] for k in ("s", "m", "l")},
        "occluded": occluded,
        "daytime": dict(daytime),
        "weather": dict(weather),
    }


def write_list(path: Path, images_dir: Path, names: list[str]) -> None:
    path.write_text("".join(str(images_dir / n) + "\n" for n in names), encoding="utf-8")


def write_stats_md(path: Path, classes: list[dict], stats: dict[str, dict], split_sizes: dict[str, int]) -> None:
    names = [c["name_zh"] for c in classes]
    lines = ["# 数据统计", "", "| 类别 | " + " | ".join(stats) + " |"]
    lines.append("|---|" + "---:|" * len(stats))
    for name in names:
        lines.append("| " + name + " | " + " | ".join(str(stats[s]["instances"].get(name, 0)) for s in stats) + " |")
    lines.append("| **图像数** | " + " | ".join(str(stats[s]["images"]) for s in stats) + " |")
    lines.append("| 小/中/大 | " + " | ".join(
        "/".join(str(stats[s]["size_s/ml"][k]) for k in ("s", "m", "l")) for s in stats) + " |")
    lines.append("| 遮挡实例 | " + " | ".join(str(stats[s]["occluded"]) for s in stats) + " |")
    lines.append("")
    lines.append("划分：" + "，".join(f"{k}={v}" for k, v in split_sizes.items()))
    lines.append("")
    for split, item in stats.items():
        lines.append(f"## {split}")
        lines.append(f"- daytime: {item['daytime']}")
        lines.append(f"- weather: {item['weather']}")
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ann", type=Path, required=True, help="annotations 目录或 annotations.zip")
    parser.add_argument("--images", type=Path, required=True, help="图片目录（写入 txt 用绝对路径）")
    parser.add_argument("--labels", type=Path, help="YOLO 标签输出目录，默认 images 的同级 labels/")
    parser.add_argument("--out", type=Path, required=True, help="txt 与 data.yaml 输出目录")
    parser.add_argument("--classes", type=Path, default=Path("config/classes.yaml"))
    parser.add_argument("--dev-frac", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--smoke", type=int, default=120, help="冒烟训练用的图片数，0 表示不生成")
    parser.add_argument("--check-images", action="store_true", help="检查 txt 里的图片是否都存在")
    args = parser.parse_args()

    classes = load_classes(args.classes)
    cat_to_id = {c["roadwork_id"]: c["id"] for c in classes}
    labels_dir = args.labels or (args.images.resolve().parent / "labels")
    images_dir = args.images.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)

    train = read_annotations(args.ann, TRAIN_JSON)
    val = read_annotations(args.ann, VAL_JSON)
    train_files, dev_files, stress_files = split_train(train, args.dev_frac, args.seed)

    splits = {"train": train_files, "dev": dev_files, "test": [i["file_name"] for i in val["images"]],
              "stress": stress_files}
    split_images = {
        "train": [i for i in train["images"] if i["file_name"] in set(train_files)],
        "dev": [i for i in train["images"] if i["file_name"] in set(dev_files)],
        "test": val["images"],
        "stress": [i for i in train["images"] if i["file_name"] in set(stress_files)],
    }
    train_anns = defaultdict(list)
    for ann in train["annotations"]:
        train_anns[ann["image_id"]].append(ann)
    val_anns = defaultdict(list)
    for ann in val["annotations"]:
        val_anns[ann["image_id"]].append(ann)
    test_names = set(splits["test"])
    image_index = {im["file_name"]: im for im in (*train["images"], *val["images"])}
    written = 0
    for name in {n for files in splits.values() for n in files}:
        image = image_index[name]
        anns = (val_anns if name in test_names else train_anns)[image["id"]]
        lines = yolo_lines(image, anns, cat_to_id)
        (labels_dir / f"{Path(name).stem}.txt").write_text("\n".join(lines), encoding="utf-8")
        written += 1

    for split, names in splits.items():
        write_list(args.out / f"{split}.txt", images_dir, names)

    names = [c["name"] for c in classes]
    data_yaml = {
        "path": str(args.out.resolve()),
        "train": "train.txt",
        "val": "dev.txt",
        "nc": len(classes),
        "names": names,
    }
    (args.out / "data.yaml").write_text(yaml.safe_dump(data_yaml, allow_unicode=True), encoding="utf-8")

    if args.smoke:
        rng = random.Random(args.seed)
        smoke_train = rng.sample(train_files, min(args.smoke, len(train_files)))
        smoke_val = rng.sample(dev_files, min(max(args.smoke // 2, 20), len(dev_files)))
        write_list(args.out / "smoke_train.txt", images_dir, smoke_train)
        write_list(args.out / "smoke_val.txt", images_dir, smoke_val)
        (args.out / "data_smoke.yaml").write_text(yaml.safe_dump({
            "path": str(args.out.resolve()), "train": "smoke_train.txt", "val": "smoke_val.txt",
            "nc": len(classes), "names": names,
        }, allow_unicode=True), encoding="utf-8")

    if args.check_images:
        missing = [n for files in splits.values() for n in files if not (images_dir / n).exists()]
        if missing:
            raise SystemExit(f"{len(missing)} 张图片不存在，例如 {missing[:3]}")

    stats = {}
    for split, names in splits.items():
        idx = val_anns if split == "test" else train_anns
        ims = split_images[split]
        stats[split] = collect_stats(ims, [a for im in ims for a in idx[im["id"]]], classes)
    stats["全部"] = collect_stats(train["images"] + val["images"],
                              train["annotations"] + val["annotations"], classes)
    (args.out / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    write_stats_md(args.out / "stats.md", classes, stats,
                   {s: len(v) for s, v in splits.items()})

    print(f"图片 {written} 张，标签写入 {labels_dir}")
    print(f"划分：train={len(train_files)} dev={len(dev_files)} test={len(splits['test'])} stress={len(stress_files)}")
    print(f"data.yaml: {args.out / 'data.yaml'}")
    print(f"统计: {args.out / 'stats.md'}")
    if args.smoke:
        print(f"冒烟: {args.out / 'data_smoke.yaml'}（{len(smoke_train)} 张）")


if __name__ == "__main__":
    main()

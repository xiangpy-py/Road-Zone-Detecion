"""在测试集上跑 COCO 指标，并按遮挡、天气、尺寸、远距离分层。

预测缓存到 runs/preds/<name>.json，重跑不会重新推理；指标表写到 runs/eval/<name>/metrics.md。
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter, defaultdict
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

import numpy as np
import yaml

AP_KEYS = ["AP", "AP50", "AP75", "AP_S", "AP_M", "AP_L"]
# pycocotools 默认每图只评估前 100 个框，会把低置信度尾巴截掉；对齐 ultralytics 的 max_det=300。
MAX_DETS = 300


def load_classes(path: Path) -> list[dict]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))["classes"]


def remap_gt(annotations: dict, classes: list[dict], files: set[str] | None = None) -> dict:
    """转到项目 0-8 类别；同一张图里完全重复的框只保留一条（数据集有 391 个重复标注）。"""
    roadwork_to_id = {c["roadwork_id"]: c["id"] for c in classes}
    images = [im for im in annotations["images"] if files is None or im["file_name"] in files]
    image_ids = {im["id"] for im in images}
    out, seen = [], set()
    for a in annotations["annotations"]:
        if a["image_id"] not in image_ids or a["category_id"] not in roadwork_to_id:
            continue
        key = (a["image_id"], a["category_id"], tuple(round(v, 2) for v in a["bbox"]))
        if key in seen:
            continue
        seen.add(key)
        out.append({**a, "category_id": roadwork_to_id[a["category_id"]]})
    return {
        "images": images,
        "annotations": out,
        "categories": [{"id": c["id"], "name": c["name"]} for c in classes],
    }


def subset_gt(gt: dict, ann_ids: set[int] | None = None, files: set[str] | None = None) -> dict:
    images = [im for im in gt["images"] if files is None or im["file_name"] in files]
    image_ids = {im["id"] for im in images}
    anns = [a for a in gt["annotations"] if a["image_id"] in image_ids
            and (ann_ids is None or a["id"] in ann_ids)]
    used = {a["image_id"] for a in anns}
    return {"images": [im for im in images if im["id"] in used], "annotations": anns,
            "categories": gt["categories"]}


def match_dets(gt: dict, preds: list[dict], iou_thr: float = 0.5) -> dict:
    """按分数降序贪心匹配（IoU + 类别），返回命中的预测、误检、漏检标注。"""
    gt_by_image = defaultdict(list)
    for ann in gt["annotations"]:
        gt_by_image[ann["image_id"]].append(ann)
    det_by_image = defaultdict(list)
    for det in preds:
        det_by_image[det["image_id"]].append(det)
    image_ids = {im["id"] for im in gt["images"]} | set(det_by_image)

    tp, fp, fn = [], [], []
    for image_id in image_ids:
        anns = gt_by_image.get(image_id, [])
        used = set()
        for det in sorted(det_by_image.get(image_id, ()), key=lambda d: -d["score"]):
            dx, dy, dw, dh = det["bbox"]
            best, best_idx = 0.0, -1
            for i, ann in enumerate(anns):
                if i in used or ann["category_id"] != det["category_id"]:
                    continue
                ax, ay, aw, ah = ann["bbox"]
                x1, y1 = max(dx, ax), max(dy, ay)
                x2, y2 = min(dx + dw, ax + aw), min(dy + dh, ay + ah)
                inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
                union = dw * dh + aw * ah - inter
                iou = inter / union if union > 0 else 0.0
                if iou > best:
                    best, best_idx = iou, i
            if best >= iou_thr:
                used.add(best_idx)
                tp.append(det)
            else:
                fp.append(det)
        fn.extend(ann for i, ann in enumerate(anns) if i not in used)
    return {"tp": tp, "fp": fp, "fn": fn}


def eval_stats(ev) -> dict:
    """自己从 precision 张量取 AP：pycocotools.summarize() 的 AP 行写死 maxDets=100。"""
    def ap(iou: float | None = None, area: int = 0, max_det: int = -1) -> float:
        t = slice(None) if iou is None else np.where(iou == ev.params.iouThrs)[0]
        s = ev.eval["precision"][t, :, :, area, max_det]
        s = s[s > -1]
        return float(s.mean()) if s.size else -1.0

    return {"AP": ap(), "AP50": ap(0.5), "AP75": ap(0.75),
            "AP_S": ap(area=1), "AP_M": ap(area=2), "AP_L": ap(area=3)}


def coco_stats(gt_path: Path, preds: list[dict], cat_ids: list[int] | None = None) -> dict:
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    with redirect_stdout(StringIO()):
        gt = COCO(str(gt_path))
        if not preds:
            return {k: 0.0 for k in AP_KEYS}
        dt = gt.loadRes(preds)
        ev = COCOeval(gt, dt, "bbox")
        ev.params.maxDets = [1, 10, MAX_DETS]
        if cat_ids is not None:
            ev.params.catIds = cat_ids
        ev.evaluate()
        ev.accumulate()
    return eval_stats(ev)


def prf(gt: dict, preds: list[dict], conf: float, num_classes: int) -> dict:
    gt_by_image = defaultdict(list)
    for a in gt["annotations"]:
        gt_by_image[a["image_id"]].append(a)
    det_by_image = defaultdict(list)
    for p in preds:
        if p["score"] >= conf:
            det_by_image[p["image_id"]].append(p)

    tp, fp, fn = Counter(), Counter(), Counter()
    # 有 GT 的图和只有预测的图都要遍历：后者上的预测是实打实的 FP。
    for image_id in set(gt_by_image) | set(det_by_image):
        anns = gt_by_image.get(image_id, [])
        dets = sorted(det_by_image.get(image_id, []), key=lambda d: -d["score"])
        used = set()
        for det in dets:
            best_iou, best_idx = 0.0, -1
            dx, dy, dw, dh = det["bbox"]
            for i, ann in enumerate(anns):
                if i in used or ann["category_id"] != det["category_id"]:
                    continue
                ax, ay, aw, ah = ann["bbox"]
                x1, y1 = max(dx, ax), max(dy, ay)
                x2, y2 = min(dx + dw, ax + aw), min(dy + dh, ay + ah)
                inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
                union = dw * dh + aw * ah - inter
                score = inter / union if union > 0 else 0.0
                if score > best_iou:
                    best_iou, best_idx = score, i
            if best_iou >= 0.5:
                used.add(best_idx)
                tp[det["category_id"]] += 1
            else:
                fp[det["category_id"]] += 1
        for i, ann in enumerate(anns):
            if i not in used:
                fn[ann["category_id"]] += 1

    rows = {}
    for cid in range(num_classes):
        t, f, n = tp[cid], fp[cid], fn[cid]
        precision = t / (t + f) if t + f else 0.0
        recall = t / (t + n) if t + n else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        rows[cid] = {"tp": t, "fp": f, "fn": n, "P": precision, "R": recall, "F1": f1}
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("data/yolo"))
    parser.add_argument("--ann", type=Path, required=True, help="val 标注 JSON（或包含它的目录）")
    parser.add_argument("--classes", type=Path, default=Path("config/classes.yaml"))
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--max-det", type=int, default=300)
    parser.add_argument("--rect", action="store_true", help="让 ultralytics 按长边缩放（默认方形 letterbox）")
    parser.add_argument("--half", action="store_true", help="FP16 推理")
    parser.add_argument("--conf", type=float, default=0.001)
    parser.add_argument("--iou", type=float, default=0.7)
    parser.add_argument("--conf-report", type=float, default=0.25, help="计算 P/R/F1 用的固定阈值")
    parser.add_argument("--device", default="0")
    parser.add_argument("--world", action="store_true", help="按 classes.yaml 的 prompt 设置 YOLO-World 词表")
    parser.add_argument("--prompts", default="", help="用 | 分隔的 prompt 覆盖 classes.yaml（仅 --world）")
    parser.add_argument("--name", required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--time-count", type=int, default=100)
    args = parser.parse_args()

    classes = load_classes(args.classes)
    num_classes = len(classes)
    prompts = [c["prompt"] for c in classes]
    if args.prompts:
        prompts = args.prompts.split("|")
        if len(prompts) != num_classes:
            raise SystemExit(f"--prompts 需要 {num_classes} 段，实际 {len(prompts)} 段")
    out = Path("runs/eval") / args.name
    out.mkdir(parents=True, exist_ok=True)
    pred_path = Path("runs/preds") / f"{args.name}.json"
    pred_path.parent.mkdir(parents=True, exist_ok=True)

    ann_path = args.ann / "instances_val_gps_split.json" if args.ann.is_dir() else args.ann
    gt = remap_gt(json.loads(ann_path.read_text(encoding="utf-8")), classes)
    id_by_name = {im["file_name"]: im["id"] for im in gt["images"]}

    files = [line.strip() for line in (args.data / f"{args.split}.txt").read_text(encoding="utf-8").splitlines()]
    files = [f for f in files if Path(f).name in id_by_name]
    if args.limit:
        files = files[: args.limit]
    used_ids = {id_by_name[Path(f).name] for f in files}
    gt["images"] = [im for im in gt["images"] if im["id"] in used_ids]
    gt["annotations"] = [a for a in gt["annotations"] if a["image_id"] in used_ids]
    gt_path = out / "gt.json"
    gt_path.write_text(json.dumps(gt), encoding="utf-8")

    cache_info: dict = {}
    if pred_path.exists():
        preds = [p for p in json.loads(pred_path.read_text(encoding="utf-8"))
                 if p["image_id"] in used_ids]
        print(f"复用预测缓存 {pred_path}（{len(preds)} 条）")
        times: list[float] = []
        meta_path = pred_path.with_suffix(".meta.json")
        if meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            cache_info = {key: meta.get(key) for key in
                          ("model", "tile", "overlap", "full_pass", "imgsz", "conf", "nms_iou", "max_det")}
            args.imgsz = meta.get("imgsz", args.imgsz)
            args.conf = meta.get("conf", args.conf)
            args.iou = meta.get("nms_iou", args.iou)
            print(f"缓存参数：model={cache_info['model']} tile={cache_info['tile']} "
                  f"overlap={cache_info['overlap']} full_pass={cache_info['full_pass']} "
                  f"max_det={cache_info['max_det']}")
    else:
        from ultralytics import YOLO, YOLOWorld

        model = YOLOWorld(str(args.weights)) if args.world else YOLO(str(args.weights))
        if args.world:
            model.set_classes(prompts)
        preds, times = [], []
        for start in range(0, len(files), args.batch):
            chunk = files[start:start + args.batch]
            results = model.predict(chunk, imgsz=args.imgsz, conf=args.conf, iou=args.iou,
                                    max_det=args.max_det, device=args.device, rect=args.rect,
                                    half=args.half, verbose=False)
            for path, result in zip(chunk, results):
                image_id = id_by_name[Path(path).name]
                for box, score, cls in zip(result.boxes.xyxy.cpu().numpy(),
                                           result.boxes.conf.cpu().numpy(),
                                           result.boxes.cls.cpu().numpy()):
                    x1, y1, x2, y2 = box.tolist()
                    preds.append({"image_id": image_id, "category_id": int(cls),
                                  "bbox": [x1, y1, x2 - x1, y2 - y1], "score": float(score)})
            print(f"\r预测 {min(start + args.batch, len(files))}/{len(files)}", end="", flush=True)
        print()
        pred_path.write_text(json.dumps(preds), encoding="utf-8")
        meta = {
            "model": str(args.weights), "imgsz": args.imgsz, "conf": args.conf,
            "nms_iou": args.iou, "max_det": args.max_det, "device": args.device,
            "images": len(files), "preds": len(preds), "rect": args.rect,
            "half": args.half, "world": args.world,
        }
        pred_path.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        for path in files[: args.time_count]:
            start = time.perf_counter()
            model.predict(path, imgsz=args.imgsz, conf=args.conf, iou=args.iou, rect=False, verbose=False)
            times.append(time.perf_counter() - start)

    overall = coco_stats(gt_path, preds)
    per_class = {}
    for cls in classes:
        per_class[cls["name_zh"]] = coco_stats(gt_path, preds, cat_ids=[cls["id"]])
    prf_rows = prf(gt, preds, args.conf_report, num_classes)

    # 分层：用过滤后的 GT 重新评测，预测不变
    strata: dict[str, dict] = {}
    occluded_ids = {a["id"] for a in gt["annotations"] if (a.get("attributes") or {}).get("occluded")}
    strata["遮挡"] = subset_gt(gt, ann_ids=occluded_ids)
    heights = {im["id"]: im["height"] for im in gt["images"]}
    far_ids = {a["id"] for a in gt["annotations"] if a["bbox"][3] < 0.05 * heights[a["image_id"]]}
    strata["远距离(高<5%)"] = subset_gt(gt, ann_ids=far_ids)
    tags = {im["file_name"]: (im.get("scene_level_tags") or {}) for im in gt["images"]}
    for weather in ("Sunny", "Partly Cloudy", "Cloudy"):
        names = {n for n, t in tags.items() if weather in (t.get("weather") or [])}
        strata[f"天气:{weather}"] = subset_gt(gt, files=names)

    rows = []
    for name, sub in strata.items():
        if not sub["annotations"]:
            continue
        path = out / f"gt_subset_{len(rows)}.json"
        path.write_text(json.dumps(sub), encoding="utf-8")
        stats = coco_stats(path, [p for p in preds if p["image_id"] in {im["id"] for im in sub["images"]}])
        rows.append((name, len(sub["images"]), len(sub["annotations"]), stats))
        path.unlink()

    weight_label = str(cache_info.get("model") or args.weights)
    lines = [f"# {args.name}", "",
             f"- 权重: `{weight_label}`，imgsz={args.imgsz}，conf={args.conf}，NMS IoU={args.iou}",
             f"- 测试图像: {len(files)}，预测框: {len(preds)}",
             f"- P/R/F1 阈值: conf={args.conf_report}"]
    if cache_info:
        lines.append(f"- 预测缓存参数: tile={cache_info.get('tile')}，"
                     f"overlap={cache_info.get('overlap')}，"
                     f"full_pass={cache_info.get('full_pass')}，"
                     f"max_det={cache_info.get('max_det')}")
    if args.world:
        lines.append(f"- 词表: {' | '.join(prompts)}")
    lines.append("")
    lines += ["## 总体", "", "| 指标 | 值 |", "|---|---:|"]
    lines += [f"| {k} | {v:.3f} |" for k, v in overall.items()]
    if times:
        lines += ["", f"- 单帧耗时（GPU，含预处理）: 中位 {np.median(times) * 1000:.1f} ms，"
                      f"P95 {np.percentile(times, 95) * 1000:.1f} ms（n={len(times)}）"]
    lines += ["", "## 逐类", "", "| 类别 | AP | AP50 | P | R | F1 | TP/FP/FN |", "|---|---:|---:|---:|---:|---:|---|"]
    for cls in classes:
        s = per_class[cls["name_zh"]]
        row = prf_rows[cls["id"]]
        lines.append(f"| {cls['name_zh']} | {s['AP']:.3f} | {s['AP50']:.3f} | {row['P']:.3f} | "
                     f"{row['R']:.3f} | {row['F1']:.3f} | {row['tp']}/{row['fp']}/{row['fn']} |")
    if rows:
        lines += ["", "## 分层", "", "| 子集 | 图像 | GT | AP | AP50 | AP_S | AP_M | AP_L |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
        for name, n_img, n_gt, s in rows:
            lines.append(f"| {name} | {n_img} | {n_gt} | {s['AP']:.3f} | {s['AP50']:.3f} | "
                         f"{s['AP_S']:.3f} | {s['AP_M']:.3f} | {s['AP_L']:.3f} |")
    (out / "metrics.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines[:12]))
    print(f"完整指标: {out / 'metrics.md'}")


if __name__ == "__main__":
    main()

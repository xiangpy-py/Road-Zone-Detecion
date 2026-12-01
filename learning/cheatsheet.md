# 速查表

## 命令

```bash
uv sync                                   # Python 依赖
pnpm --dir ui install                     # 前端依赖
cargo tauri dev                           # 启动桌面端（仓库根）
pnpm --dir ui build                       # 只编译前端

.venv/bin/python learning/labs/01_letterbox.py
.venv/bin/python learning/labs/02_decode_nms.py
.venv/bin/python learning/labs/03_tiled.py
.venv/bin/python learning/labs/04_worker_ping.py
.venv/bin/python learning/labs/05_draw.py

PYTHONPATH=src .venv/bin/python -m shixi2.worker --config config/schemes.yaml --root .
```

## 文件地图

| 文件 | 一句话 |
|---|---|
| `config/classes.yaml` | 9 类：id、roadwork_id、中英文名、prompt |
| `config/schemes.yaml` | s1_640 / s2_960 / s3_tiled 的模型与切片几何 |
| `config/frozen.yaml` | 冻结记录：模型 sha256、dev 选参、test 指标、耗时 |
| `engine.py` | letterbox → decode → NMS → 分块 |
| `worker.py` | NDJSON 常驻推理进程、缓存、取消 |
| `drawing.py` | Pillow 中文标签、ffmpeg 视频编码 |
| `prepare.py` | COCO→YOLO、分组切分、统计 |
| `train.py` | Ultralytics 训练入口 |
| `export.py` | ONNX 导出 + PyTorch 一致性校验 |
| `predict_onnx.py` | ONNX 生成 COCO 预测 + 耗时 |
| `evaluate.py` | AP、逐类 P/R/F1、分层 |
| `scripts/sweep_tile.py` | dev 上扫分块参数 |
| `worker.rs` | 拉进程、读 NDJSON、发 Tauri 事件 |
| `commands.rs` | 任务、导出、对话框、日志 |
| `project.rs` | 找仓库根、找 Python |
| `types.ts` | 协议字段的 TS 镜像 |
| `App.tsx` | 状态、缓存、过滤、导出 |
| `draw.ts` | canvas 画框、按时间找帧 |

## 形状与坐标

```
原图 BGR            (H, W, 3)            uint8
letterbox 输入       (S, S, 3)            uint8，灰边 114
模型输入             (1, 3, S, S)         float32，RGB，/255
模型输出（无 NMS）   (1, 4+nc, anchors)   cx,cy,w,h + 每类分数
模型输出（带 NMS）   (1, N, 6)            x1,y1,x2,y2,score,cls
检测结果             Detection(x1,y1,x2,y2,score,cls)  原图坐标
```

```
输入坐标 = 原图坐标 × ratio + (left, top)
原图坐标 = (输入坐标 - (left, top)) / ratio
块内坐标 = 原图坐标 - (块 x, 块 y)
stride   = int(tile × (1 - overlap))
```

- `ratio = min(S/H, S/W)`，内容尺寸 `round(W×ratio) × round(H×ratio)`。
- 灰边填充值：`(114, 114, 114)`。
- COCO bbox：`[x, y, w, h]`，左上角 + 宽高。
- YOLO 标签：`cls cx cy w h`，全部归一化到 [0,1]。
- COCO AP 的 S/M/L：面积 `<32²`、`32²–96²`、`>96²`。

## 协议

请求：`{"id": n, "op": "...", ...}`

| op | 字段 |
|---|---|
| `predict_images` | `files`, `scheme` |
| `predict_video` | `path`, `scheme`, `step` |
| `export_images` | `files`, `scheme`, `conf`, `classes`, `out_dir` |
| `export_video` | `path`, `scheme`, `conf`, `classes`, `step`, `out` |
| `cancel` | `target`（省略则取消当前） |
| `ping` | 无 |

事件：

| event | 字段 |
|---|---|
| `ready` | `classes`, `schemes`, `font`, `ffmpeg`, `root` |
| `progress` | `id`, `done`, `total`, `file`, `ms` |
| `result` | `id`, `file`, `scheme`, `w`, `h`, `ms`, `mode`, `dets` |
| `video` | `id`, `scheme`, `path`, `video`, `frames` |
| `exported` | `id`, `path`, `count`, `elapsed_ms` |
| `done` | `id`, `cancelled`, `elapsed_ms` |
| `error` | `id`, `message` |
| `pong` | `id` |

Tauri 事件：`worker-ready`、`job-progress`、`job-result`、`job-video`、`export-done`、`job-done`、`job-error`、`worker-error`。

## 关键常量

| 常量 | 值 | 位置 |
|---|---|---|
| `DETECT_FLOOR` | 0.02 | `worker.py:26` |
| `DEFAULT_MAX_DET` | 300 | `worker.py:27` |
| `CACHE_LIMIT` | 4000 条 | `worker.py:28` |
| `conf`（评测预测） | 0.001 | `predict_onnx.py:30` |
| `nms_iou`（评测预测） | 0.7（整图）/ 0.5（分块） | `predict_onnx.py:31` |
| 一致性阈值 | mean IoU ≥ 0.9 | `export.py:47` |
| 类别数 | 9 | `classes.yaml` |
| 方案数 | 3 | `schemes.yaml` |

## 方案参数

| key | 模型 | imgsz | tile | overlap | full_pass | nms_iou | conf |
|---|---|---:|---:|---:|:--:|---:|---:|
| s1_640 | s1_11n_640.onnx | 640 | - | - | - | 0.7 | 0.40（frozen） |
| s2_960 | s2_11s_960.onnx | 960 | - | - | - | 0.7 | 0.40（frozen） |
| s3_tiled | s2_11s_960.onnx | 960 | 960 | 0.1 | true | 0.5 | 0.50（frozen） |

## 指标

- IoU = 交集面积 / 并集面积。
- TP：同图、同类、IoU ≥ 0.5、GT 未被占用、按分数贪心匹配。
- FP：没匹配上的预测；FN：没匹配上的 GT。
- P = TP/(TP+FP)，R = TP/(TP+FN)，F1 = 2PR/(P+R)。
- AP：按分数排序，IoU 0.50:0.05:0.95，101 点召回插值，取平均。
- AP50 / AP75：单一 IoU 阈值下的 AP。
- 稀有类（信息板、箭头板）看实例数和区间，别只看点估计。

## 画框和视频

- 中文标签用 Pillow，字体路径见 `drawing.py:14-23`，找不到就退回默认字体。
- 线宽 `max(2, short×0.0035)`，字号 `max(13, short×0.019)`。
- 视频优先 ffmpeg 编 H.264，源有音频就复制；没有 ffmpeg 用 `cv2.VideoWriter`（mp4v）。
- 前端 canvas 尺寸乘 `devicePixelRatio`，线宽和字号除以缩放倍数。
- 视频按 `step` 抽样，`frameResultAt` 二分找“最后一个不大于当前帧”的抽样帧，不做跟踪。

## 调试顺序

框画歪 / 结果不对时，按这个顺序查：

1. 图片通道是不是 RGB？输入是不是 `/255`？
2. `ratio`、`left`、`top` 和实际 letterbox 是否一致？
3. 坐标有没有减 `left/top`、有没有加块偏移？
4. 类别 id 映射对不对？`roadwork_id → id` 有没有错位？
5. NMS 是不是按类别的？`max_det` 有没有截断？
6. 前端用的方案/缓存键是不是当前方案？
7. 模型和 `imgsz` 是否匹配？`models/` 文件名对不对？

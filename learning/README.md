# 学习手册：道路施工路障检测系统

这套手册把仓库里的代码拆成三条线来讲，每条线都配上能直接运行的实验。目标不是“把代码注释念一遍”，而是让你能回答三个问题：

1. 一张 1920×1080 的图，怎么变成屏幕上的框和置信度？
2. 训练、导出、评测这三步各自在保证什么？
3. 桌面应用里 Rust、Python、React 为什么这样分工，改一个功能要动哪几处？

## 数据怎么流动

```
ROADWork 标注
   │  src/shixi2/prepare.py
   ▼
YOLO 标签 + data.yaml
   │  src/shixi2/train.py（云端 GPU）
   ▼
best.pt
   │  src/shixi2/export.py
   ▼
ONNX（无 NMS） ──────────────┬──────────────────┐
   │                         │                  │
   │ predict_onnx.py         │ worker.py        │ evaluate.py
   ▼                         ▼                  ▼
runs/preds/*.json        NDJSON 协议        metrics.md
   │                         │
   │ evaluate.py             │ Rust: worker.rs
   ▼                         ▼
指标表 / 分层表           React: App.tsx
```

推理只有一份实现：`src/shixi2/engine.py`。云端评测、桌面 worker、分块实验都调它，所以两边数字才能对上。

## 课程表

| 课 | 主题 | 主要文件 | 实验 | 建议时长 |
|---|---|---|---|---|
| [00](00-先跑起来.md) | 目录、环境、协议初体验 | `config/`、`worker.py` | 04 | 20 分钟 |
| [01](01-推理引擎.md) | 一帧图怎么变成框 | `engine.py` | 01、02、03 | 60 分钟 |
| [02](02-数据与训练.md) | COCO 转 YOLO、切分、训练 | `prepare.py`、`train.py` | 读统计 | 45 分钟 |
| [03](03-导出与一致性.md) | ONNX 导出与校验 | `export.py` | 读校验逻辑 | 25 分钟 |
| [04](04-评测与实验设计.md) | AP、P/R/F1、分层评测 | `evaluate.py`、`predict_onnx.py`、`scripts/sweep_tile.py` | 手算 AP 的直觉 | 50 分钟 |
| [05](05-worker-协议.md) | 常驻进程与取消 | `worker.py`、`drawing.py` | 04 | 45 分钟 |
| [06](06-Rust-宿主.md) | 进程管理、事件桥 | `src-tauri/src/*.rs` | 无（读事件流） | 40 分钟 |
| [07](07-前端数据流.md) | 状态、筛选、画布 | `ui/src/` | 观察界面行为 | 40 分钟 |
| [08](08-动手改代码.md) | 五个渐进修改任务 | 全仓 | 自己动手 | 60 分钟起 |

## 三条推荐路线

- **看懂就行**：00 → 01 → 05 → 06 → 07。适合答辩前把系统讲清楚。
- **复现实验/写报告**：00 → 02 → 03 → 04，再回头补 01。适合要解释指标和参数的人。
- **准备改代码**：走完第一条，再做 08。每个任务都标了要改的文件和验收方式。

## 每课的结构

正文统一按这个顺序写，你可以跳着看：

1. 这课解决什么问题
2. 关键代码逐段（带 `文件:行号`）
3. 为什么这么写，代价是什么
4. 常见坑
5. 小练习

行号以当前代码为准。代码一改就会漂，找函数名比找行号可靠。

## 环境事实（已核实）

- `.venv` 是 Python 3.12.13，装了 numpy、opencv、onnxruntime、pyyaml、Pillow。
- **没有** ultralytics 和 pycocotools，训练/评测脚本在本机跑不起来。
- `models/`、`data/` 不存在，`datasets/` 只有两个 zip，没解压。
- ffmpeg 可用，所以实验 05 能真的编码视频。

因此所有实验都用合成数据和假 session，不依赖模型和数据集；worker 实验只发 `ping` 和“模型缺失”的请求。

## 实验怎么跑

```bash
cd /home/xiangpy/Project/实习2

.venv/bin/python learning/labs/01_letterbox.py
.venv/bin/python learning/labs/02_decode_nms.py
.venv/bin/python learning/labs/03_tiled.py
.venv/bin/python learning/labs/04_worker_ping.py
.venv/bin/python learning/labs/05_draw.py
```

每个脚本以 `PASS` 结尾、退出码 0 才算过。产物写到 `runs/learning/`（`runs/` 已在 `.gitignore` 里）。

## 进度清单

- [ ] 00 能独立解释 `ready` 里的字段
- [ ] 01 能手算一次 letterbox 的 `ratio`、`left`、`top`
- [ ] 01 能说清 NMS 为什么按类别分开做
- [ ] 02 能说出 dev 为什么按视频序列整组切
- [ ] 03 能解释为什么导出 ONNX 时不带 NMS
- [ ] 04 能区分 AP 与固定阈值 P/R/F1
- [ ] 05 能画出 `cancel` 从界面到 worker 的路径
- [ ] 06 能说出 `generation` 防的是什么
- [ ] 07 能指出阈值滑杆为什么不触发重推理
- [ ] 08 至少完成前三个修改任务

## 配套文件

- [quiz.md](quiz.md)：14 道自测题，答案折叠
- [cheatsheet.md](cheatsheet.md)：形状、坐标、协议字段一页速查

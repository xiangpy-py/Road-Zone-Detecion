# 道路施工路障检测系统

ROADWork 9 类施工设施检测实验：训练 / 评测脚本（`src/shixi2/`）＋ Tauri 2 桌面端（`src-tauri/`、`ui/`）。

## 桌面应用

技术栈：Tauri 2 + React + TypeScript + Vite + ECharts。推理全部由 Python sidecar（`src/shixi2/worker.py`）调用 `engine.Detector` 完成；Rust 只负责文件、进程、任务、进度和导出。

### 运行

```bash
uv sync                        # Python 依赖（.venv）
pnpm --dir ui install          # 前端依赖
cargo tauri dev                # 在仓库根目录执行
```

依赖：Rust 1.77+、Node 20+、pnpm、webkit2gtk-4.1、ffmpeg（导出视频用）。首次启动会编译 Rust 依赖。

### 模型

把导出的 ONNX 放进 `models/`，文件名与 `config/schemes.yaml` 一致：

- `models/s1_11n_640.onnx` — 快速 640
- `models/s2_11s_960.onnx` — 高精度 960，同时供分块 960 使用

模型文件不进仓库（`/models/` 已忽略）。缺失时界面顶部显示黄色提示、方案下拉标注“模型缺失”，应用不会崩溃。桌面端默认阈值与 `max_det` 来自 `config/frozen.yaml` 的 `inference.conf_app_whole` / `conf_app_tiled` / `max_det`；`config/schemes.yaml` 只描述模型和切片几何。

### 目录

- `ui/` — 前端，`package.json` 在这里
- `src-tauri/` — Tauri 2 应用：`worker.rs` 管进程与 NDJSON，`commands.rs` 管对话框、任务、导出
- `src/shixi2/worker.py` — 常驻推理 worker
- `src/shixi2/drawing.py` — 导出图片/视频的绘制与编码
- `config/classes.yaml` — 9 类唯一来源；`config/schemes.yaml` — 方案参数

### worker 协议

stdin/stdout 逐行 JSON（NDJSON），stdout 只输出协议，日志一律 stderr（落到 `runs/ui/worker.log`）。启动后先发 `ready`（类别、方案、可用性、中文字体），之后按任务发 `progress` / `result` / `video` / `exported` / `done` / `error`；`cancel` 可随时中断当前任务，进程保持可用。

推理固定以 `conf=0.02` 为下限返回全部框（每方案 `max_det` 默认 300）。前端阈值滑杆与类别复选只做过滤和重绘，不触发重推理；导出时把当前阈值/类别传给 worker。检测结果按 `(方案, 文件)` 缓存在 worker 内，导出复用缓存，缓存缺失才重新推理。

### 交互与导出

- 图片：导入后点“开始检测”，拖阈值、勾类别即时生效；滚轮缩放、拖拽平移。
- 视频：按步长（1/2/5/10 帧）抽帧推理，播放时按时间叠加框；点结果表行跳帧。
- 导出：CSV（UTF-8 BOM，Excel 直接可读）、标注图片（JPG，中文标签）、带框视频（H.264，尽量复制原音频）。
- 取消：任务中途取消后 worker 继续可用；worker 意外退出可在日志弹窗里重启。

### 已知限制

- 只在 Linux（WebKitGTK 2.54）验证，未做安装包。
- 没有多目标跟踪：视频叠加显示最近一个抽样帧的框。
- 仓库不含演示视频，需自备真实道路视频或用标注帧合成。
- `beforeDevCommand` / `beforeBuildCommand` 使用对象形式并指定 `cwd: ".."`：Tauri 默认以 `ui/` 为 hook 的工作目录，加 `cwd` 后脚本仍在仓库根执行，命令本身保持 `pnpm --dir ui dev` / `pnpm --dir ui build`。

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

界面操作细节见 [ui/使用说明.md](ui/使用说明.md)。

依赖：Rust 1.77+、Node 20+、pnpm、ffmpeg（导出视频用）。Linux 还需要 webkit2gtk-4.1；Linux 下文件选择器走 XDG Desktop Portal（`tauri-plugin-dialog` 的 `xdg-portal` 特性），KDE 会弹出系统原生对话框；选中的文件会动态加入 asset 协议白名单，不必放在 `$HOME` 下。Windows 依赖 WebView2 Runtime（Win10 21H2+/Win11 自带，缺失时安装器或 Edge 会补装）。

### Windows

```powershell
uv sync                  # 在 PowerShell 中执行，venv 位于 .venv\Scripts\
pnpm --dir ui install
cargo tauri dev
```

- Rust 用默认的 `x86_64-pc-windows-msvc` 工具链，装 Visual Studio Build Tools（含 C++ 工作负载）即可。
- ffmpeg（导出带框视频用）：`winget install ffmpeg`，或从 Gyan FFmpeg 构建下载后把 `bin` 加入 PATH。没装 ffmpeg 时应用照常运行，视频导出退回 OpenCV 编码（无音频），导出菜单会提示。
- 终端 CLI：`.venv\Scripts\python.exe -m shixi2 list` 等，命令参数与 Linux 一致；`shixi2` 入口在 `uv sync` 后同样可用。
- `scripts/train_all.sh` 是 bash 脚本，Windows 上用 Git Bash 或 WSL 执行。
- 中文标注字体自动使用微软雅黑（`%WINDIR%\Fonts\msyh.ttc`），无需额外安装。

### 终端接口

不启动界面也能检测，入口是 `shixi2`（`uv sync` 后可用），也可以直接跑 `python -m shixi2`（Linux 用 `.venv/bin/python`，Windows 用 `.venv\Scripts\python.exe`）：

```bash
shixi2 list
shixi2 image --scheme s2_960 --out runs/cli/images --csv runs/cli/dets.csv runs/ui/smoke_images
shixi2 image --scheme s1_640 --conf 0.5 --classes 2,3 --json a.jpg b.jpg
shixi2 video --scheme s3_tiled --step 5 --out runs/cli/out.mp4 input.mp4
shixi2 worker   # 以 NDJSON 协议常驻，等价于 python -m shixi2.worker
```

Windows 下等价写法：`.venv\Scripts\python.exe -m shixi2 list`，其余参数不变。

`--classes` 接受类别 id 或中英文名，`all` 表示不过滤；默认置信度取 `config/frozen.yaml` 里对应方案的 `conf_app_*`。`--json` 时 stdout 只有 JSON，人类可读信息走 stderr。CLI 与桌面 worker 共用 `config.py` 的配置加载、`engine.Detector` 和 `drawing`，阈值和绘制结果一致。

### 模型

把导出的 ONNX 放进 `models/`，文件名与 `config/schemes.yaml` 一致：

- `models/s1_11n_640.onnx` — 快速 640
- `models/s2_11s_960.onnx` — 高精度 960，同时供分块 960 使用
- `models/s4_11s_960_tileft.onnx` — 分块 960 微调版，test AP50 .677（比 s2 的分块方案高 4 点）

模型文件不进仓库（`/models/` 已忽略）。缺失时界面顶部显示黄色提示、方案下拉标注“模型缺失”，应用不会崩溃。桌面端默认阈值与 `max_det` 来自 `config/frozen.yaml` 的 `inference.conf_app_whole` / `conf_app_tiled` / `max_det`；`config/schemes.yaml` 描述模型、切片几何和展示用的架构/说明。顶部“检测模型”下拉和旁边的模型牌会显示 YOLO11n / YOLO11s、整图/分块和 ONNX 文件名，悬停可看完整路径、输入尺寸、NMS IoU、max_det 与默认 conf。

### 目录

- `ui/` — 前端，`package.json` 在这里
- `src-tauri/` — Tauri 2 应用：`worker.rs` 管进程与 NDJSON，`commands.rs` 管对话框、任务、导出
- `src/shixi2/worker.py` — 常驻推理 worker
- `src/shixi2/cli.py` — 终端接口（`shixi2 list/image/video/worker`）
- `src/shixi2/config.py` — 类别、方案与桌面默认阈值加载，worker 与 CLI 共用
- `src/shixi2/drawing.py` — 导出图片/视频的绘制与编码
- `config/classes.yaml` — 9 类唯一来源；`config/schemes.yaml` — 方案参数与模型展示信息

### worker 协议

stdin/stdout 逐行 JSON（NDJSON），stdout 只输出协议，日志一律 stderr（落到 `runs/ui/worker.log`）。启动后先发 `ready`（类别、方案、可用性、中文字体），之后按任务发 `progress` / `result` / `video` / `exported` / `done` / `error`；`cancel` 可随时中断当前任务，进程保持可用。

推理固定以 `conf=0.02` 为下限返回全部框（每方案 `max_det` 默认 300）。前端阈值滑杆与类别复选只做过滤和重绘，不触发重推理；导出时把当前阈值/类别传给 worker。检测结果按 `(方案, 文件)` 缓存在 worker 内，导出复用缓存，缓存缺失才重新推理。

### 交互与导出

- 图片：导入后点“开始检测”，拖阈值、勾类别即时生效；滚轮缩放、拖拽平移。
- 视频：按步长（1/2/5/10 帧）抽帧推理，播放时按时间叠加框；点结果表行跳帧。
- 导出：工具栏的“导出”菜单列出 CSV、标注图片、带框视频；每个动作会显示是否可用及原因（未导入、模型缺失、检测进行中、当前筛选无结果）。CSV（UTF-8 BOM，Excel 直接可读）使用当前筛选结果；标注图片（JPG，中文标签）和带框视频（H.264，尽量复制原音频）会把当前阈值/类别传给 worker，复用已检测结果，缺失时才重新推理。
- 取消：任务中途取消后 worker 继续可用；worker 意外退出可在日志弹窗里重启。

### 已知限制

- Linux 上完整验证；Windows 已做代码层适配（venv 路径、字体、ffmpeg 降级），建议在 Windows 上按「Windows」一节跑一遍界面流程确认。未做安装包。
- 没有多目标跟踪：视频叠加显示最近一个抽样帧的框。
- 仓库不含演示视频，需自备真实道路视频或用标注帧合成。
- `beforeDevCommand` / `beforeBuildCommand` 使用对象形式并指定 `cwd: ".."`：Tauri 默认以 `ui/` 为 hook 的工作目录，加 `cwd` 后脚本仍在仓库根执行，命令本身保持 `pnpm --dir ui dev` / `pnpm --dir ui build`。

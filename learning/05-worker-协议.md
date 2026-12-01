# 05 worker 协议：一个不会随便死的常驻进程

主要文件：`src/shixi2/worker.py`（527 行）、`src/shixi2/drawing.py`（166 行）。配套实验：04。

## 这课解决什么问题

桌面端要反复检测图片、播视频、导出结果。如果每次点击都 `python detect.py` 起一个新进程，模型要重新加载，ONNX Runtime 要重新初始化，几百毫秒就没了。`worker.py` 的做法是：启动一次，常驻，用 stdin/stdout 收发 NDJSON，模型和结果缓存都留在内存里。

这条设计还解决了一个更难的问题：**推理是阻塞的，但用户随时可能点取消、换文件、关窗口。** 单线程读 stdin 会卡在推理里，收不到新指令。worker 用“读线程 + 任务队列 + 取消事件”把这两件事拆开。

## 协议长什么样

stdin 一行一个 JSON 请求，stdout 一行一个 JSON 事件。stdout 只准出现协议，日志全部走 stderr（`worker.py:474-475`）：

```python
out = sys.stdout
sys.stdout = sys.stderr  # 库里任何 print 都不能污染协议
```

请求的公共字段是 `id` 和 `op`：

| op | 额外字段 | 作用 |
|---|---|---|
| `predict_images` | `files`, `scheme` | 逐张推理 |
| `predict_video` | `path`, `scheme`, `step` | 按步长抽帧推理 |
| `export_images` | `files`, `scheme`, `conf`, `classes`, `out_dir` | 画框写 JPG |
| `export_video` | `path`, `scheme`, `conf`, `classes`, `step`, `out` | 编码带框视频 |
| `cancel` | `target`（可省略） | 取消指定任务或当前任务 |
| `ping` | 无 | 探活 |

事件类型：

| event | 关键字段 | 什么时候发 |
|---|---|---|
| `ready` | `classes`, `schemes`, `font`, `ffmpeg` | 启动后第一条 |
| `progress` | `done`, `total`, `file`, `ms` | 每张图、每约 2% 视频帧 |
| `result` | `file`, `scheme`, `w`, `h`, `ms`, `dets` | 单张图片完成 |
| `video` | `video`（fps/宽高/帧数/step）, `frames` | 视频推理完成 |
| `exported` | `path`, `count` | 导出完成 |
| `done` | `cancelled`, `elapsed_ms` | 任务结束（成功或取消） |
| `error` | `id`, `message` | 任务级错误 |
| `pong` | `id` | 回复 ping |

前端 `ui/src/types.ts` 是这张表的 TypeScript 镜像。改协议时两边要一起改，否则 Rust 会把字段原样转发、前端却读不到。

## 启动：先加载配置，再宣告就绪

`main()`（`worker.py:468-493`）做四件事：解析 `--config`/`--root`、把 stdout 换成 stderr、构造 `Worker`、发 `ready`。构造失败会往原始 stdout 写一条 `{"event":"error","id":null}` 再退出 1，让界面能显示“配置加载失败”，而不是一个静默死掉的进程。

`Worker.__init__`（`worker.py:76-89`）持有：

- `classes`：9 类，颜色按 `id % len(COLORS)` 分配（`:106`）。
- `schemes`：从 `config/schemes.yaml` 读模型与切片几何，模型路径转绝对路径，顺手检查文件是否存在（`available`、`reason`）。默认阈值和 `max_det` 从 `config/frozen.yaml` 的 `inference.conf_app_*` 读；模型缺失不抛异常，界面显示黄色提示即可。
- `detectors`：`(模型绝对路径, imgsz)` → `Detector`，懒加载。
- `image_cache` / `video_cache`：`OrderedDict`，上限 4000 条（`CACHE_LIMIT`）。
- `tasks` 队列、`cancel_event`、`cancelled_ids`、`current_id`。

`ready_payload()`（`:142-152`）把 `model_abs` 去掉再发给前端，避免泄露本机路径。实验 04 里看到的 9 类、3 个方案、字体、ffmpeg 就是它。

## 并发模型：读线程 + 队列 + 取消事件

`run()`（`:186-216`）先起一个 daemon 读线程，然后死循环取任务：

```python
threading.Thread(target=self._read_stdin, daemon=True).start()
while True:
    task = self.tasks.get()
    if task is None:
        break
    ...
    self._dispatch(task)
```

`_read_stdin`（`:160-184`）只做解析和分流：`cancel` 不进队列，直接处理；其余请求进 `tasks`。stdin 读到 EOF 时塞一个 `None`，主循环收到就退出。

取消的细节值得逐行看：

- `cancel` 不带 `target` 时，`cancel_event.set()`，当前任务在下一个检查点抛 `Cancelled`。
- 带 `target` 时，把 id 加进 `cancelled_ids`；如果正是当前任务，也 set 事件。
- 任务开始前先检查 `already`：如果请求还没开始就被取消，直接回一条 `done(cancelled=True)`，不浪费算力。
- 每个任务结束（成功、取消、报错）都清 `cancel_event`，避免误伤下一个任务。

任务里的检查点分布在：每张图循环开头（`:349`）、视频每帧（`:308`）、导出图片每张（`:390`）、导出视频每帧（`:436`）。取消不是杀线程，是协作式退出，所以文件句柄和视频 sink 能在 `finally` 里清理。

## 单张图：缓存、推理、结果

`_image_result`（`:263-285`）是图片路径的核心：

```python
cache_key = (scheme["key"], file)
cached = self.image_cache.get(cache_key)
if cached is not None: ... return cached
image = _read_image(file)
...
dets = self._infer(detector, scheme, image)
payload = {"w": width, "h": height, "ms": ..., "mode": "tiled" if scheme["tile"] else "single",
           "dets": _sort_dets([det.as_dict() for det in dets])}
```

- 缓存键是 `(方案, 文件)`，不是只有文件。切方案会重新推理，切回来直接命中。
- `_infer`（`:253-258`）如果方案有 `tile` 就走 `predict_tiled`，否则整图；两者都用 `DETECT_FLOOR=0.02` 作为下限，返回所有低分框。
- `as_dict()` 把坐标保留 2 位小数、分数保留 5 位，减少 JSON 体积。
- LRU 用 `move_to_end` + `popitem(last=False)`，4000 条是条数上限，不是内存字节数。一张 1920×1080 的图如果有几百个低分框，单条 JSON 也不小；这是用内存换响应速度的取舍。

`_predict_images`（`:340-364`）对每个文件单独 try/except：某张图读失败，只在它的 `result` 里带 `error`，整批继续。这是“单文件失败不影响整批”的落地。

## 视频：抽帧、进度、缓存

`_video_result`（`:287-336`）按 `step` 抽帧：只有 `index % step == 0` 的帧做推理，其余帧跳过。`frames` 列表里每项是 `{frame, t, ms, dets}`，`t = index / fps`。

进度不是每帧都发，`report_every = max(1, (total or 300) // 50)`（`:305`），大约 2% 一条，避免刷屏。缓存键是 `(方案, 路径)`，但还会检查 `cached["video"]["step"] == step`：步长变了就重算。

视频导出（`:411-465`）复用这份缓存：`by_frame = {frame["frame"]: frame["dets"]}`，再逐帧读原视频，遇到抽样帧就更新 `current`，其余帧沿用上一帧的框。README 里写的“没有多目标跟踪，视频叠加显示最近一个抽样帧的框”就是指这个行为。它不是跟踪，只是保持显示。

`VideoSink`（`drawing.py:106-166`）优先把原始 BGR 帧通过管道喂给 ffmpeg，编 H.264；源视频有音频就 `-c:a copy` 直接复制。没有 ffmpeg 时退回 `cv2.VideoWriter`（mp4v）。`abort()` 会在取消时杀掉 ffmpeg 并删掉半成品，避免留下损坏文件。

## 画框：Pillow 负责中文，ffmpeg 负责编码

`draw_detections`（`drawing.py:57-88`）把 BGR 转 RGB 交给 Pillow，因为 OpenCV 的 `putText` 不支持中文。线宽和字号都按短边比例算（`short * 0.0035`、`short * 0.019`），保证 4K 图和 720p 图上视觉粗细一致。字体先查一组常见路径（`:14-23`），用 `lru_cache` 缓存，找不到就退回默认字体，框照画，中文可能变方框。

## 失败边界

`run()` 把异常分三层（`:199-216`）：

- `Cancelled`：回 `done(cancelled=True)`，进程继续。
- `JobError`：可预期的业务错误（模型缺失、文件读不了、方案不存在），回 `error`，进程继续。
- 其他 `Exception`：打印 traceback 到 stderr，回 `error`，进程继续。注释写得很直白：“不让任何异常杀死常驻进程”。

进程真的死了怎么办？Rust 的读线程会收到 EOF，发 `worker-error` 事件；界面日志弹窗里有“重启 worker”按钮，调 `restart_worker` 重新拉起。第 06 课讲这条链。

## 做实验

```bash
.venv/bin/python learning/labs/04_worker_ping.py
```

重点看四行：`ready`、`pong`、缺模型时的 `error`、error 之后仍然 `pong`。最后关 stdin，退出码 0。你还可以把脚本里的 `predict_images` 换成 `export_images`，观察它同样先检查方案可用性。

## 常见坑

- 在 worker 里随手 `print()`，会混进 stdout，把协议行弄坏。所有日志必须 stderr。
- 取消只设事件，不在循环里检查，任务会跑完才停。
- 缓存键漏了方案，切方案后拿到旧结果。
- 视频缓存只按路径不按 step，换了步长还在用旧帧。
- `_video_result` 里 `capture.release()` 放在 `finally`，取消时也要释放，否则文件句柄泄漏。
- 导出图片的 `conf`/`classes` 是当前界面筛选值，不是方案默认值；传错会导出和屏幕不一致的结果。

## 小练习

1. 画出一次 `cancel` 的完整路径：前端按钮 → Tauri 命令 → stdin → 读线程 → `cancel_event` → 推理循环检查点 → `done`。
2. 为什么 `cancel` 不放进 `tasks` 队列？如果放进去，取消一个长任务会发生什么？
3. 把 `CACHE_LIMIT` 改成 10，连续检测 20 张图再切回第 1 张，会发生什么？怎么验证？
4. 视频 `step=5` 时，导出视频里第 1、2、3、4 帧的框来自哪一帧？这是 bug 还是取舍？
5. 如果模型输出里有很多 0.02～0.05 的框，缓存会变大。有哪些办法控制内存？各自代价是什么？

下一课：[06 Rust 宿主](06-Rust-宿主.md)

# 06 Rust 宿主：进程、事件和文件都归它管

主要文件：`src-tauri/src/lib.rs`、`worker.rs`、`commands.rs`、`project.rs`。

## 这课解决什么问题

Tauri 应用里有两个世界：WebView 里的 React，和外面的操作系统。Rust 层站在中间，负责三件事：

1. 找到仓库根和 Python 解释器，把 worker 拉起来。
2. 把 worker 的 stdout 一行行读出来，转成 Tauri 事件发给前端。
3. 处理文件对话框、任务编号、CSV 写入、日志读取这些“前端不该直接碰系统”的事。

推理一行都不在 Rust 里做。这个边界让 Python 侧的训练、评测、桌面端共用 `engine.py`，避免两套实现数字对不上。

## 状态：一张全局表

`WorkerState`（`worker.rs:17-26`）由 Tauri 的 `manage` 托管，所有命令通过 `State<'_, WorkerState>` 拿：

| 字段 | 类型 | 作用 |
|---|---|---|
| `child` | `Mutex<Option<Child>>` | 子进程句柄，重启/退出时 kill |
| `stdin` | `Mutex<Option<ChildStdin>>` | 往 worker 写请求 |
| `ready` | `Mutex<Option<Value>>` | 最近一次 `ready` 事件，供前端启动时补拉 |
| `error` | `Mutex<Option<String>>` | 进程级错误，界面显示在顶部 |
| `busy` | `Mutex<Option<u64>>` | 当前任务 id，保证同时只有一个任务 |
| `log_path` | `Mutex<PathBuf>` | `runs/ui/worker.log` |
| `next_id` | `AtomicU64` | 任务 id 自增 |
| `generation` | `AtomicU64` | 进程代次，防止旧读线程污染新进程 |

为什么 `ready` 要存一份？前端 React 挂载和 worker 启动是并行的。如果 `ready` 事件先到、监听器还没注册，事件就丢了。前端启动时先调 `get_worker_state` 补拉一次，再监听后续事件，两条路都覆盖。

## 启动：先杀旧的，再拉新的

`start()`（`worker.rs:44-92`）按顺序做：

1. `shutdown(state)`，把旧进程杀掉，`generation` 加一。
2. `project::find_root()` 找仓库根，创建 `runs/ui/`，打开 `worker.log`。
3. `project::python_path()` 优先 `.venv/bin/python`，没有就 `python3`。
4. `Command::new(python)`：`current_dir(root)`、`PYTHONPATH=src`、`PYTHONUNBUFFERED=1`、参数 `-m shixi2.worker --config config/schemes.yaml --root <root>`。
5. stdin/stdout 接管，**stderr 直接重定向到日志文件**。Python 侧的 `_log` 全走 stderr，所以日志和协议天然分离。
6. 起一个读线程 `read_loop(app, stdout, generation)`。

`generation` 是这里最容易被忽略的一行。假设旧 worker 卡在退出过程中，它的读线程还在读 stdout；新 worker 已经启动。旧线程读到 EOF 后如果直接清 `ready`、发 `worker-error`，就会把新进程的状态踩掉。所以读线程和 `handle_message` 都先比较 `generation`（`:132`、`:148`），代次不匹配就直接返回。

## 读循环：把一行 JSON 变成事件

`read_loop`（`:115-144`）用 `BufReader::lines()` 逐行读，`serde_json::from_str` 解析，失败只打 stderr，不崩。读到 EOF 时：

```rust
if state.generation.load(Ordering::SeqCst) != generation { return; }
*state.ready.lock().unwrap() = None;
*state.busy.lock().unwrap() = None;
let message = state.error...unwrap_or_else(|| "Python worker 已退出".to_string());
app.emit("worker-error", json!({ "message": message }))
```

`handle_message`（`:146-194`）是事件映射表：

| worker 事件 | Tauri 事件 | 额外动作 |
|---|---|---|
| `ready` | `worker-ready` | 存进 `state.ready`，清空 `error` |
| `progress` | `job-progress` | 无 |
| `result` | `job-result` | 无 |
| `video` | `job-video` | 无 |
| `exported` | `export-done` | 无 |
| `done` | `job-done` | 清空 `busy` |
| `error` | `job-error` | 有 id 且等于 busy 时清 busy；无 id 时记到 `error` |
| `pong` | 无 | 忽略 |

Rust 不做业务判断，只转发和记账。这样新增事件时，Rust 改动很小。

## 命令层：谁在什么时候能发请求

`commands.rs` 里的命令由前端 `invoke` 调用，列在 `lib.rs:25-39` 的 `invoke_handler` 里。核心约束是 `claim`（`:28-43`）：

```rust
if state.ready.lock().unwrap().is_none() { return Err(...); }
let mut busy = state.busy.lock().unwrap();
if busy.is_some() { return Err("已有任务在运行，先取消再..."); }
*busy = Some(id);
```

- worker 没就绪，直接拒绝。
- 已有任务，拒绝并提示先取消。前端按钮虽然会禁用，但命令层仍然要兜底，因为事件和界面状态可能短暂不同步。
- `send_or_release`（`:45-51`）在写 stdin 失败时把 `busy` 清掉，避免“任务没发出去但界面永远转圈”。

`cancel_job`（`:91-98`）不 claim，只取当前 busy 的 id，发 `{"op":"cancel","target":id}`。取消本身不是新任务。

`export_csv`（`:146-171`）直接写文件：先写 UTF-8 BOM（`EF BB BF`），再用 `csv` crate 写表头和数据。BOM 是为了 Excel 直接打开不乱码。导出的图片和视频不在这里写，还是交给 worker，因为要画框和编码。

文件对话框（`:194-237`）都用 `blocking_pick_*`。这些命令是同步的；Tauri 官方建议耗时工作改用 async，避免界面卡住（[Calling Rust from the Frontend](https://v2.tauri.app/develop/calling-rust/)）。系统文件对话框本身由窗口管理器处理，短暂阻塞可以接受；如果以后在命令里做长计算，应该改成 async 或 `spawn_blocking`。

## 找根目录：为什么不能只信 cwd

`project.rs:5-32` 的 `find_root` 先看 `SHIXI2_ROOT` 环境变量，再分别从当前工作目录和可执行文件所在目录向上找，命中条件是同时存在 `pyproject.toml` 和 `src/shixi2/worker.py`。

原因：`cargo tauri dev` 时 cwd 可能是仓库根，也可能是 `src-tauri/`；打包后 exe 在 `target/debug/` 下。只信 cwd 会在某一种启动方式下找不到 Python 代码。找不到就报错，并提示可以设 `SHIXI2_ROOT`。

`python_path`（`:38-44`）只认 `.venv/bin/python` 和 `python3`，没有做 Windows 分支。README 已经写明只在 Linux 验证过，这是已知平台限制。

## 退出：别把子进程留下

`lib.rs:42-47` 监听 `RunEvent::Exit`，调 `worker::shutdown`：generation 加一、清 stdin、kill 子进程、wait。如果漏掉这一步，关窗口后 worker 可能变成孤儿进程，继续占着模型内存。

## 常见坑

- 在持有 `busy` 锁时调用 `worker::send`，而 send 又去锁 `stdin`，两个锁的顺序在别处反过来就会死锁。现在的写法是先拿 busy、放掉，再 send（`claim` 返回后锁已释放）。
- `send` 失败只清 busy，不重启进程；如果 stdin 管道真的断了，要靠读线程的 EOF 走 `worker-error` 和“重启 worker”。
- `generation` 只在 start/shutdown 时加，读线程捕获的是启动时的值。改这里要同时改 `handle_message`，否则旧事件会漏进来。
- 日志文件用 `File::create`，每次启动覆盖。想保留历史得自己改追加模式。
- 同步命令里做长时间阻塞（比如大 CSV）会占用命令线程池，当前数据量下没问题，数据量大了要改异步。

## 小练习

1. 顺着 `start_images_job` 走一遍：前端 `invoke` → `claim` → `send` → worker → `result` → `handle_message` → `job-result`。写出每一步的线程。
2. 如果去掉 `generation` 比较，连续点两次“重启 worker”可能出什么错？构造一个时序。
3. `get_worker_state` 返回 `ready/error/busy` 三个字段。前端为什么还需要监听 `worker-ready`？只靠启动时补拉行不行？
4. `cancel_job` 里 `next_id` 生成的 id 和目标任务 id 不同。worker 怎么知道要取消谁？（看 `worker.py:172-182`）
5. 把 CSV 的 BOM 去掉，用 Excel 打开中文会怎样？用文本编辑器呢？

下一课：[07 前端数据流](07-前端数据流.md)

use std::{
    fs::File,
    io::{BufRead, BufReader, Write},
    path::PathBuf,
    process::{Child, ChildStdin, Command, Stdio},
    sync::{
        atomic::{AtomicU64, Ordering},
        Mutex,
    },
};

use serde_json::{json, Value};
use tauri::{AppHandle, Emitter, Manager};

use crate::project;

pub struct WorkerState {
    pub child: Mutex<Option<Child>>,
    pub stdin: Mutex<Option<ChildStdin>>,
    pub ready: Mutex<Option<Value>>,
    pub error: Mutex<Option<String>>,
    pub busy: Mutex<Option<u64>>,
    pub log_path: Mutex<PathBuf>,
    pub next_id: AtomicU64,
    pub generation: AtomicU64,
}

impl Default for WorkerState {
    fn default() -> Self {
        Self {
            child: Mutex::new(None),
            stdin: Mutex::new(None),
            ready: Mutex::new(None),
            error: Mutex::new(None),
            busy: Mutex::new(None),
            log_path: Mutex::new(PathBuf::new()),
            next_id: AtomicU64::new(0),
            generation: AtomicU64::new(0),
        }
    }
}

/// 拉起常驻 worker。旧的子进程会先结束，旧读线程的 generation 随之失效。
pub fn start(app: &AppHandle, state: &WorkerState) -> Result<(), String> {
    shutdown(state);

    let root = project::find_root()?;
    let log_dir = root.join("runs/ui");
    std::fs::create_dir_all(&log_dir)
        .map_err(|err| format!("无法创建目录 {}：{err}", log_dir.display()))?;
    let log_path = log_dir.join("worker.log");
    let mut log = File::create(&log_path)
        .map_err(|err| format!("无法写入日志 {}：{err}", log_path.display()))?;
    let python = project::python_path(&root);
    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let _ = writeln!(log, "# {stamp} root={} python={}", root.display(), python.display());

    let generation = state.generation.fetch_add(1, Ordering::SeqCst) + 1;

    let mut child = Command::new(&python)
        .current_dir(&root)
        .env("PYTHONPATH", root.join("src"))
        .env("PYTHONUNBUFFERED", "1")
        .args(["-m", "shixi2.worker", "--config", "config/schemes.yaml", "--root"])
        .arg(&root)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::from(log))
        .spawn()
        .map_err(|err| {
            format!(
                "无法启动 Python worker（{}）：{err}\n提示：确认 .venv 已安装依赖（Windows 下为 .venv\\Scripts），或系统存在 python",
                python.display()
            )
        })?;

    let stdin = child.stdin.take();
    let stdout = child.stdout.take();
    *state.child.lock().unwrap() = Some(child);
    *state.stdin.lock().unwrap() = stdin;
    *state.ready.lock().unwrap() = None;
    *state.error.lock().unwrap() = None;
    *state.busy.lock().unwrap() = None;
    *state.log_path.lock().unwrap() = log_path;

    let app_handle = app.clone();
    std::thread::spawn(move || read_loop(app_handle, stdout, generation));
    Ok(())
}

pub fn shutdown(state: &WorkerState) {
    state.generation.fetch_add(1, Ordering::SeqCst);
    *state.stdin.lock().unwrap() = None;
    if let Some(mut child) = state.child.lock().unwrap().take() {
        let _ = child.kill();
        let _ = child.wait();
    }
    *state.ready.lock().unwrap() = None;
    *state.busy.lock().unwrap() = None;
}

pub fn send(state: &WorkerState, payload: Value) -> Result<(), String> {
    let mut guard = state.stdin.lock().unwrap();
    let Some(stdin) = guard.as_mut() else {
        return Err("worker 未启动".to_string());
    };
    let line = serde_json::to_string(&payload).map_err(|err| err.to_string())?;
    writeln!(stdin, "{line}").map_err(|err| format!("写入 worker 失败：{err}"))?;
    stdin.flush().map_err(|err| format!("写入 worker 失败：{err}"))
}

fn read_loop(app: AppHandle, stdout: Option<std::process::ChildStdout>, generation: u64) {
    let Some(stdout) = stdout else {
        return;
    };
    for line in BufReader::new(stdout).lines() {
        let Ok(line) = line else { break };
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        match serde_json::from_str::<Value>(line) {
            Ok(value) => handle_message(&app, value, generation),
            Err(err) => eprintln!("worker 输出不是合法 JSON：{err}"),
        }
    }

    let state = app.state::<WorkerState>();
    if state.generation.load(Ordering::SeqCst) != generation {
        return;
    }
    *state.ready.lock().unwrap() = None;
    *state.busy.lock().unwrap() = None;
    let message = state
        .error
        .lock()
        .unwrap()
        .clone()
        .unwrap_or_else(|| "Python worker 已退出".to_string());
    let _ = app.emit("worker-error", json!({ "message": message }));
}

fn handle_message(app: &AppHandle, value: Value, generation: u64) {
    let state = app.state::<WorkerState>();
    if state.generation.load(Ordering::SeqCst) != generation {
        return;
    }
    let event = value.get("event").and_then(Value::as_str).unwrap_or("");

    match event {
        "ready" => {
            *state.ready.lock().unwrap() = Some(value.clone());
            *state.error.lock().unwrap() = None;
            let _ = app.emit("worker-ready", value);
        }
        "progress" => {
            let _ = app.emit("job-progress", value);
        }
        "result" => {
            let _ = app.emit("job-result", value);
        }
        "video" => {
            let _ = app.emit("job-video", value);
        }
        "exported" => {
            let _ = app.emit("export-done", value);
        }
        "done" => {
            *state.busy.lock().unwrap() = None;
            let _ = app.emit("job-done", value);
        }
        "error" => {
            let id = value.get("id").and_then(Value::as_u64);
            match id {
                Some(id) => {
                    let mut busy = state.busy.lock().unwrap();
                    if *busy == Some(id) {
                        *busy = None;
                    }
                }
                None => {
                    if let Some(message) = value.get("message").and_then(Value::as_str) {
                        *state.error.lock().unwrap() = Some(message.to_string());
                    }
                }
            }
            let _ = app.emit("job-error", value);
        }
        "pong" => {}
        other => eprintln!("未知 worker 事件：{other}"),
    }
}

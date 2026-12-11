use std::{
    fs::File,
    io::Write,
    path::PathBuf,
    sync::atomic::Ordering,
};

use serde_json::{json, Value};
use tauri::{AppHandle, Manager, State, WebviewWindow};
use tauri_plugin_dialog::{DialogExt, FilePath};

use crate::worker::{self, WorkerState};

#[tauri::command]
pub fn get_worker_state(state: State<'_, WorkerState>) -> Value {
    json!({
        "ready": state.ready.lock().unwrap().clone(),
        "error": state.error.lock().unwrap().clone(),
        "busy": *state.busy.lock().unwrap(),
    })
}

#[tauri::command]
pub fn restart_worker(app: AppHandle, state: State<'_, WorkerState>) -> Result<(), String> {
    worker::start(&app, &state)
}

fn claim(state: &WorkerState, id: u64, action: &str) -> Result<(), String> {
    if state.ready.lock().unwrap().is_none() {
        return Err(state
            .error
            .lock()
            .unwrap()
            .clone()
            .unwrap_or_else(|| "worker 尚未就绪".to_string()));
    }
    let mut busy = state.busy.lock().unwrap();
    if busy.is_some() {
        return Err(format!("已有任务在运行，先取消再{action}"));
    }
    *busy = Some(id);
    Ok(())
}

fn send_or_release(state: &WorkerState, payload: Value) -> Result<(), String> {
    if let Err(err) = worker::send(state, payload) {
        *state.busy.lock().unwrap() = None;
        return Err(err);
    }
    Ok(())
}

fn next_id(state: &WorkerState) -> u64 {
    state.next_id.fetch_add(1, Ordering::SeqCst) + 1
}

#[tauri::command]
pub fn start_images_job(
    state: State<'_, WorkerState>,
    files: Vec<String>,
    scheme: String,
) -> Result<u64, String> {
    if files.is_empty() {
        return Err("没有待检测的图片".to_string());
    }
    let id = next_id(&state);
    claim(&state, id, "开始新任务")?;
    send_or_release(
        &state,
        json!({ "id": id, "op": "predict_images", "files": files, "scheme": scheme }),
    )?;
    Ok(id)
}

#[tauri::command]
pub fn start_video_job(
    state: State<'_, WorkerState>,
    path: String,
    scheme: String,
    step: u32,
) -> Result<u64, String> {
    let id = next_id(&state);
    claim(&state, id, "开始新任务")?;
    send_or_release(
        &state,
        json!({ "id": id, "op": "predict_video", "path": path, "scheme": scheme, "step": step }),
    )?;
    Ok(id)
}

#[tauri::command]
pub fn cancel_job(state: State<'_, WorkerState>) -> Result<(), String> {
    let Some(target) = *state.busy.lock().unwrap() else {
        return Ok(());
    };
    let id = next_id(&state);
    worker::send(&state, json!({ "id": id, "op": "cancel", "target": target }))
}

#[tauri::command]
pub fn export_images(
    state: State<'_, WorkerState>,
    files: Vec<String>,
    scheme: String,
    conf: f64,
    classes: Vec<i64>,
    out_dir: String,
) -> Result<u64, String> {
    if files.is_empty() {
        return Err("没有可导出的图片".to_string());
    }
    let id = next_id(&state);
    claim(&state, id, "导出图片")?;
    send_or_release(
        &state,
        json!({
            "id": id, "op": "export_images", "files": files, "scheme": scheme,
            "conf": conf, "classes": classes, "out_dir": out_dir
        }),
    )?;
    Ok(id)
}

#[tauri::command]
pub fn export_video(
    state: State<'_, WorkerState>,
    path: String,
    scheme: String,
    conf: f64,
    classes: Vec<i64>,
    step: u32,
    out: String,
) -> Result<u64, String> {
    let id = next_id(&state);
    claim(&state, id, "导出视频")?;
    send_or_release(
        &state,
        json!({
            "id": id, "op": "export_video", "path": path, "scheme": scheme,
            "conf": conf, "classes": classes, "step": step, "out": out
        }),
    )?;
    Ok(id)
}

#[tauri::command]
pub fn export_csv(
    path: String,
    header: Vec<String>,
    rows: Vec<Vec<String>>,
) -> Result<String, String> {
    let path = PathBuf::from(path);
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|err| format!("无法创建目录 {}：{err}", parent.display()))?;
        }
    }
    let mut file = File::create(&path)
        .map_err(|err| format!("无法写入 {}：{err}", path.display()))?;
    file.write_all(&[0xEF, 0xBB, 0xBF])
        .map_err(|err| format!("写入失败：{err}"))?;

    let mut writer = csv::WriterBuilder::new().from_writer(file);
    writer.write_record(&header).map_err(|err| err.to_string())?;
    for row in rows {
        writer.write_record(&row).map_err(|err| err.to_string())?;
    }
    writer.flush().map_err(|err| err.to_string())?;
    Ok(path.to_string_lossy().to_string())
}

#[tauri::command]
pub fn read_worker_log(state: State<'_, WorkerState>) -> String {
    let path = state.log_path.lock().unwrap().clone();
    if path.as_os_str().is_empty() {
        return "日志路径未知".to_string();
    }
    match std::fs::read_to_string(&path) {
        Ok(text) => {
            let lines: Vec<&str> = text.lines().collect();
            lines[lines.len().saturating_sub(200)..].join("\n")
        }
        Err(err) => format!("读取日志失败（{}）：{err}", path.display()),
    }
}

fn file_path_string(file: FilePath) -> Option<String> {
    file.into_path()
        .ok()
        .map(|path| path.to_string_lossy().to_string())
}

/// 让前端 `convertFileSrc` 能读取选中的文件，不依赖 assetProtocol 的静态 scope。
fn allow_asset(window: &WebviewWindow, path: &str) {
    let _ = window.asset_protocol_scope().allow_file(path);
}

#[tauri::command]
pub fn allow_assets(window: WebviewWindow, paths: Vec<String>) {
    for path in paths {
        allow_asset(&window, &path);
    }
}

#[tauri::command(async)]
pub fn pick_images(window: WebviewWindow) -> Vec<String> {
    let files: Vec<String> = window
        .dialog()
        .file()
        .set_parent(&window)
        .add_filter("图片", &["jpg", "jpeg", "png", "bmp", "webp", "tif", "tiff"])
        .blocking_pick_files()
        .unwrap_or_default()
        .into_iter()
        .filter_map(file_path_string)
        .collect();
    for file in &files {
        allow_asset(&window, file);
    }
    files
}

#[tauri::command(async)]
pub fn pick_video(window: WebviewWindow) -> Option<String> {
    let file = window
        .dialog()
        .file()
        .set_parent(&window)
        .add_filter("视频", &["mp4", "mov", "mkv", "avi", "webm", "m4v"])
        .blocking_pick_file()
        .and_then(file_path_string);
    if let Some(path) = &file {
        allow_asset(&window, path);
    }
    file
}

#[tauri::command(async)]
pub fn pick_model(window: WebviewWindow) -> Option<String> {
    let file = window
        .dialog()
        .file()
        .set_parent(&window)
        .add_filter("ONNX 模型", &["onnx"])
        .blocking_pick_file()
        .and_then(file_path_string);
    if let Some(path) = &file {
        allow_asset(&window, path);
    }
    file
}

#[tauri::command]
pub fn register_custom_model(
    state: State<'_, WorkerState>,
    path: String,
    imgsz: Option<u32>,
    tile: Option<u32>,
    overlap: Option<f64>,
    full_pass: Option<bool>,
    conf: Option<f64>,
    max_det: Option<u32>,
    nms_iou: Option<f64>,
) -> Result<u64, String> {
    let id = next_id(&state);
    claim(&state, id, "加载自定义模型")?;
    send_or_release(
        &state,
        json!({
            "id": id, "op": "add_custom_scheme", "path": path,
            "imgsz": imgsz, "tile": tile, "overlap": overlap,
            "full_pass": full_pass, "conf": conf, "max_det": max_det,
            "nms_iou": nms_iou
        }),
    )?;
    Ok(id)
}

#[tauri::command(async)]
pub fn pick_directory(window: WebviewWindow) -> Option<String> {
    window
        .dialog()
        .file()
        .set_parent(&window)
        .blocking_pick_folder()
        .and_then(file_path_string)
}

#[tauri::command(async)]
pub fn pick_save_path(
    window: WebviewWindow,
    default_name: String,
    filter_name: String,
    extensions: Vec<String>,
) -> Option<String> {
    let exts: Vec<&str> = extensions.iter().map(String::as_str).collect();
    window
        .dialog()
        .file()
        .set_parent(&window)
        .set_file_name(&default_name)
        .add_filter(&filter_name, &exts)
        .blocking_save_file()
        .and_then(file_path_string)
}

mod commands;
mod project;
mod worker;

use tauri::Manager;

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .manage(worker::WorkerState::default())
        .setup(|app| {
            let handle = app.handle().clone();
            let state = app.state::<worker::WorkerState>();
            if let Err(err) = worker::start(&handle, &state) {
                *state.error.lock().unwrap() = Some(err.clone());
                let _ = tauri::Emitter::emit(
                    &handle,
                    "worker-error",
                    serde_json::json!({ "message": err }),
                );
            }
            Ok(())
        })
        .invoke_handler(tauri::generate_handler![
            commands::get_worker_state,
            commands::restart_worker,
            commands::start_images_job,
            commands::start_video_job,
            commands::cancel_job,
            commands::export_images,
            commands::export_video,
            commands::export_csv,
            commands::read_worker_log,
            commands::pick_images,
            commands::pick_video,
            commands::pick_model,
            commands::register_custom_model,
            commands::pick_directory,
            commands::pick_save_path,
            commands::allow_assets
        ])
        .build(tauri::generate_context!())
        .expect("构建 Tauri 应用失败")
        .run(|app, event| {
            if let tauri::RunEvent::Exit = event {
                let state = app.state::<worker::WorkerState>();
                worker::shutdown(&state);
            }
        });
}

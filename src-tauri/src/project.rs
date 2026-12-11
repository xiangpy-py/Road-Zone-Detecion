use std::path::{Path, PathBuf};

/// 仓库根：`cargo tauri dev` 时 cwd 可能是仓库根或 src-tauri，exe 在 target/debug 下，
/// 两种起点都向上找 pyproject.toml + src/shixi2/worker.py。
pub fn find_root() -> Result<PathBuf, String> {
    if let Ok(value) = std::env::var("SHIXI2_ROOT") {
        let path = PathBuf::from(value);
        if is_root(&path) {
            return Ok(path);
        }
    }

    let mut starts: Vec<PathBuf> = Vec::new();
    if let Ok(cwd) = std::env::current_dir() {
        starts.push(cwd);
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(parent) = exe.parent() {
            starts.push(parent.to_path_buf());
        }
    }

    for start in starts {
        for dir in start.ancestors() {
            if is_root(dir) {
                return Ok(dir.to_path_buf());
            }
        }
    }

    Err("找不到仓库根目录（需要 pyproject.toml 与 src/shixi2/worker.py），可设置 SHIXI2_ROOT".to_string())
}

fn is_root(dir: &Path) -> bool {
    dir.join("pyproject.toml").is_file() && dir.join("src/shixi2/worker.py").is_file()
}

pub fn python_path(root: &Path) -> PathBuf {
    let venv = if cfg!(windows) {
        root.join(".venv/Scripts/python.exe")
    } else {
        root.join(".venv/bin/python")
    };
    if venv.is_file() {
        venv
    } else if cfg!(windows) {
        PathBuf::from("python")
    } else {
        PathBuf::from("python3")
    }
}

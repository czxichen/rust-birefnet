//! Native macOS file/folder pickers via `osascript`.
//!
//! Using the system dialog keeps the UI dependency-free (no `rfd` / AppKit
//! plumbing) and always returns a real POSIX path.

use std::path::PathBuf;
use std::process::Command;

fn escape(s: &str) -> String {
    s.replace('\\', "\\\\").replace('"', "\\\"")
}

fn run(script: &str) -> Option<PathBuf> {
    let out = Command::new("osascript").arg("-e").arg(script).output().ok()?;
    if !out.status.success() {
        return None; // user cancelled
    }
    let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
    if s.is_empty() {
        None
    } else {
        Some(PathBuf::from(s))
    }
}

pub fn choose_folder(prompt: &str) -> Option<PathBuf> {
    run(&format!(
        "POSIX path of (choose folder with prompt \"{}\")",
        escape(prompt)
    ))
}

pub fn choose_media_file() -> Option<PathBuf> {
    run(
        "POSIX path of (choose file with prompt \"选择图片或视频\" of type {\"public.image\", \"public.movie\"})",
    )
}

pub fn choose_save_file(prompt: &str, default_name: &str) -> Option<PathBuf> {
    run(&format!(
        "POSIX path of (choose file name with prompt \"{}\" default name \"{}\")",
        escape(prompt),
        escape(default_name)
    ))
}

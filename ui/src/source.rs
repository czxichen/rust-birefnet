//! Frame producers: the system camera, a video file, or a still image /
//! image sequence.  All of them push `RawFrame`s into a bounded channel; the
//! engine always keeps the newest one so slow inference never builds a backlog.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc::{SyncSender, TrySendError};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use crate::engine::{RawFrame, SourceMsg};
use crate::macos::camera::Camera;
use crate::macos::media::{list_images, load_image, VideoReader};

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SourceKind {
    Camera,
    File(PathBuf),
}

pub struct SpawnedSource {
    stop: Arc<AtomicBool>,
    paused: Arc<AtomicBool>,
    camera_queued: Arc<AtomicUsize>,
    pub error: Arc<Mutex<Option<String>>>,
    handle: Option<JoinHandle<()>>,
}

impl SpawnedSource {
    /// Stop feeding frames (used once the engine switches to replaying the
    /// frames it already processed).
    pub fn pause(&self) {
        self.paused.store(true, Ordering::Release);
    }

    pub fn resume(&self) {
        self.paused.store(false, Ordering::Release);
    }

    /// Notify the source that one `Frame` was popped from the channel, allowing
    /// the camera callback to convert the next incoming frame.
    pub fn on_frame_consumed(&self) {
        let mut cur = self.camera_queued.load(Ordering::Relaxed);
        while cur > 0 {
            match self.camera_queued.compare_exchange_weak(
                cur,
                cur - 1,
                Ordering::Release,
                Ordering::Relaxed,
            ) {
                Ok(_) => break,
                Err(actual) => cur = actual,
            }
        }
    }

    pub fn stop(&mut self) {
        self.stop.store(true, Ordering::Release);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

impl Drop for SpawnedSource {
    fn drop(&mut self) {
        self.stop();
    }
}

/// Hand a message to the engine, dropping if full.  Returns `false` when the
/// engine has gone away.
fn push(tx: &SyncSender<SourceMsg>, msg: SourceMsg) -> bool {
    match tx.try_send(msg) {
        Ok(()) | Err(TrySendError::Full(_)) => true,
        Err(TrySendError::Disconnected(_)) => false,
    }
}

fn report(error: &Arc<Mutex<Option<String>>>, msg: impl Into<String>) {
    let mut slot = error.lock().unwrap();
    if slot.is_none() {
        *slot = Some(msg.into());
    }
}

pub fn spawn(kind: SourceKind, tx: SyncSender<SourceMsg>) -> SpawnedSource {
    let stop = Arc::new(AtomicBool::new(false));
    let paused = Arc::new(AtomicBool::new(false));
    let camera_queued = Arc::new(AtomicUsize::new(0));
    let error = Arc::new(Mutex::new(None));
    let stop2 = stop.clone();
    let paused2 = paused.clone();
    let queued2 = camera_queued.clone();
    let error2 = error.clone();
    let handle = thread::Builder::new()
        .name("birefnet-source".into())
        .spawn(move || match kind {
            SourceKind::Camera => run_camera(tx, queued2, stop2, error2),
            SourceKind::File(path) => run_file(&path, tx, stop2, paused2, error2),
        })
        .ok();
    SpawnedSource {
        stop,
        paused,
        camera_queued,
        error,
        handle,
    }
}

fn run_camera(
    tx: SyncSender<SourceMsg>,
    queued: Arc<AtomicUsize>,
    stop: Arc<AtomicBool>,
    error: Arc<Mutex<Option<String>>>,
) {
    match Camera::start(tx, queued) {
        Ok(_camera) => {
            // The AVCapture callback thread does the actual work; keep this
            // thread alive until asked to stop, then drop the camera, which
            // stops the session.
            while !stop.load(Ordering::Relaxed) {
                thread::sleep(Duration::from_millis(50));
            }
        }
        Err(e) => report(&error, e),
    }
}

fn run_file(
    path: &Path,
    tx: SyncSender<SourceMsg>,
    stop: Arc<AtomicBool>,
    paused: Arc<AtomicBool>,
    error: Arc<Mutex<Option<String>>>,
) {
    if path.is_dir() {
        run_image_sequence(path, tx, stop, paused, error);
        return;
    }
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();
    if matches!(
        ext.as_str(),
        "mp4" | "mov" | "m4v" | "avi" | "mkv" | "webm"
    ) {
        run_video(path, tx, stop, paused, error);
    } else {
        run_still(path, tx, stop, paused, error);
    }
}

fn run_still(
    path: &Path,
    tx: SyncSender<SourceMsg>,
    stop: Arc<AtomicBool>,
    paused: Arc<AtomicBool>,
    error: Arc<Mutex<Option<String>>>,
) {
    let (rgb, w, h) = match load_image(path) {
        Ok(v) => v,
        Err(e) => return report(&error, e),
    };
    // Push the frame once upon start
    if !push(
        &tx,
        SourceMsg::Frame(RawFrame {
            rgb: rgb.clone(),
            w,
            h,
            pts_ms: 0,
        }),
    ) {
        return;
    }
    // Pause immediately after pushing the single image frame
    paused.store(true, Ordering::Release);

    while !stop.load(Ordering::Relaxed) {
        // If unpaused (e.g. user clicked "重新处理" Reprocess), send once more and pause again
        if !paused.load(Ordering::Acquire) {
            if !push(
                &tx,
                SourceMsg::Frame(RawFrame {
                    rgb: rgb.clone(),
                    w,
                    h,
                    pts_ms: 0,
                }),
            ) {
                break;
            }
            paused.store(true, Ordering::Release);
        }
        thread::sleep(Duration::from_millis(50));
    }
}

fn run_image_sequence(
    dir: &Path,
    tx: SyncSender<SourceMsg>,
    stop: Arc<AtomicBool>,
    paused: Arc<AtomicBool>,
    error: Arc<Mutex<Option<String>>>,
) {
    let files = match list_images(dir) {
        Ok(f) => f,
        Err(e) => return report(&error, e),
    };
    loop {
        if stop.load(Ordering::Relaxed) {
            return;
        }
        while paused.load(Ordering::Acquire) {
            if stop.load(Ordering::Relaxed) {
                return;
            }
            thread::sleep(Duration::from_millis(20));
        }
        let mut pts = 0i64;
        for path in &files {
            if stop.load(Ordering::Relaxed) {
                return;
            }
            while paused.load(Ordering::Acquire) {
                if stop.load(Ordering::Relaxed) {
                    return;
                }
                thread::sleep(Duration::from_millis(20));
            }
            match load_image(path) {
                Ok((rgb, w, h)) => {
                    if !send_blocking(&tx, SourceMsg::Frame(RawFrame { rgb, w, h, pts_ms: pts }), &stop) {
                        return;
                    }
                    pts += 1000 / 12;
                }
                Err(e) => {
                    report(&error, e);
                    return;
                }
            }
            thread::sleep(Duration::from_millis(1000 / 12));
        }
        // Pause before announcing EndOfPass so we never decode extra frames
        // when the engine switches to cached replay; if replay overflowed, the
        // engine calls `resume()` to continue live looping from frame 0.
        paused.store(true, Ordering::Release);
        if !send_blocking(&tx, SourceMsg::EndOfPass, &stop) {
            return;
        }
    }
}

fn run_video(
    path: &Path,
    tx: SyncSender<SourceMsg>,
    stop: Arc<AtomicBool>,
    paused: Arc<AtomicBool>,
    error: Arc<Mutex<Option<String>>>,
) {
    loop {
        if stop.load(Ordering::Relaxed) {
            return;
        }
        while paused.load(Ordering::Acquire) {
            if stop.load(Ordering::Relaxed) {
                return;
            }
            thread::sleep(Duration::from_millis(20));
        }
        let mut reader = match VideoReader::open(path) {
            Ok(r) => r,
            Err(e) => return report(&error, e),
        };
        loop {
            if stop.load(Ordering::Relaxed) {
                return;
            }
            while paused.load(Ordering::Acquire) {
                if stop.load(Ordering::Relaxed) {
                    return;
                }
                thread::sleep(Duration::from_millis(20));
            }
            let Some(frame) = reader.next_frame() else {
                break;
            };
            // Every frame is processed exactly once; the engine caches the
            // results and replays them after EndOfPass.
            if !send_blocking(&tx, SourceMsg::Frame(frame), &stop) {
                return;
            }
        }
        // Release the hardware AVAssetReader immediately at EOF, pause, and
        // signal EndOfPass cleanly without decoding extra frames from pass 2.
        drop(reader);
        paused.store(true, Ordering::Release);
        if !send_blocking(&tx, SourceMsg::EndOfPass, &stop) {
            return;
        }
    }
}

/// Send a message, waiting for room instead of dropping it.  Returns `false`
/// when the engine has gone away or a shutdown was requested.
fn send_blocking(tx: &SyncSender<SourceMsg>, mut msg: SourceMsg, stop: &AtomicBool) -> bool {
    loop {
        match tx.try_send(msg) {
            Ok(()) => return true,
            Err(TrySendError::Full(m)) => {
                if stop.load(Ordering::Relaxed) {
                    return false;
                }
                msg = m;
                thread::sleep(Duration::from_millis(2));
            }
            Err(TrySendError::Disconnected(_)) => return false,
        }
    }
}

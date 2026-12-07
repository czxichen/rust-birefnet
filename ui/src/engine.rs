//! Inference worker: owns the `Segmenter`, consumes the newest camera/file
//! frame, publishes mattes to the UI, and records / re-processes video.
//!
//! Everything that touches MLX lives on this one thread (MLX streams are not
//! thread-safe), so the UI only ever sees plain byte buffers behind a mutex.

use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, Sender, SyncSender};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use birefnet_mlx::{mlx, Options, Segmenter};

use crate::macos::encoder::VideoWriter;
use crate::source::{self, SourceKind, SpawnedSource};

#[derive(Clone, Debug)]
pub struct RawFrame {
    pub rgb: Vec<u8>,
    pub w: usize,
    pub h: usize,
    pub pts_ms: i64,
}

#[derive(Clone, Debug)]
pub enum SourceMsg {
    Frame(RawFrame),
    EndOfPass,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Photo,
    Video,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InputKind {
    Camera,
    File,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Preset {
    Standard,
    Fast,
    Balanced,
    Turbo,
}

impl Preset {
    pub fn label(self) -> &'static str {
        match self {
            Self::Standard => "标准",
            Self::Fast => "快速",
            Self::Balanced => "均衡",
            Self::Turbo => "极速",
        }
    }
}

#[derive(Clone, Debug)]
pub struct Settings {
    pub model_dir: PathBuf,
    pub mode: Mode,
    pub input: InputKind,
    pub file: Option<PathBuf>,
    pub preset: Preset,
    pub size: usize,
    /// Longest side of the working frame; `0` keeps the source resolution.
    /// Recorded video must stay within H.264 level limits (<= 4096x2304).
    pub max_size: usize,
    pub f16: bool,
    /// Quantize Swin Stage 2/3 linear weights to 8-bit (W8A16) to reduce GPU memory.
    pub q8: bool,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            model_dir: PathBuf::new(),
            mode: Mode::Video,
            input: InputKind::Camera,
            file: None,
            preset: Preset::Balanced,
            size: 512,
            max_size: 1920,
            f16: true,
            q8: false,
        }
    }
}

impl Settings {
    /// Defaults can be seeded from the environment, which makes the app
    /// scriptable for smoke tests:
    ///
    /// * `BIREFNET_MODEL_DIR` — model directory
    /// * `BIREFNET_MODE` — `photo` or `video`
    /// * `BIREFNET_INPUT` — `camera` or `file`
    /// * `BIREFNET_MEDIA` — file or image directory (implies `file` input)
    pub fn from_env() -> Self {
        let mut s = Self::default();
        if let Ok(dir) = std::env::var("BIREFNET_MODEL_DIR") {
            s.model_dir = dir.into();
        }
        match std::env::var("BIREFNET_MODE").as_deref() {
            Ok("photo") => s.mode = Mode::Photo,
            Ok("video") => s.mode = Mode::Video,
            _ => {}
        }
        if let Ok(media) = std::env::var("BIREFNET_MEDIA") {
            s.input = InputKind::File;
            s.file = Some(media.into());
        }
        if let Ok(input) = std::env::var("BIREFNET_INPUT") {
            s.input = if input == "file" {
                InputKind::File
            } else {
                InputKind::Camera
            };
        }
        if let Ok(preset) = std::env::var("BIREFNET_PRESET") {
            s.preset = match preset.as_str() {
                "standard" => Preset::Standard,
                "fast" => Preset::Fast,
                "turbo" => Preset::Turbo,
                _ => Preset::Balanced,
            };
        }
        if let Some(size) = std::env::var("BIREFNET_SIZE").ok().and_then(|v| v.parse().ok()) {
            s.size = size;
        }
        if let Some(max) = std::env::var("BIREFNET_MAX_SIZE").ok().and_then(|v| v.parse().ok()) {
            s.max_size = max;
        }
        if let Ok(q8) = std::env::var("BIREFNET_Q8") {
            s.q8 = matches!(q8.as_str(), "1" | "true" | "TRUE");
        }
        s
    }

    pub fn options(&self) -> Options {
        let mut opts = Options::default()
            .with_size(self.size)
            .with_quantize_8bit(self.q8);
        opts.dtype = if self.f16 {
            mlx::DType::F16
        } else {
            mlx::DType::F32
        };
        match self.preset {
            Preset::Standard => {}
            Preset::Fast => opts.fast = true,
            Preset::Balanced => opts = opts.with_balanced(true),
            Preset::Turbo => opts = opts.with_turbo(true),
        }
        opts
    }

    pub fn source_kind(&self) -> Result<SourceKind, String> {
        match self.input {
            InputKind::Camera => Ok(SourceKind::Camera),
            InputKind::File => self
                .file
                .clone()
                .map(SourceKind::File)
                .ok_or_else(|| "请先选择要读取的图片/视频文件".to_string()),
        }
    }

    pub fn validate(&self) -> Result<(), String> {
        if !self.model_dir.join("model.safetensors").is_file() {
            return Err(format!(
                "模型目录无效：{}（需要包含 model.safetensors）",
                self.model_dir.display()
            ));
        }
        if self.size < 32 || !self.size.is_multiple_of(32) {
            return Err(format!(
                "推理分辨率无效：{}（必须为正的 32 倍数）",
                self.size
            ));
        }
        self.source_kind()?;
        Ok(())
    }
}

#[derive(Clone, Debug)]
pub struct Preview {
    pub bgra: Vec<u8>,
    pub w: usize,
    pub h: usize,
}

#[derive(Default)]
pub struct Shared {
    pub state_seq: u64,
    pub status: String,
    pub error: Option<String>,
    pub ready: bool,
    pub busy: bool,
    pub preview: Option<Arc<Preview>>,
    pub preview_seq: u64,
    pub fps: f32,
    pub infer_ms: f64,
    pub frame_w: usize,
    pub frame_h: usize,
    pub recording: bool,
    pub rec_count: usize,
    pub rec_ms: i64,
    pub still: Option<Arc<Preview>>,
    pub still_seq: u64,
    pub progress: Option<(usize, usize)>,
    pub last_saved: Option<PathBuf>,
    pub can_reprocess: Option<PathBuf>,
    /// True while the cached, already-processed frames are being played back.
    pub replay: bool,
    pub replay_frames: usize,
}

struct RecFrame {
    jpeg: Vec<u8>,
    w: usize,
    h: usize,
    pts_ms: i64,
}

pub enum Cmd {
    Capture,
    StartRecording,
    StopRecording,
    SaveVideo {
        path: PathBuf,
        hq: bool,
        background: [u8; 3],
    },
    SaveStill {
        path: PathBuf,
    },
    ClearStill,
    /// Drop the replay cache and process the source again from the start.
    Reprocess,
    Shutdown,
}

pub struct Engine {
    shared: Arc<Mutex<Shared>>,
    cmd_tx: Sender<Cmd>,
    join: Option<JoinHandle<()>>,
}

impl Engine {
    pub fn start(settings: Settings) -> Self {
        let shared = Arc::new(Mutex::new(Shared {
            state_seq: 1,
            status: "正在加载模型…".to_string(),
            ..Default::default()
        }));
        let (cmd_tx, cmd_rx) = mpsc::channel();
        let shared2 = shared.clone();
        let join = thread::Builder::new()
            .name("birefnet-engine".into())
            .spawn(move || run(settings, shared2, cmd_rx))
            .ok();
        Self {
            shared,
            cmd_tx,
            join,
        }
    }

    pub fn shared(&self) -> Arc<Mutex<Shared>> {
        self.shared.clone()
    }

    pub fn send(&self, cmd: Cmd) {
        let _ = self.cmd_tx.send(cmd);
    }
}

impl Drop for Engine {
    fn drop(&mut self) {
        let _ = self.cmd_tx.send(Cmd::Shutdown);
        if let Some(join) = self.join.take() {
            let _ = join.join();
        }
    }
}

fn set_status(shared: &Arc<Mutex<Shared>>, msg: impl Into<String>) {
    let mut s = shared.lock().unwrap();
    s.status = msg.into();
    s.state_seq += 1;
}

fn set_error(shared: &Arc<Mutex<Shared>>, msg: impl Into<String>) {
    let mut s = shared.lock().unwrap();
    s.error = Some(msg.into());
    s.status = "出错".to_string();
    s.state_seq += 1;
}

fn apply_preset(seg: &mut Segmenter, preset: Preset) {
    match preset {
        Preset::Standard => {
            seg.set_fast(false);
            seg.set_stage_blocks(2, None);
        }
        Preset::Fast => {
            seg.set_fast(true);
            seg.set_stage_blocks(2, None);
        }
        Preset::Balanced => seg.set_balanced(true),
        Preset::Turbo => seg.set_turbo(true),
    }
}

fn run(settings: Settings, shared: Arc<Mutex<Shared>>, cmd_rx: mpsc::Receiver<Cmd>) {
    let opts = settings.options();
    let mut seg = match Segmenter::load(&settings.model_dir, opts) {
        Ok(seg) => seg,
        Err(e) => {
            set_error(&shared, format!("模型加载失败：{e}"));
            return;
        }
    };
    {
        let mut s = shared.lock().unwrap();
        s.ready = true;
        s.status = "模型已就绪".to_string();
        s.state_seq += 1;
    }

    let kind = match settings.source_kind() {
        Ok(k) => k,
        Err(e) => {
            set_error(&shared, e);
            return;
        }
    };

    let (frame_tx, frame_rx): (SyncSender<SourceMsg>, _) = mpsc::sync_channel(2);
    let mut source: SpawnedSource = source::spawn(kind, frame_tx);

    // A local video (or image sequence) in Video mode is processed frame by
    // frame once, cached, and looped in real time.  In Photo mode, keep live
    // RGBA mattes so Capture/Save PNG always produces a transparent cutout.
    let moving_source = settings.mode == Mode::Video
        && match (&settings.input, &settings.file) {
            (InputKind::File, Some(path)) => path.is_dir() || is_video_path(path),
            _ => false,
        };
    let is_still_image = match (&settings.input, &settings.file) {
        (InputKind::File, Some(path)) => !path.is_dir() && !is_video_path(path),
        _ => false,
    };
    let mut still_jpeg: Option<Vec<u8>> = None;
    let mut still_w = 0usize;
    let mut still_h = 0usize;
    let mut still_rec_timer = Instant::now();
    let mut replay: Vec<ReplayFrame> = Vec::new();
    let mut replay_bytes = 0usize;
    let mut replay_overflow = false;
    let mut replay_start: Option<Instant> = None;
    let mut replay_fps = 30.0f64;
    let mut replay_last = usize::MAX;
    let mut pass_frames = 0u64;

    let mut bgra = Vec::<u8>::new();
    let mut recorded: Vec<RecFrame> = Vec::new();
    let mut rec_start_pts: Option<i64> = None;
    let mut rec_last_pts: i64 = 0;
    let mut capture_pending = false;
    let mut last_preview: Option<Arc<Preview>> = None;
    let mut frames_done = 0u32;
    let mut fps_window = Instant::now();
    // Use temporal deep-feature caching for continuous video/camera streams
    // when a fast/balanced/turbo preset is selected.
    let use_stream_cache =
        !is_still_image && settings.mode == Mode::Video && settings.preset != Preset::Standard;
    let mut stream_session = seg.new_stream_session(5);

    const MAX_RECORD_FRAMES: usize = 1800; // ~60 s at 30 fps

    loop {
        while let Ok(cmd) = cmd_rx.try_recv() {
            match cmd {
                Cmd::Shutdown => {
                    source.stop();
                    drop(stream_session);
                    drop(seg);
                    mlx::clear_cache();
                    return;
                }
                Cmd::Capture => {
                    if replay_start.is_some() {
                        // During replay `Studio::tick` consumes `s.preview` via `.take()`,
                        // so use the worker's retained `last_preview`.
                        if let Some(p) = last_preview.clone() {
                            let mut s = shared.lock().unwrap();
                            s.still = Some(p);
                            s.still_seq += 1;
                            s.status = "已拍照".to_string();
                            s.state_seq += 1;
                        }
                    } else {
                        capture_pending = true;
                    }
                }
                Cmd::ClearStill => {
                    let mut s = shared.lock().unwrap();
                    s.still = None;
                    s.still_seq += 1;
                    s.state_seq += 1;
                }
                Cmd::StartRecording => {
                    if replay_start.is_some() {
                        replay_start = None;
                        source.resume();
                        let mut s = shared.lock().unwrap();
                        s.replay = false;
                        s.state_seq += 1;
                    }
                    recorded.clear();
                    rec_start_pts = None;
                    rec_last_pts = 0;
                    let mut s = shared.lock().unwrap();
                    s.recording = true;
                    s.rec_count = 0;
                    s.rec_ms = 0;
                    s.can_reprocess = None;
                    s.last_saved = None;
                    s.status = "录制中…".to_string();
                    s.state_seq += 1;
                }
                Cmd::StopRecording => {
                    let mut s = shared.lock().unwrap();
                    s.recording = false;
                    s.status = format!("已停止录制（{} 帧）", s.rec_count);
                    s.state_seq += 1;
                }
                Cmd::Reprocess => {
                    replay.clear();
                    replay_bytes = 0;
                    replay_overflow = false;
                    replay_start = None;
                    replay_last = usize::MAX;
                    pass_frames = 0;
                    // Drain any buffered source messages before resuming from frame 0.
                    while let Ok(m) = frame_rx.try_recv() {
                        if matches!(m, SourceMsg::Frame(_)) {
                            source.on_frame_consumed();
                        }
                    }
                    stream_session.reset();
                    source.resume();
                    let mut s = shared.lock().unwrap();
                    s.replay = false;
                    s.replay_frames = 0;
                    s.status = "重新处理中…".to_string();
                    s.state_seq += 1;
                }
                Cmd::SaveStill { path } => {
                    let still = shared.lock().unwrap().still.clone();
                    match still {
                        Some(p) => match save_png(&path, &p) {
                            Ok(()) => set_status(&shared, format!("已保存 {}", path.display())),
                            Err(e) => set_error(&shared, e),
                        },
                        None => set_error(&shared, "还没有拍照结果"),
                    }
                }
                Cmd::SaveVideo { path, hq, background } => {
                    {
                        let mut s = shared.lock().unwrap();
                        s.busy = true;
                        s.status = if hq {
                            "高精度处理中…".to_string()
                        } else {
                            "保存视频中…".to_string()
                        };
                        s.state_seq += 1;
                    }
                    let result = save_video(&mut seg, &settings, &recorded, &path, hq, background, &shared);
                    stream_session.reset();
                    mlx::clear_cache();
                    {
                        let mut s = shared.lock().unwrap();
                        s.busy = false;
                        s.progress = None;
                        s.state_seq += 1;
                    }
                    match result {
                        Ok(p) => {
                            let mut s = shared.lock().unwrap();
                            s.last_saved = Some(p.clone());
                            if hq {
                                s.can_reprocess = None;
                                s.status = format!("高精度视频已保存：{}", p.display());
                            } else {
                                s.can_reprocess = Some(p.clone());
                                s.status = format!("视频已保存：{}（可再用高精度重新处理）", p.display());
                            }
                            s.state_seq += 1;
                        }
                        Err(e) => set_error(&shared, e),
                    }
                }
            }
        }

        let source_error = source.error.lock().unwrap().take();
        if let Some(e) = source_error {
            set_error(&shared, e);
            source.stop();
            return;
        }

        // Playing back the cached, already-processed clip.
        if let Some(started) = replay_start {
            if replay.is_empty() {
                replay_start = None;
            } else {
                let total = replay.len() as f64 / replay_fps;
                let elapsed = started.elapsed().as_secs_f64();
                let t = if total > 1e-3 { elapsed % total } else { 0.0 };
                let idx = ((t * replay_fps) as usize).min(replay.len() - 1);
                if idx != replay_last {
                    replay_last = idx;
                    match decode_replay(&replay[idx]) {
                        Ok(p) => {
                            let p_arc = Arc::new(p);
                            last_preview = Some(p_arc.clone());
                            let mut s = shared.lock().unwrap();
                            s.preview = Some(p_arc);
                            s.preview_seq += 1;
                            s.infer_ms = 0.0;
                            s.fps = replay_fps as f32;
                            s.state_seq += 1;
                        }
                        Err(e) => set_error(&shared, e),
                    }
                }
                thread::sleep(Duration::from_millis(4));
                continue;
            }
        }

        let msg = match frame_rx.recv_timeout(Duration::from_millis(20)) {
            Ok(m) => m,
            Err(mpsc::RecvTimeoutError::Timeout) => {
                if is_still_image {
                    let recording = shared.lock().unwrap().recording;
                    if recording && still_rec_timer.elapsed() >= Duration::from_millis(33) {
                        still_rec_timer = Instant::now();
                        rec_last_pts += 33;
                        if let Some(jpeg) = &still_jpeg {
                            recorded.push(RecFrame {
                                jpeg: jpeg.clone(),
                                w: still_w,
                                h: still_h,
                                pts_ms: rec_last_pts,
                            });
                        }
                        let mut s = shared.lock().unwrap();
                        s.rec_count = recorded.len();
                        s.rec_ms = rec_last_pts;
                        if recorded.len() >= MAX_RECORD_FRAMES {
                            s.recording = false;
                            s.status = "已达到 60 秒录制上限，自动停止".to_string();
                        }
                        s.state_seq += 1;
                    }
                }
                continue;
            }
            Err(mpsc::RecvTimeoutError::Disconnected) => {
                set_error(&shared, "画面来源已停止");
                drop(stream_session);
                drop(seg);
                mlx::clear_cache();
                return;
            }
        };

        let mut frame = match msg {
            SourceMsg::Frame(f) => {
                source.on_frame_consumed();
                f
            }
            SourceMsg::EndOfPass => {
                if moving_source && !replay.is_empty() && !replay_overflow {
                    replay_fps = estimate_fps(&replay).clamp(5.0, 60.0);
                    replay_start = Some(Instant::now());
                    replay_last = usize::MAX;
                    mlx::clear_cache();
                    let mut s = shared.lock().unwrap();
                    s.replay = true;
                    s.replay_frames = replay.len();
                    s.status = format!(
                        "处理完成，循环回放 {} 帧（{replay_fps:.1} fps）",
                        replay.len()
                    );
                    s.state_seq += 1;
                } else {
                    // Replay overflowed (long video): resume live looping from frame 0.
                    stream_session.reset();
                    source.resume();
                }
                continue;
            }
        };

        // Live sources (camera) keep only the newest frame so inference latency
        // does not build a backlog.  A video file is processed frame by frame
        // instead, because the result is what gets replayed afterwards.
        if !moving_source {
            while let Ok(newer_msg) = frame_rx.try_recv() {
                if let SourceMsg::Frame(newer) = newer_msg {
                    source.on_frame_consumed();
                    frame = newer;
                }
            }
        }

        if frame.rgb.len() != frame.w * frame.h * 3 {
            set_error(
                &shared,
                format!("帧数据尺寸不匹配: {}x{}x3", frame.w, frame.h),
            );
            continue;
        }

        let (rgb, w, h) = downscale_owned(frame.rgb, frame.w, frame.h, settings.max_size);
        frame.rgb = rgb;
        frame.w = w;
        frame.h = h;

        if bgra.len() != frame.w * frame.h * 4 {
            bgra.resize(frame.w * frame.h * 4, 0);
        }

        let t0 = Instant::now();
        let seg_res = if use_stream_cache {
            seg.segment_stream_into_bgra(&mut stream_session, &frame.rgb, frame.w, frame.h, &mut bgra)
        } else {
            seg.segment_into_bgra(&frame.rgb, frame.w, frame.h, &mut bgra)
        };
        if let Err(e) = seg_res {
            set_error(&shared, format!("推理失败：{e}"));
            continue;
        }
        let infer_ms = t0.elapsed().as_secs_f64() * 1e3;

        frames_done += 1;
        let mut fps = 0.0f32;
        if fps_window.elapsed() >= Duration::from_millis(500) {
            fps = frames_done as f32 / fps_window.elapsed().as_secs_f32();
            frames_done = 0;
            fps_window = Instant::now();
        }

        // Record the raw frame (JPEG) so it can be re-run at another quality.
        {
            let recording = shared.lock().unwrap().recording;
            if recording {
                if let Ok(jpeg) = encode_jpeg(&frame.rgb, frame.w, frame.h) {
                    let start = *rec_start_pts.get_or_insert(frame.pts_ms);
                    let rel_pts = (frame.pts_ms - start).max(0);
                    if recorded.is_empty() {
                        rec_last_pts = rel_pts;
                    } else if rel_pts <= rec_last_pts {
                        rec_last_pts += 33;
                    } else {
                        rec_last_pts = rel_pts;
                    }
                    recorded.push(RecFrame {
                        jpeg,
                        w: frame.w,
                        h: frame.h,
                        pts_ms: rec_last_pts,
                    });
                }
                let mut s = shared.lock().unwrap();
                s.rec_count = recorded.len();
                s.rec_ms = rec_last_pts;
                if recorded.len() >= MAX_RECORD_FRAMES {
                    s.recording = false;
                    s.status = "已达到 60 秒录制上限，自动停止".to_string();
                }
                s.state_seq += 1;
            }
        }

        if is_still_image {
            still_jpeg = encode_jpeg(&frame.rgb, frame.w, frame.h).ok();
            still_w = frame.w;
            still_h = frame.h;
        }

        let preview_arc = Arc::new(Preview {
            bgra: bgra.clone(),
            w: frame.w,
            h: frame.h,
        });
        last_preview = Some(preview_arc.clone());

        // Photo capture freezes the current matte.
        if capture_pending {
            capture_pending = false;
            let mut s = shared.lock().unwrap();
            s.still = Some(preview_arc.clone());
            s.still_seq += 1;
            s.status = "已拍照".to_string();
            s.state_seq += 1;
        }

        {
            let mut s = shared.lock().unwrap();
            s.preview = Some(preview_arc.clone());
            s.preview_seq += 1;
            s.frame_w = frame.w;
            s.frame_h = frame.h;
            s.infer_ms = infer_ms;
            if is_still_image {
                s.fps = 0.0;
                s.still = Some(preview_arc);
                s.still_seq += 1;
                s.status = format!("图片处理完成（{}×{} · 耗时 {:.1} ms）", frame.w, frame.h, infer_ms);
            } else if fps > 0.0 {
                s.fps = fps;
            }
            s.state_seq += 1;
        }

        if moving_source && !replay_overflow {
            match make_replay_frame(&bgra, frame.w, frame.h, frame.pts_ms) {
                Some(f) if replay_bytes + f.jpeg.len() <= REPLAY_MAX_BYTES => {
                    replay_bytes += f.jpeg.len();
                    replay.push(f);
                    if pass_frames.is_multiple_of(30) {
                        set_status(&shared, format!("处理中…已缓存 {} 帧", replay.len()));
                    }
                }
                _ => {
                    replay_overflow = true;
                    replay.clear();
                    replay_bytes = 0;
                    set_status(&shared, "视频较长，已关闭回放缓存（继续实时处理）");
                }
            }
        }
        pass_frames += 1;
    }
}

/// Downscale an owned packed RGB buffer without extra cloning when possible.
fn downscale_owned(rgb: Vec<u8>, w: usize, h: usize, max: usize) -> (Vec<u8>, usize, usize) {
    if max == 0 || w.max(h) <= max {
        return (rgb, w, h);
    }
    let scale = max as f64 / w.max(h) as f64;
    let nw = ((w as f64 * scale).round() as usize).max(2) & !1;
    let nh = ((h as f64 * scale).round() as usize).max(2) & !1;
    let Some(buf): Option<image::RgbImage> = image::ImageBuffer::from_raw(w as u32, h as u32, rgb)
    else {
        return (Vec::new(), 0, 0);
    };
    let resized =
        image::imageops::resize(&buf, nw as u32, nh as u32, image::imageops::FilterType::Triangle);
    (resized.into_raw(), nw, nh)
}

fn is_video_path(path: &Path) -> bool {
    matches!(
        path.extension()
            .and_then(|e| e.to_str())
            .map(|s| s.to_ascii_lowercase())
            .as_deref(),
        Some("mp4" | "mov" | "m4v" | "avi" | "mkv" | "webm")
    )
}

/// One frame of the replay cache: the processed result, composited over the
/// same checkerboard the UI draws, encoded as JPEG so a whole clip fits in
/// memory.
struct ReplayFrame {
    jpeg: Vec<u8>,
    w: usize,
    h: usize,
    pts_ms: i64,
}

const REPLAY_LONG_SIDE: usize = 960;
const REPLAY_MAX_BYTES: usize = 256 << 20;

fn make_replay_frame(bgra: &[u8], w: usize, h: usize, pts_ms: i64) -> Option<ReplayFrame> {
    let mut rgb = vec![0u8; w * h * 3];
    for (i, px) in bgra.as_chunks::<4>().0.iter().enumerate() {
        let (x, y) = (i % w, i / w);
        let on = ((x / 24) + (y / 24)).is_multiple_of(2);
        let v = if on { 0x2au32 } else { 0x1eu32 };
        let a = px[3] as u32;
        let ia = 255 - a;
        let o = i * 3;
        // Straight alpha over the checkerboard: BGRA -> RGB (fg*a + bg*(1-a)).
        rgb[o] = ((px[2] as u32 * a + v * ia) / 255) as u8;
        rgb[o + 1] = ((px[1] as u32 * a + v * ia) / 255) as u8;
        rgb[o + 2] = ((px[0] as u32 * a + (v + 6) * ia) / 255) as u8;
    }
    let (rgb, w, h) = downscale_owned(rgb, w, h, REPLAY_LONG_SIDE);
    if rgb.is_empty() {
        return None;
    }
    let mut jpeg = Vec::new();
    let mut enc = image::codecs::jpeg::JpegEncoder::new_with_quality(&mut jpeg, 80);
    enc.encode(&rgb, w as u32, h as u32, image::ExtendedColorType::Rgb8)
        .ok()?;
    Some(ReplayFrame {
        jpeg,
        w,
        h,
        pts_ms,
    })
}

fn decode_replay(frame: &ReplayFrame) -> Result<Preview, String> {
    let img = image::load_from_memory_with_format(&frame.jpeg, image::ImageFormat::Jpeg)
        .map_err(|e| format!("回放帧解码失败: {e}"))?
        .to_rgba8();
    let mut bgra = img.into_raw();
    for px in bgra.as_chunks_mut::<4>().0 {
        px.swap(0, 2);
    }
    Ok(Preview {
        bgra,
        w: frame.w,
        h: frame.h,
    })
}

fn estimate_fps(frames: &[ReplayFrame]) -> f64 {
    if frames.len() < 2 {
        return 30.0;
    }
    let span = (frames[frames.len() - 1].pts_ms - frames[0].pts_ms) as f64 / 1000.0;
    if span > 0.05 {
        (frames.len() - 1) as f64 / span
    } else {
        30.0
    }
}

fn encode_jpeg(rgb: &[u8], w: usize, h: usize) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    let mut enc = image::codecs::jpeg::JpegEncoder::new_with_quality(&mut out, 88);
    enc.encode(
        rgb,
        w as u32,
        h as u32,
        image::ExtendedColorType::Rgb8,
    )
    .map_err(|e| format!("JPEG 编码失败: {e}"))?;
    Ok(out)
}

fn save_png(path: &Path, p: &Preview) -> Result<(), String> {
    let mut rgba = p.bgra.clone();
    for px in rgba.as_chunks_mut::<4>().0 {
        px.swap(0, 2);
    }
    let buf = image::RgbaImage::from_raw(p.w as u32, p.h as u32, rgba)
        .ok_or_else(|| "图片尺寸无效".to_string())?;
    buf.save(path)
        .map_err(|e| format!("保存 PNG 失败: {e}"))
}

fn composite_bgra(rgba: &[u8], background: [u8; 3], out: &mut Vec<u8>) {
    out.clear();
    out.resize(rgba.len(), 0);
    for (i, px) in rgba.as_chunks::<4>().0.iter().enumerate() {
        let a = px[3] as u32;
        let ia = 255 - a;
        let o = i * 4;
        // Straight alpha: RGB is the foreground colour, alpha the coverage.
        out[o] = ((px[2] as u32 * a + background[2] as u32 * ia) / 255) as u8;
        out[o + 1] = ((px[1] as u32 * a + background[1] as u32 * ia) / 255) as u8;
        out[o + 2] = ((px[0] as u32 * a + background[0] as u32 * ia) / 255) as u8;
        out[o + 3] = 255;
    }
}

fn save_video(
    seg: &mut Segmenter,
    settings: &Settings,
    recorded: &[RecFrame],
    path: &Path,
    hq: bool,
    background: [u8; 3],
    shared: &Arc<Mutex<Shared>>,
) -> Result<PathBuf, String> {
    if recorded.is_empty() {
        return Err("还没有录制任何帧".to_string());
    }
    let (w, h) = (recorded[0].w, recorded[0].h);
    if recorded.iter().any(|f| f.w != w || f.h != h) {
        return Err("录制帧尺寸不一致，无法编码".to_string());
    }
    if w % 2 != 0 || h % 2 != 0 {
        return Err(format!("视频宽高必须为偶数，当前 {w}x{h}"));
    }

    // Estimate frame rate from the recorded timestamps.
    let mut fps = 30.0f64;
    if recorded.len() > 1 {
        let span = (recorded.last().unwrap().pts_ms - recorded[0].pts_ms) as f64 / 1000.0;
        if span > 0.2 {
            fps = (recorded.len() - 1) as f64 / span;
        }
    }
    let fps = fps.clamp(5.0, 60.0);

    let target_preset = if hq { Preset::Standard } else { settings.preset };
    apply_preset(seg, target_preset);
    let use_stream = target_preset != Preset::Standard;
    let mut save_session = seg.new_stream_session(5);

    let r = (|| {
        let mut writer = VideoWriter::new(path, w, h, fps.round() as u32)?;
        let mut rgba = vec![0u8; w * h * 4];
        let mut bgra = Vec::with_capacity(w * h * 4);
        let base = recorded[0].pts_ms;
        for (i, rec) in recorded.iter().enumerate() {
            let img = image::load_from_memory_with_format(&rec.jpeg, image::ImageFormat::Jpeg)
                .map_err(|e| format!("第 {} 帧解码失败: {e}", i + 1))?
                .to_rgb8();
            if img.width() as usize != w || img.height() as usize != h {
                return Err(format!("第 {} 帧尺寸不一致", i + 1));
            }
            let seg_res = if use_stream {
                seg.segment_stream_into_rgba(&mut save_session, img.as_raw(), w, h, &mut rgba)
            } else {
                seg.segment_into_rgba(img.as_raw(), w, h, &mut rgba)
            };
            seg_res.map_err(|e| format!("第 {} 帧推理失败: {e}", i + 1))?;
            composite_bgra(&rgba, background, &mut bgra);
            writer.push_bgra(&bgra, rec.pts_ms - base)?;
            let mut s = shared.lock().unwrap();
            s.progress = Some((i + 1, recorded.len()));
            s.state_seq += 1;
        }
        writer.finish()
    })();

    // Restore the user's live preset either way.
    apply_preset(seg, settings.preset);
    r
}

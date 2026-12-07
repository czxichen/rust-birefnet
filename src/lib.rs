//! BiRefNet portrait matting, running natively on Apple MLX through the
//! `mlx-c` C API (no PyTorch, no ONNX, no Python).
//!
//! ```no_run
//! use birefnet_mlx::{Segmenter, Options};
//! let mut seg = Segmenter::load("/path/to/BiRefNet-portrait", Options::default())?;
//! let (model_mask, full_mask, stats) = seg.segment_file("portrait.jpg")?;
//! println!("{}x{} in {:.1} ms", full_mask.width, full_mask.height, stats.inference_ms);
//! # Ok::<(), birefnet_mlx::Error>(())
//! ```

#![allow(clippy::chunks_exact_to_as_chunks)]

pub mod mlx;
pub mod model;
pub mod preprocess;
pub mod safetensors;
pub mod util;

use std::path::Path;
use std::time::Instant;

use mlx::{Array, DType};

#[derive(Debug)]
pub enum Error {
    Io(std::io::Error),
    Image(image::ImageError),
    Invalid(String),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Io(e) => write!(f, "io error: {e}"),
            Error::Image(e) => write!(f, "image error: {e}"),
            Error::Invalid(s) => write!(f, "{s}"),
        }
    }
}

impl std::error::Error for Error {}

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        Error::Io(e)
    }
}
impl From<image::ImageError> for Error {
    fn from(e: image::ImageError) -> Self {
        Error::Image(e)
    }
}

pub type Result<T> = std::result::Result<T, Error>;

#[derive(Clone, Debug)]
pub struct Options {
    /// Weight/activation dtype.  fp16 is fastest and is what the reference
    /// deployment uses; fp32 is available for maximum fidelity.
    pub dtype: DType,
    /// Windows per attention chunk (memory/speed trade-off, 0 = no chunking).
    pub attn_chunk: i32,
    /// Square inference resolution (BiRefNet-portrait is trained at 1024).
    pub input_size: usize,
    /// Optional non-square inference resolution `(width, height)`.
    /// When `None`, defaults to `(input_size, input_size)`.
    pub input_resolution: Option<(usize, usize)>,
    /// Soft MLX memory limit in MB; forces the graph to be evaluated in
    /// slices instead of materialising everything at once.
    pub memory_limit_mb: Option<usize>,
    /// Split the full-resolution decoder tail into this many row bands.
    /// Bit-identical output and the same speed, but lowers peak memory
    /// (~1.82 GB → ~1.54 GB at 1024²).  `1` disables it.
    pub tail_bands: usize,
    /// Fast mode: skips the secondary half-scale backbone pass.
    /// Yields ~15-20% latency reduction (>90ms saved at 1024²) while maintaining >99.8% mask IoU.
    pub fast: bool,
    /// Optional limit on Swin Stage 2 Transformer blocks (default 18).
    /// Setting to 12 or 14 saves an additional 60-100ms with >99.7% mask IoU retention.
    pub stage2_blocks: Option<usize>,
    /// Quantize Swin Stage 2/3 linear weights to 8-bit affine (W8A16, group_size=64).
    /// Cuts weight memory (~33-40%) and load time with >99.9% mask IoU at a slight (~5-6%) latency trade-off.
    pub quantize_8bit: bool,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            dtype: DType::F16,
            attn_chunk: 0,
            input_size: 1024,
            input_resolution: None,
            memory_limit_mb: None,
            tail_bands: 4,
            fast: false,
            stage2_blocks: None,
            quantize_8bit: false,
        }
    }
}

impl Options {
    pub fn fp32() -> Self {
        Self { dtype: DType::F32, ..Default::default() }
    }
    pub fn with_size(mut self, n: usize) -> Self {
        self.input_size = n;
        self.input_resolution = Some((n, n));
        self
    }
    /// Specify non-square rectangular inference resolution `(width, height)`.
    /// Both dimensions must be positive multiples of 32 (e.g. 1024x576 for 16:9).
    pub fn with_resolution(mut self, width: usize, height: usize) -> Self {
        self.input_resolution = Some((width, height));
        self
    }
    pub fn resolution(&self) -> (usize, usize) {
        self.input_resolution.unwrap_or((self.input_size, self.input_size))
    }
    pub fn with_memory_limit_mb(mut self, mb: usize) -> Self {
        self.memory_limit_mb = Some(mb);
        self
    }
    pub fn with_fast(mut self, fast: bool) -> Self {
        self.fast = fast;
        self
    }
    pub fn with_stage2_blocks(mut self, n: usize) -> Self {
        self.stage2_blocks = Some(n);
        self
    }
    pub fn with_quantize_8bit(mut self, q8: bool) -> Self {
        self.quantize_8bit = q8;
        self
    }
    /// Convenient preset for fast single-image inference.
    /// When `true`, enables hybrid shallow multi-scale (`fast = true`) and tunes Swin Stage 2
    /// to 11 importance-ranked blocks (~400ms on 1024x1024, ~225ms on 576x1024, >99.87% mask IoU).
    pub fn with_turbo(mut self, turbo: bool) -> Self {
        if turbo {
            self.fast = true;
            self.stage2_blocks = Some(11);
        } else {
            self.fast = false;
            self.stage2_blocks = None;
        }
        self
    }
    /// Convenient preset for balanced single-image inference.
    /// When `true`, enables hybrid shallow multi-scale (`fast = true`) and tunes Swin Stage 2
    /// to 13 importance-ranked blocks (~433ms on 1024x1024, >99.91% mask IoU).
    pub fn with_balanced(mut self, balanced: bool) -> Self {
        if balanced {
            self.fast = true;
            self.stage2_blocks = Some(13);
        } else {
            self.fast = false;
            self.stage2_blocks = None;
        }
        self
    }
}

/// Continuous streaming session with temporal deep feature caching.
///
/// In video or camera streams, high-level semantic features (Swin Stage 2 & 3) change slowly,
/// while fine spatial boundary changes are captured in Stage 0 & 1 and the high-resolution decoder.
/// By updating shallow features every frame and refreshing deep features every `keyframe_interval` frames
/// (or when significant motion is detected), frame latency drops by ~60% (from ~512ms to ~207ms on 1024²,
/// or ~115ms on 576x1024) while preserving >99.6% mask IoU.
///
/// NOTE: To realize the full speedup of temporal feature caching, `fast` mode must be enabled
/// (e.g. `Options::default().with_fast(true)` or `.with_turbo(true)`), so that the secondary
/// half-scale backbone forward is skipped.
#[derive(Debug)]
pub struct StreamSession {
    /// Interval in frames between full backbone feature refreshes (default: 5).
    pub keyframe_interval: usize,
    /// Mean / localized tile pixel difference threshold [0..255] relative to the
    /// last keyframe's downsampled preview to trigger an early keyframe upon
    /// rapid motion or scene changes (default: 25.0).
    pub motion_threshold: f32,
    frame_index: usize,
    frames_since_keyframe: usize,
    cached_p3: Option<Array>,
    cached_kf_guide: Option<Array>,
    keyframe_thumb: Option<Vec<u8>>,
    cur_thumb: Vec<u8>,
    resolution: Option<(usize, usize)>,
}

impl Default for StreamSession {
    fn default() -> Self {
        Self {
            keyframe_interval: 5,
            motion_threshold: 25.0,
            frame_index: 0,
            frames_since_keyframe: 0,
            cached_p3: None,
            cached_kf_guide: None,
            keyframe_thumb: None,
            cur_thumb: Vec::new(),
            resolution: None,
        }
    }
}

impl StreamSession {
    pub fn new(keyframe_interval: usize) -> Self {
        Self {
            keyframe_interval: keyframe_interval.max(1),
            ..Default::default()
        }
    }

    pub fn with_motion_threshold(mut self, threshold: f32) -> Self {
        self.motion_threshold = threshold;
        self
    }

    /// Reset session state, forcing the next frame to be a keyframe.
    pub fn reset(&mut self) {
        self.frame_index = 0;
        self.frames_since_keyframe = 0;
        self.cached_p3 = None;
        self.cached_kf_guide = None;
        self.keyframe_thumb = None;
        self.resolution = None;
    }

    /// Number of frames processed in this session.
    pub fn frame_count(&self) -> usize {
        self.frame_index
    }

    /// Whether the next frame will be evaluated as a keyframe (full backbone evaluation).
    pub fn is_next_keyframe(&self) -> bool {
        self.cached_p3.is_none()
            || self.cached_kf_guide.is_none()
            || self.frames_since_keyframe >= self.keyframe_interval.max(1)
    }
}

const MOTION_THUMB_W: usize = 64;
const MOTION_THUMB_H: usize = 64;
const MOTION_THUMB_LEN: usize = MOTION_THUMB_W * MOTION_THUMB_H * 3;

/// Sample an antialiased 2x2-averaged 64x64 RGB thumbnail into `cur_thumb` and
/// return a hybrid global + localized `8x8`-tile motion score against
/// `keyframe_thumb` (so localized limb swings over static backgrounds are
/// detected reliably without overwriting `keyframe_thumb` on non-keyframes).
fn sample_thumb_and_diff_vs_keyframe(
    rgb: &[u8],
    width: usize,
    height: usize,
    cur_thumb: &mut Vec<u8>,
    keyframe_thumb: Option<&[u8]>,
) -> f32 {
    if width == 0 || height == 0 || rgb.len() != width * height * 3 {
        return 255.0;
    }
    if cur_thumb.len() != MOTION_THUMB_LEN {
        cur_thumb.resize(MOTION_THUMB_LEN, 0);
    }
    let kf = keyframe_thumb.filter(|b| b.len() == MOTION_THUMB_LEN);
    let mut sum_diff = 0u64;
    let mut tile_diffs = [0u32; 64];
    let mut dst_i = 0usize;
    let dy_step = (height / (MOTION_THUMB_H * 2)).max(1).min(height.saturating_sub(1));
    let dx_step = (width / (MOTION_THUMB_W * 2)).max(1).min(width.saturating_sub(1));

    for ty in 0..MOTION_THUMB_H {
        let sy0 = (ty * height) / MOTION_THUMB_H;
        let sy1 = (sy0 + dy_step).min(height - 1);
        let r0_off = sy0 * width * 3;
        let r1_off = sy1 * width * 3;
        let tile_row = (ty / 8) * 8;
        for tx in 0..MOTION_THUMB_W {
            let sx0 = (tx * width) / MOTION_THUMB_W;
            let sx1 = (sx0 + dx_step).min(width - 1);
            let i00 = r0_off + sx0 * 3;
            let i01 = r0_off + sx1 * 3;
            let i10 = r1_off + sx0 * 3;
            let i11 = r1_off + sx1 * 3;
            let r = ((rgb[i00] as u32 + rgb[i01] as u32 + rgb[i10] as u32 + rgb[i11] as u32 + 2) >> 2) as u8;
            let g = ((rgb[i00 + 1] as u32 + rgb[i01 + 1] as u32 + rgb[i10 + 1] as u32 + rgb[i11 + 1] as u32 + 2) >> 2) as u8;
            let b = ((rgb[i00 + 2] as u32 + rgb[i01 + 2] as u32 + rgb[i10 + 2] as u32 + rgb[i11 + 2] as u32 + 2) >> 2) as u8;
            if let Some(ref_buf) = kf {
                let d = (r as i32 - ref_buf[dst_i] as i32).unsigned_abs()
                    + (g as i32 - ref_buf[dst_i + 1] as i32).unsigned_abs()
                    + (b as i32 - ref_buf[dst_i + 2] as i32).unsigned_abs();
                sum_diff += d as u64;
                tile_diffs[tile_row + (tx / 8)] += d;
            }
            cur_thumb[dst_i] = r;
            cur_thumb[dst_i + 1] = g;
            cur_thumb[dst_i + 2] = b;
            dst_i += 3;
        }
    }
    if kf.is_none() {
        255.0
    } else {
        let mean_diff = (sum_diff as f32) / (MOTION_THUMB_LEN as f32);
        let max_tile_diff = (*tile_diffs.iter().max().unwrap_or(&0) as f32) / (64.0 * 3.0);
        mean_diff.max(max_tile_diff * 0.45)
    }
}

/// A single-channel probability map, row major.
#[derive(Clone, Debug)]
pub struct Mask {
    pub width: usize,
    pub height: usize,
    pub data: Vec<f32>,
}

impl Mask {
    pub fn get(&self, x: usize, y: usize) -> f32 {
        self.data[y * self.width + x]
    }

    /// 8-bit grayscale bytes (Luma = alpha).
    pub fn to_gray8(&self) -> Vec<u8> {
        self.data
            .iter()
            .map(|v| (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8)
            .collect()
    }

    /// RGBA cutout: the original RGB with the matte in the alpha channel
    /// (straight alpha, so it composites correctly over any background).
    ///
    /// Fully transparent pixels are written as `(0, 0, 0, 0)`.  Keeping the
    /// original background colour there would leak through in viewers and
    /// pipelines that ignore alpha (and produces bright fringes when the cutout
    /// is premultiplied or resized), so the transparent area is made explicit.
    pub fn composite_rgba(&self, rgb: &[u8]) -> Vec<u8> {
        assert_eq!(rgb.len(), self.width * self.height * 3);
        let mut out = vec![0u8; self.width * self.height * 4];
        for i in 0..self.width * self.height {
            let a = (self.data[i].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
            if a != 0 {
                out[i * 4] = rgb[i * 3];
                out[i * 4 + 1] = rgb[i * 3 + 1];
                out[i * 4 + 2] = rgb[i * 3 + 2];
            }
            out[i * 4 + 3] = a;
        }
        out
    }

    /// Intersection-over-union at a 0.5 threshold (test helper).
    pub fn iou(&self, other: &Mask) -> f32 {
        assert_eq!(self.data.len(), other.data.len());
        let mut inter = 0usize;
        let mut union = 0usize;
        for (a, b) in self.data.iter().zip(other.data.iter()) {
            let (pa, pb) = (*a > 0.5, *b > 0.5);
            if pa && pb {
                inter += 1;
            }
            if pa || pb {
                union += 1;
            }
        }
        if union == 0 {
            1.0
        } else {
            inter as f32 / union as f32
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Stats {
    pub preprocess_ms: f64,
    pub inference_ms: f64,
    pub postprocess_ms: f64,
    pub peak_memory_mb: f64,
}

#[derive(Default)]
struct PipelineBuffers {
    pre_plan: Option<preprocess::PreprocessPlan>,
    post_plan: Option<preprocess::ResizeMaskPlan>,
    tmp_u8: Vec<u8>,
    row_acc_i32: Vec<i32>,
    f16_img: Vec<half::f16>,
    f32_img: Vec<f32>,
    small_mask: Vec<f32>,
}

pub struct Segmenter {
    model: model::BiRefNet,
    opts: Options,
    buffers: PipelineBuffers,
}

/// Environment check: Metal availability.
pub fn metal_available() -> bool {
    mlx::metal_available()
}

fn check_model_res(w: usize, h: usize) {
    assert!(
        h >= 32 && h.is_multiple_of(32) && w >= 32 && w.is_multiple_of(32),
        "model input resolution ({w}x{h}) must be positive multiples of 32"
    );
}

fn try_mask_from_img_into(
    model: &model::BiRefNet,
    img: &mlx::Array,
    out: &mut [f32],
) -> Result<()> {
    let logits = model
        .try_forward(img)
        .map_err(|e| Error::Invalid(format!("MLX inference error: {e}")))?;
    let s = &model.stream;
    let probs = mlx::sigmoid(&mlx::astype(&logits, DType::F32, s), s);
    probs
        .try_copy_to_f32_slice_on(s, out)
        .map_err(|e| Error::Invalid(format!("MLX output copy error: {e}")))
}

fn mask_from_logits_into(
    model: &model::BiRefNet,
    dtype: DType,
    nhwc: &[half::f16],
    h: usize,
    w: usize,
    out: &mut [f32],
) {
    assert_eq!(nhwc.len(), h * w * 3);
    check_model_res(w, h);
    let img = match dtype {
        DType::F16 => Array::from_f16(nhwc, &[1, h as i32, w as i32, 3]),
        _ => {
            let up: Vec<f32> = nhwc.iter().map(|v| v.to_f32()).collect();
            Array::from_f32(&up, &[1, h as i32, w as i32, 3])
        }
    };
    try_mask_from_img_into(model, &img, out).unwrap_or_else(|e| panic!("{e}"));
}

fn try_mask_from_stream_img_into(
    model: &model::BiRefNet,
    session: &mut StreamSession,
    img: &mlx::Array,
    out: &mut [f32],
    force_keyframe: bool,
) -> Result<bool> {
    let is_keyframe = force_keyframe || session.is_next_keyframe();

    let logits = if is_keyframe {
        let (lg, p3, kf_guide) = model
            .try_forward_extract_p3(img)
            .map_err(|e| Error::Invalid(format!("MLX stream keyframe error: {e}")))?;
        session.cached_p3 = Some(p3);
        session.cached_kf_guide = Some(kf_guide);
        session.frames_since_keyframe = 1;
        lg
    } else {
        session.frames_since_keyframe += 1;
        model
            .try_forward_with_cached_p3(
                img,
                session.cached_p3.as_ref().unwrap(),
                session.cached_kf_guide.as_ref().unwrap(),
            )
            .map_err(|e| Error::Invalid(format!("MLX stream cached forward error: {e}")))?
    };
    session.frame_index += 1;

    let s = &model.stream;
    let probs = mlx::sigmoid(&mlx::astype(&logits, DType::F32, s), s);
    probs
        .try_copy_to_f32_slice_on(s, out)
        .map_err(|e| Error::Invalid(format!("MLX output copy error: {e}")))?;
    Ok(is_keyframe)
}

impl Segmenter {
    /// Load weights and build a ready-to-run `Segmenter`.
    ///
    /// Library callers should invoke [`mlx::init_metal_tuning_env()`] once at
    /// single-threaded process startup before creating the first MLX stream or
    /// calling `Segmenter::load` for optimal peak VRAM.
    pub fn load(model_dir: impl AsRef<Path>, opts: Options) -> Result<Self> {
        let (in_w, in_h) = opts.resolution();
        if in_w < 32 || in_w % 32 != 0 || in_h < 32 || in_h % 32 != 0 {
            return Err(Error::Invalid(format!(
                "inference resolution ({}x{}) must be positive multiples of 32",
                in_w, in_h
            )));
        }
        if !mlx::metal_available() {
            return Err(Error::Invalid(
                "Metal is not available; MLX needs an Apple Silicon GPU".into(),
            ));
        }
        if let Some(mb) = opts.memory_limit_mb {
            mlx::set_memory_limit(mb * 1024 * 1024);
            mlx::set_cache_limit(mb * 1024 * 1024 / 2);
        }
        let mopts = model::ModelOptions {
            dtype: opts.dtype,
            attn_chunk: opts.attn_chunk,
            tail_bands: opts.tail_bands.max(1) as i32,
            fast: opts.fast,
            quantize_8bit: opts.quantize_8bit,
        };
        let model = model::BiRefNet::load(model_dir, &mopts)?;
        if let Some(blocks) = opts.stage2_blocks {
            model.set_stage_blocks(2, Some(blocks));
        }
        Ok(Self {
            model,
            opts,
            buffers: PipelineBuffers::default(),
        })
    }

    pub fn options(&self) -> &Options {
        &self.opts
    }

    pub fn set_attn_chunk(&mut self, chunk: i32) {
        self.model.set_attn_chunk(chunk);
        self.opts.attn_chunk = chunk;
    }

    pub fn set_fast(&mut self, fast: bool) {
        self.model.set_fast(fast);
        self.opts.fast = fast;
    }

    pub fn set_stage_blocks(&mut self, stage: usize, n: Option<usize>) {
        self.model.set_stage_blocks(stage, n);
        if stage == 2 {
            self.opts.stage2_blocks = n;
        }
    }

    pub fn set_turbo(&mut self, turbo: bool) {
        if turbo {
            self.set_fast(true);
            self.set_stage_blocks(2, Some(11));
        } else {
            self.set_fast(false);
            self.set_stage_blocks(2, None);
        }
    }

    pub fn set_balanced(&mut self, balanced: bool) {
        if balanced {
            self.set_fast(true);
            self.set_stage_blocks(2, Some(13));
        } else {
            self.set_fast(false);
            self.set_stage_blocks(2, None);
        }
    }

    pub fn fast(&self) -> bool {
        self.opts.fast
    }

    fn prepare_plans(&mut self, width: usize, height: usize, dw: usize, dh: usize) {
        let need_pre = match &self.buffers.pre_plan {
            Some(p) => p.sw != width || p.sh != height || p.dw != dw || p.dh != dh,
            None => true,
        };
        if need_pre {
            self.buffers.pre_plan = Some(preprocess::PreprocessPlan::new(width, height, dw, dh));
        }

        let need_post = match &self.buffers.post_plan {
            Some(p) => p.sw != dw || p.sh != dh || p.dw != width || p.dh != height,
            None => true,
        };
        if need_post {
            self.buffers.post_plan = Some(preprocess::ResizeMaskPlan::new(dw, dh, width, height));
        }

        let target_img_len = dw * dh * 3;
        if self.opts.dtype == DType::F16 {
            if self.buffers.f16_img.len() != target_img_len {
                self.buffers.f16_img.resize(target_img_len, half::f16::ZERO);
            }
        } else if self.buffers.f32_img.len() != target_img_len {
            self.buffers.f32_img.resize(target_img_len, 0.0);
        }

        let target_mask_len = dw * dh;
        if self.buffers.small_mask.len() != target_mask_len {
            self.buffers.small_mask.resize(target_mask_len, 0.0);
        }
    }

    /// Run the network on an already-normalised NHWC **fp16** image into a
    /// pre-allocated output slice at the network's resolution.
    pub fn mask_from_f16_into(&self, nhwc: &[half::f16], h: usize, w: usize, out: &mut [f32]) {
        mask_from_logits_into(&self.model, self.opts.dtype, nhwc, h, w, out);
    }

    /// Run the network on an already-normalised NHWC **fp16** image and return
    /// the sigmoid mask at the network's resolution.
    ///
    /// The sigmoid runs on the GPU over an f32 view of the logits, so the host
    /// only receives the finished probability map.
    pub fn mask_from_f16(&self, nhwc: &[half::f16], h: usize, w: usize) -> Vec<f32> {
        let mut out = vec![0f32; h * w];
        self.mask_from_f16_into(nhwc, h, w, &mut out);
        out
    }

    /// Run the network on an already-normalised NHWC `f32` tensor and return
    /// the sigmoid mask at the network's resolution.
    pub fn mask_from_normalized(&mut self, nhwc: &[f32], h: usize, w: usize) -> Vec<f32> {
        assert_eq!(nhwc.len(), h * w * 3);
        check_model_res(w, h);
        let img = match self.opts.dtype {
            DType::F16 => Array::from_f16(
                &nhwc.iter().map(|&v| half::f16::from_f32(v)).collect::<Vec<_>>(),
                &[1, h as i32, w as i32, 3],
            ),
            _ => Array::from_f32(nhwc, &[1, h as i32, w as i32, 3]),
        };
        let logits = self.model.forward(&img);
        let s = &self.model.stream;
        let probs = mlx::sigmoid(&mlx::astype(&logits, DType::F32, s), s);
        probs.to_f32_vec_on(s)
    }

    /// Same, but returns the pre-sigmoid logits as host f32.
    pub fn logits_from_normalized(&mut self, nhwc: &[f32], h: usize, w: usize) -> Vec<f32> {
        assert_eq!(nhwc.len(), h * w * 3);
        check_model_res(w, h);
        let img = match self.opts.dtype {
            DType::F16 => Array::from_f16(
                &nhwc.iter().map(|&v| half::f16::from_f32(v)).collect::<Vec<_>>(),
                &[1, h as i32, w as i32, 3],
            ),
            _ => Array::from_f32(nhwc, &[1, h as i32, w as i32, 3]),
        };
        let logits = self.model.forward(&img);
        logits.to_f32_vec_on(&self.model.stream)
    }

    fn run_pipeline<F>(
        &mut self,
        session: Option<&mut StreamSession>,
        rgb: &[u8],
        width: usize,
        height: usize,
        postprocess: F,
    ) -> Result<Stats>
    where
        F: FnOnce(&[f32], &preprocess::ResizeMaskPlan),
    {
        if rgb.len() != width * height * 3 {
            return Err(Error::Invalid(format!(
                "rgb buffer is {} bytes, expected {}x{}x3",
                rgb.len(),
                width,
                height
            )));
        }
        let (dw, dh) = self.opts.resolution();
        self.prepare_plans(width, height, dw, dh);

        let mut stats = Stats::default();
        let threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
            .min(8);

        let t0 = Instant::now();
        let pre_plan = self.buffers.pre_plan.as_ref().unwrap();
        let img = if self.opts.dtype == DType::F16 {
            preprocess::preprocess_rgb_f16_with_scratch(
                rgb,
                pre_plan,
                threads,
                &mut self.buffers.tmp_u8,
                &mut self.buffers.row_acc_i32,
                &mut self.buffers.f16_img,
            );
            stats.preprocess_ms = t0.elapsed().as_secs_f64() * 1e3;
            mlx::reset_peak_memory();
            Array::from_f16(&self.buffers.f16_img, &[1, dh as i32, dw as i32, 3])
        } else {
            preprocess::preprocess_rgb_f32_with_scratch(
                rgb,
                pre_plan,
                threads,
                &mut self.buffers.tmp_u8,
                &mut self.buffers.row_acc_i32,
                &mut self.buffers.f32_img,
            );
            stats.preprocess_ms = t0.elapsed().as_secs_f64() * 1e3;
            mlx::reset_peak_memory();
            Array::from_f32(&self.buffers.f32_img, &[1, dh as i32, dw as i32, 3])
        };

        let t1 = Instant::now();
        if let Some(session) = session {
            if session.resolution != Some((dw, dh)) {
                session.resolution = Some((dw, dh));
                session.frames_since_keyframe = 0;
                session.cached_p3 = None;
                session.cached_kf_guide = None;
                session.keyframe_thumb = None;
            }
            let motion_diff = sample_thumb_and_diff_vs_keyframe(
                rgb,
                width,
                height,
                &mut session.cur_thumb,
                session.keyframe_thumb.as_deref(),
            );
            let motion_detected = motion_diff > session.motion_threshold;
            let was_keyframe = try_mask_from_stream_img_into(
                &self.model,
                session,
                &img,
                &mut self.buffers.small_mask,
                motion_detected,
            )?;
            if was_keyframe {
                let kf_buf = session
                    .keyframe_thumb
                    .get_or_insert_with(|| vec![0u8; MOTION_THUMB_LEN]);
                kf_buf.resize(session.cur_thumb.len(), 0);
                kf_buf.copy_from_slice(&session.cur_thumb);
            }
        } else {
            try_mask_from_img_into(&self.model, &img, &mut self.buffers.small_mask)?;
        }
        stats.inference_ms = t1.elapsed().as_secs_f64() * 1e3;
        stats.peak_memory_mb = mlx::peak_memory() as f64 / (1024.0 * 1024.0);

        let t2 = Instant::now();
        let post_plan = self.buffers.post_plan.as_ref().unwrap();
        postprocess(&self.buffers.small_mask, post_plan);
        stats.postprocess_ms = t2.elapsed().as_secs_f64() * 1e3;

        if self.opts.memory_limit_mb.is_some() {
            mlx::clear_cache();
        }
        Ok(stats)
    }

    /// Continuous/streaming API: Segment RGB into a user-provided float mask slice
    /// of shape `(width * height)`. Zero dynamic allocations when frame size is stable.
    pub fn segment_rgb_into(
        &mut self,
        rgb: &[u8],
        width: usize,
        height: usize,
        out_mask: &mut [f32],
    ) -> Result<Stats> {
        if out_mask.len() != width * height {
            return Err(Error::Invalid(format!(
                "out_mask buffer is {} elements, expected {}",
                out_mask.len(),
                width * height
            )));
        }
        self.run_pipeline(None, rgb, width, height, |small, plan| {
            preprocess::resize_mask_into(small, plan, out_mask);
        })
    }

    /// Continuous/streaming API: Segment RGB directly into a user-provided RGBA
    /// slice with the predicted mask in the alpha channel. Fused in CPU registers,
    /// zero intermediate full-resolution float buffer, zero heap allocations.
    pub fn segment_into_rgba(
        &mut self,
        rgb: &[u8],
        width: usize,
        height: usize,
        out_rgba: &mut [u8],
    ) -> Result<Stats> {
        if out_rgba.len() != width * height * 4 {
            return Err(Error::Invalid(format!(
                "out_rgba buffer is {} bytes, expected {}",
                out_rgba.len(),
                width * height * 4
            )));
        }
        self.run_pipeline(None, rgb, width, height, |small, plan| {
            preprocess::resize_mask_into_rgba(small, plan, rgb, out_rgba);
        })
    }

    /// Continuous/streaming API: Segment RGB directly into a user-provided BGRA
    /// slice (macOS / GPUI native byte order) with the predicted mask in alpha.
    pub fn segment_into_bgra(
        &mut self,
        rgb: &[u8],
        width: usize,
        height: usize,
        out_bgra: &mut [u8],
    ) -> Result<Stats> {
        if out_bgra.len() != width * height * 4 {
            return Err(Error::Invalid(format!(
                "out_bgra buffer is {} bytes, expected {}",
                out_bgra.len(),
                width * height * 4
            )));
        }
        self.run_pipeline(None, rgb, width, height, |small, plan| {
            preprocess::resize_mask_into_bgra(small, plan, rgb, out_bgra);
        })
    }

    /// Continuous/streaming API: Segment RGB directly into an 8-bit grayscale
    /// alpha matte buffer (`width * height`).
    pub fn segment_into_gray8(
        &mut self,
        rgb: &[u8],
        width: usize,
        height: usize,
        out_gray: &mut [u8],
    ) -> Result<Stats> {
        if out_gray.len() != width * height {
            return Err(Error::Invalid(format!(
                "out_gray buffer is {} bytes, expected {}",
                out_gray.len(),
                width * height
            )));
        }
        self.run_pipeline(None, rgb, width, height, |small, plan| {
            preprocess::resize_mask_into_gray8(small, plan, out_gray);
        })
    }

    /// Segment an interleaved RGB8 buffer.  Returns `(mask_at_model_res,
    /// mask_at_source_res, stats)`.
    pub fn segment_rgb(
        &mut self,
        rgb: &[u8],
        width: usize,
        height: usize,
    ) -> Result<(Mask, Mask, Stats)> {
        let mut up = vec![0f32; width * height];
        let stats = self.segment_rgb_into(rgb, width, height, &mut up)?;
        let (dw, dh) = self.opts.resolution();
        let small = self.buffers.small_mask.clone();
        Ok((
            Mask { width: dw, height: dh, data: small },
            Mask { width, height, data: up },
            stats,
        ))
    }

    /// Segment an image file (any format the `image` crate can decode).
    pub fn segment_file(&mut self, path: impl AsRef<Path>) -> Result<(Mask, Mask, Stats)> {
        let path = path.as_ref();
        let img = image::open(path)
            .map_err(|e| Error::Invalid(format!("cannot open {}: {e}", path.display())))?;
        let rgb = img.to_rgb8();
        let (w, h) = (rgb.width() as usize, rgb.height() as usize);
        self.segment_rgb(rgb.as_raw(), w, h)
    }

    /// Create a new continuous streaming session with temporal deep feature caching.
    pub fn new_stream_session(&self, keyframe_interval: usize) -> StreamSession {
        StreamSession::new(keyframe_interval)
    }

    /// Segment a frame in a continuous stream session, reusing temporal deep features.
    ///
    /// Evaluates shallow features on each frame, while refreshing deep semantic features
    /// every `keyframe_interval` frames or upon rapid motion, reducing frame time by ~60%.
    pub fn segment_stream_rgb(
        &mut self,
        session: &mut StreamSession,
        rgb: &[u8],
        width: usize,
        height: usize,
    ) -> Result<(Mask, Mask, Stats)> {
        let mut up = vec![0f32; width * height];
        let stats = self.segment_stream_rgb_into(session, rgb, width, height, &mut up)?;
        let (dw, dh) = self.opts.resolution();
        let small = self.buffers.small_mask.clone();
        Ok((
            Mask { width: dw, height: dh, data: small },
            Mask { width, height, data: up },
            stats,
        ))
    }

    /// Zero-allocation continuous streaming segmentation directly into an output mask buffer.
    pub fn segment_stream_rgb_into(
        &mut self,
        session: &mut StreamSession,
        rgb: &[u8],
        width: usize,
        height: usize,
        out_mask: &mut [f32],
    ) -> Result<Stats> {
        if out_mask.len() != width * height {
            return Err(Error::Invalid(format!(
                "output mask slice length mismatch: expected {} floats, got {}",
                width * height,
                out_mask.len()
            )));
        }
        self.run_pipeline(Some(session), rgb, width, height, |small, plan| {
            preprocess::resize_mask_into(small, plan, out_mask);
        })
    }

    /// Continuous streaming with fused RGBA composite (zero heap allocations).
    pub fn segment_stream_into_rgba(
        &mut self,
        session: &mut StreamSession,
        rgb: &[u8],
        width: usize,
        height: usize,
        out_rgba: &mut [u8],
    ) -> Result<Stats> {
        if out_rgba.len() != width * height * 4 {
            return Err(Error::Invalid(format!(
                "RGBA buffer size mismatch: expected {} bytes, got {}",
                width * height * 4,
                out_rgba.len()
            )));
        }
        self.run_pipeline(Some(session), rgb, width, height, |small, plan| {
            preprocess::resize_mask_into_rgba(small, plan, rgb, out_rgba);
        })
    }

    /// Continuous streaming with fused BGRA composite (zero heap allocations).
    pub fn segment_stream_into_bgra(
        &mut self,
        session: &mut StreamSession,
        rgb: &[u8],
        width: usize,
        height: usize,
        out_bgra: &mut [u8],
    ) -> Result<Stats> {
        if out_bgra.len() != width * height * 4 {
            return Err(Error::Invalid(format!(
                "BGRA buffer size mismatch: expected {} bytes, got {}",
                width * height * 4,
                out_bgra.len()
            )));
        }
        self.run_pipeline(Some(session), rgb, width, height, |small, plan| {
            preprocess::resize_mask_into_bgra(small, plan, rgb, out_bgra);
        })
    }

    /// Continuous streaming with fused 8-bit grayscale matte output (zero heap allocations).
    pub fn segment_stream_into_gray8(
        &mut self,
        session: &mut StreamSession,
        rgb: &[u8],
        width: usize,
        height: usize,
        out_gray: &mut [u8],
    ) -> Result<Stats> {
        if out_gray.len() != width * height {
            return Err(Error::Invalid(format!(
                "Gray buffer size mismatch: expected {} bytes, got {}",
                width * height,
                out_gray.len()
            )));
        }
        self.run_pipeline(Some(session), rgb, width, height, |small, plan| {
            preprocess::resize_mask_into_gray8(small, plan, out_gray);
        })
    }
}

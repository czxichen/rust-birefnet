//! BiRefNet (portrait matting) — full network assembled on MLX.

pub mod decoder;
pub mod deform;
pub mod kernels;
pub mod ops;
pub mod swin;
pub mod weights;

use std::cell::{Cell, RefCell};
use std::ops::Deref;
use std::path::Path;
use std::sync::Arc;

use crate::mlx::{self as m, Array, CompiledFn, DType, Stream};
use crate::safetensors::SafeTensors;

pub struct ModelOptions {
    /// fp16 (default) or fp32 for maximum numerical fidelity.
    pub dtype: DType,
    /// Windows per attention chunk.  Larger is faster, smaller bounds peak
    /// memory.  0 disables chunking.
    pub attn_chunk: i32,
    /// Row bands for the full-resolution decoder tail (1 = no tiling).
    pub tail_bands: i32,
    /// Fast mode: skips secondary half-scale backbone pass (~15-20% faster, >99.8% mask IoU).
    pub fast: bool,
    /// Quantize Swin Stage 2/3 linear weights to 8-bit affine (`group_size=64`)
    /// to cut weight memory footprint (~33-40%) and load time, at a ~5-6% latency trade-off.
    pub quantize_8bit: bool,
}

impl Default for ModelOptions {
    fn default() -> Self {
        Self {
            dtype: DType::F16,
            attn_chunk: 0,
            tail_bands: 4,
            fast: false,
            quantize_8bit: false,
        }
    }
}

pub struct BiRefNetInner {
    pub stream: Stream,
    pub bb: swin::Swin,
    pub squeeze: decoder::BasicDecBlk,
    /// Lazily-folded `squeeze.conv_in` for `fast` mode where Stage 2 & 3
    /// features are single-scale (avoids duplicating `x3` and `x4` channels and
    /// cuts `squeeze.conv_in` FLOPs by 40%).
    pub squeeze_conv_in_fast: std::sync::OnceLock<ops::Conv2d>,
    pub decoder: decoder::Decoder,
    /// How many encoder scales are fed into the deep feature (`cxt`).
    pub cxt_count: usize,
    pub fast: Cell<bool>,
}

pub struct BiRefNet {
    pub inner: Arc<BiRefNetInner>,
    pub compiled: RefCell<Option<CompiledFn>>,
    pub compiled_extract_p3: RefCell<Option<CompiledFn>>,
    pub compiled_cached_p3: RefCell<Option<CompiledFn>>,
}

// SAFETY: MLX arrays are immutable handles with atomic refcounting; the model
// owns all of its arrays and is only used through `&self`/`&mut self`, so it is
// sound to *move* a model to another thread.  It is deliberately not `Sync`
// (concurrent evaluation on the same stream is not supported).
unsafe impl Send for BiRefNetInner {}
unsafe impl Send for BiRefNet {}

impl Deref for BiRefNet {
    type Target = BiRefNetInner;
    fn deref(&self) -> &Self::Target {
        &self.inner
    }
}

impl BiRefNetInner {
    fn get_squeeze_conv_in_fast(&self, c_shallow: i32, c2_single: i32, c3_single: i32) -> &ops::Conv2d {
        self.squeeze_conv_in_fast.get_or_init(|| {
            let s = &self.stream;
            let w = &self.squeeze.conv_in.w; // (O, 3, 3, c_shallow + 2*c2_single + 2*c3_single)
            let mut parts: Vec<Array> = Vec::with_capacity(3);
            if c_shallow > 0 {
                parts.push(m::slice_axis(w, 3, 0, c_shallow, s));
            }
            let mut off = c_shallow;
            if c2_single > 0 {
                let a = m::slice_axis(w, 3, off, off + c2_single, s);
                let b = m::slice_axis(w, 3, off + c2_single, off + 2 * c2_single, s);
                parts.push(m::add(&a, &b, s));
                off += 2 * c2_single;
            }
            let a = m::slice_axis(w, 3, off, off + c3_single, s);
            let b = m::slice_axis(w, 3, off + c3_single, off + 2 * c3_single, s);
            parts.push(m::add(&a, &b, s));
            let refs: Vec<&Array> = parts.iter().collect();
            let wf = m::contiguous(&m::concatenate(&refs, 3, s), s);
            wf.eval();
            ops::Conv2d {
                w: wf,
                b: self.squeeze.conv_in.b.clone(),
                stride: 1,
                padding: 1,
                dilation: 1,
            }
        })
    }

    fn build_cat_feats(&self, image: &Array, feats: &[Array]) -> Vec<Array> {
        let s = &self.stream;
        if self.fast.get() && !ops::dump_enabled() {
            // Hybrid multi-scale: evaluate true half-scale shallow Stage 0 & 1
            // (~20 ms at 1024^2, ~8 ms at 576x1024 — cutting error by ~50%) while
            // skipping half-scale Stage 2 & 3 (~91 ms) and folding duplicated
            // deep channels via `lateral4_fast` and `squeeze_conv_in_fast`.
            let sh = image.shape();
            let (h, w) = (sh[1], sh[2]);
            let half = ops::resize_bilinear_ac(image, h / 2, w / 2, s);
            let (h0, h1) = self.bb.forward_shallow(&half, s);
            let u0 = ops::resize_bilinear_ac(&h0, feats[0].shape()[1], feats[0].shape()[2], s);
            let u1 = ops::resize_bilinear_ac(&h1, feats[1].shape()[1], feats[1].shape()[2], s);
            vec![
                m::concatenate(&[&feats[0], &u0], 3, s),
                m::concatenate(&[&feats[1], &u1], 3, s),
                feats[2].clone(),
                feats[3].clone(),
            ]
        } else if self.fast.get() {
            let sh = image.shape();
            let (h, w) = (sh[1], sh[2]);
            ops::set_dump_active(false);
            let half = ops::resize_bilinear_ac(image, h / 2, w / 2, s);
            let (h0, h1) = self.bb.forward_shallow(&half, s);
            ops::set_dump_active(true);
            let u0 = ops::resize_bilinear_ac(&h0, feats[0].shape()[1], feats[0].shape()[2], s);
            let u1 = ops::resize_bilinear_ac(&h1, feats[1].shape()[1], feats[1].shape()[2], s);
            vec![
                m::concatenate(&[&feats[0], &u0], 3, s),
                m::concatenate(&[&feats[1], &u1], 3, s),
                m::concatenate(&[&feats[2], &feats[2]], 3, s),
                m::concatenate(&[&feats[3], &feats[3]], 3, s),
            ]
        } else {
            let sh = image.shape();
            let (h, w) = (sh[1], sh[2]);
            ops::set_dump_active(false);
            let half = ops::resize_bilinear_ac(image, h / 2, w / 2, s);
            let feats_half = self.bb.forward(&half, s);
            ops::set_dump_active(true);
            let mut cat_feats = Vec::with_capacity(4);
            for (full, half_f) in feats.iter().zip(feats_half.iter()) {
                let up = ops::resize_bilinear_ac(half_f, full.shape()[1], full.shape()[2], s);
                cat_feats.push(m::concatenate(&[full, &up], 3, s));
            }
            cat_feats
        }
    }

    fn build_cat_shallow(&self, image: &Array, feat0: &Array, feat1: &Array) -> (Array, Array) {
        let s = &self.stream;
        if self.fast.get() {
            let make = |full: &Array| {
                let sh = full.shape();
                let (h, w) = (sh[1], sh[2]);
                let down = ops::resize_bilinear_ac(full, h / 2, w / 2, s);
                let up = ops::resize_bilinear_ac(&down, h, w, s);
                m::concatenate(&[full, &up], 3, s)
            };
            (make(feat0), make(feat1))
        } else {
            let sh = image.shape();
            let (h, w) = (sh[1], sh[2]);
            let half = ops::resize_bilinear_ac(image, h / 2, w / 2, s);
            let (h0, h1) = self.bb.forward_shallow(&half, s);
            let u0 = ops::resize_bilinear_ac(&h0, feat0.shape()[1], feat0.shape()[2], s);
            let u1 = ops::resize_bilinear_ac(&h1, feat1.shape()[1], feat1.shape()[2], s);
            (
                m::concatenate(&[feat0, &u0], 3, s),
                m::concatenate(&[feat1, &u1], 3, s),
            )
        }
    }

    pub fn forward_from_feats_extract_p3(&self, image: &Array, feats: &[Array]) -> (Array, Array) {
        let s = &self.stream;
        let cat_feats = self.build_cat_feats(image, feats);

        // Context injection: deepest feature concatenated with the (upsampled)
        // shallower scales.
        let x4 = &cat_feats[3];
        let (h4, w4) = (x4.shape()[1], x4.shape()[2]);
        let mut parts: Vec<Array> = Vec::new();
        for f in cat_feats.iter().take(3).skip(3 - self.cxt_count) {
            parts.push(ops::resize_bilinear_ac(f, h4, w4, s));
        }
        parts.push(x4.clone());
        let refs: Vec<&Array> = parts.iter().collect();
        let x4c = m::concatenate(&refs, 3, s);
        ops::dump("enc.x4_squeeze_in", &x4c, s);
        let x4s = if x4c.shape()[3] < self.squeeze.conv_in.w.shape()[3] {
            let start = 3 - self.cxt_count;
            let mut c_shallow = 0i32;
            for f in cat_feats.iter().take(2).skip(start) {
                c_shallow += f.shape()[3];
            }
            let c2 = if self.cxt_count >= 1 { cat_feats[2].shape()[3] } else { 0 };
            let c3 = x4.shape()[3];
            let fast_cin = self.get_squeeze_conv_in_fast(c_shallow, c2, c3);
            let y = m::relu(&fast_cin.forward(&x4c, s), s);
            let y = self.squeeze.aspp.forward(&y, s);
            self.squeeze.conv_out.forward(&y, s)
        } else {
            self.squeeze.forward(&x4c, s)
        };
        ops::dump("enc.squeeze", &x4s, s);

        let feats3 = vec![
            cat_feats[0].clone(),
            cat_feats[1].clone(),
            cat_feats[2].clone(),
            x4s,
        ];
        let (logits, p3) = self.decoder.forward_extract_p3(image, &feats3, s);
        ops::dump("dec.p1_out.logits", &logits, s);
        (logits, p3)
    }

    pub fn forward_from_feats(&self, image: &Array, feats: &[Array]) -> Array {
        self.forward_from_feats_extract_p3(image, feats).0
    }

    fn stage2_default_for_mode(&self) -> Option<usize> {
        if self.fast.get() {
            Some(16)
        } else {
            None
        }
    }

    fn forward_eager(&self, image: &Array) -> Array {
        let feats = self
            .bb
            .forward_with_stage2_default(image, self.stage2_default_for_mode(), &self.stream);
        self.forward_from_feats(image, &feats)
    }
}

impl BiRefNet {
    pub fn load(dir: impl AsRef<Path>, opts: &ModelOptions) -> std::io::Result<Self> {
        let path = dir.as_ref().join("model.safetensors");
        let st = SafeTensors::open(&path).map_err(|e| {
            std::io::Error::new(
                e.kind(),
                format!("cannot read {}: {e}", path.display()),
            )
        })?;
        validate_checkpoint(&st)?;
        let stream = Stream::default_fastest();
        let bb = {
            let s = &stream;
            swin::Swin::load(&st, s, opts.dtype, opts.quantize_8bit)
        };
        let l = weights::Loader::new(&st, opts.dtype, &stream);
        let squeeze = decoder::BasicDecBlk::load(&l, "squeeze_module.0", None, &stream);
        let mut decoder = decoder::Decoder::load(&l, &stream);
        decoder.tail_bands = opts.tail_bands.max(1);
        bb.chunk.set(opts.attn_chunk);

        // Derive `cxt_num` from the squeeze module's input width:
        // squeeze_in = x4_dim + sum(trailing encoder scales).
        let squeeze_in = squeeze.conv_in.w.shape()[3];
        let x4_dim = {
            let n = st.shape("bb.norm3.weight").unwrap()[0] as i32;
            n * 2
        };
        let extra = squeeze_in - x4_dim;
        let mut cxt_count = 0usize;
        let mut acc = 0i32;
        for i in (0..3).rev() {
            let dim = st.shape(&format!("bb.norm{i}.weight")).unwrap()[0] as i32 * 2;
            acc += dim;
            cxt_count += 1;
            if acc == extra {
                break;
            }
        }
        if acc != extra {
            cxt_count = 3;
        }

        #[allow(clippy::arc_with_non_send_sync)]
        let inner = Arc::new(BiRefNetInner {
            stream,
            bb,
            squeeze,
            squeeze_conv_in_fast: std::sync::OnceLock::new(),
            decoder,
            cxt_count,
            fast: Cell::new(opts.fast),
        });
        crate::mlx::clear_cache();
        Ok(Self {
            inner,
            compiled: RefCell::new(None),
            compiled_extract_p3: RefCell::new(None),
            compiled_cached_p3: RefCell::new(None),
        })
    }

    fn invalidate_compiled(&self) {
        *self.compiled.borrow_mut() = None;
        *self.compiled_extract_p3.borrow_mut() = None;
        *self.compiled_cached_p3.borrow_mut() = None;
    }

    pub fn set_attn_chunk(&self, chunk: i32) {
        if self.inner.bb.chunk.get() != chunk {
            self.inner.bb.chunk.set(chunk);
            self.invalidate_compiled();
        }
    }

    pub fn set_fast(&self, fast: bool) {
        if self.inner.fast.get() != fast {
            self.inner.fast.set(fast);
            self.invalidate_compiled();
        }
    }

    pub fn set_stage_blocks(&self, stage: usize, n: Option<usize>) {
        if self.inner.bb.stage_blocks(stage) != Some(n) {
            self.inner.bb.set_stage_blocks(stage, n);
            self.invalidate_compiled();
        }
    }

    pub fn fast(&self) -> bool {
        self.inner.fast.get()
    }

    fn compile_disabled() -> bool {
        static NO_COMPILE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *NO_COMPILE.get_or_init(|| std::env::var_os("BIREFNET_NO_COMPILE").is_some())
            || ops::dump_enabled()
    }

    fn ensure_masks_for(&self, image: &Array) {
        let sh = image.shape();
        let (h, w) = (sh[1], sh[2]);
        self.inner.bb.ensure_masks(h, w, &self.inner.stream);
        let half_stages = if self.inner.fast.get() {
            2
        } else {
            self.inner.bb.stages.len()
        };
        self.inner
            .bb
            .ensure_masks_up_to(h / 2, w / 2, half_stages, &self.inner.stream);
    }

    /// NHWC fp16/fp32 image in `[-2.2, 2.7]` (normalised with ImageNet stats)
    /// -> logits `(1,H,W,1)`, pre-sigmoid.
    pub fn forward(&self, image: &Array) -> Array {
        self.try_forward(image)
            .unwrap_or_else(|e| panic!("MLX error: {e}"))
    }

    pub fn try_forward(&self, image: &Array) -> Result<Array, String> {
        if Self::compile_disabled() {
            return Ok(self.inner.forward_eager(image));
        }
        self.ensure_masks_for(image);

        let mut comp = self.compiled.borrow_mut();
        let cfn = comp.get_or_insert_with(|| {
            let inner = self.inner.clone();
            CompiledFn::new(move |ins: &[Array]| vec![inner.forward_eager(&ins[0])], false)
        });
        Ok(cfn.try_call(&[image])?.pop().unwrap())
    }

    /// Keyframe forward pass returning `(logits, p3, kf_guide)` where `p3` is
    /// the deep decoder output (`H/16 x W/16`) and `kf_guide` (`H/8 x W/8 x 3`)
    /// is the compact reference image used for bilateral optical-flow `p3` warping
    /// on subsequent streaming non-keyframes.
    pub fn try_forward_extract_p3(&self, image: &Array) -> Result<(Array, Array, Array), String> {
        if Self::compile_disabled() {
            let s = &self.inner.stream;
            let feats = self.inner.bb.forward_with_stage2_default(
                image,
                self.inner.stage2_default_for_mode(),
                s,
            );
            let (logits, p3) = self.inner.forward_from_feats_extract_p3(image, &feats);
            let p3_sh = p3.shape();
            let kf_guide = ops::resize_bilinear_ac(image, p3_sh[1] * 4, p3_sh[2] * 4, s);
            return Ok((logits, p3, kf_guide));
        }
        self.ensure_masks_for(image);

        let mut comp = self.compiled_extract_p3.borrow_mut();
        let cfn = comp.get_or_insert_with(|| {
            let inner = self.inner.clone();
            CompiledFn::new(
                move |ins: &[Array]| {
                    let s = &inner.stream;
                    let feats = inner.bb.forward_with_stage2_default(
                        &ins[0],
                        inner.stage2_default_for_mode(),
                        s,
                    );
                    let (logits, p3) = inner.forward_from_feats_extract_p3(&ins[0], &feats);
                    let p3_sh = p3.shape();
                    let kf_guide = ops::resize_bilinear_ac(&ins[0], p3_sh[1] * 4, p3_sh[2] * 4, s);
                    vec![logits, p3, kf_guide]
                },
                false,
            )
        });
        let mut outs = cfn.try_call(&[image])?;
        let kf_guide = outs.pop().unwrap();
        let p3 = outs.pop().unwrap();
        let logits = outs.pop().unwrap();
        Ok((logits, p3, kf_guide))
    }

    /// Fast streaming non-keyframe forward pass reusing cached Decoder `p3`
    /// aligned via GPU bilateral patch optical flow (~0.20 ms).
    /// Skips Swin Stage 2 & 3, `squeeze`, Decoder `block4`, and Decoder `block3`.
    pub fn try_forward_with_cached_p3(
        &self,
        image: &Array,
        cached_p3: &Array,
        kf_guide: &Array,
    ) -> Result<Array, String> {
        if Self::compile_disabled() {
            let s = &self.inner.stream;
            let p3_sh = cached_p3.shape();
            let cur_guide = ops::resize_bilinear_ac(image, p3_sh[1] * 4, p3_sh[2] * 4, s);
            let p3_aligned = kernels::bilateral_warp_p3(cached_p3, kf_guide, &cur_guide, s);
            let (feat0, feat1) = self.inner.bb.forward_shallow(image, s);
            let (x1, x2) = self.inner.build_cat_shallow(image, &feat0, &feat1);
            return Ok(self.inner.decoder.forward_from_p3(image, &x1, &x2, &p3_aligned, s));
        }
        self.ensure_masks_for(image);

        let mut comp = self.compiled_cached_p3.borrow_mut();
        let cfn = comp.get_or_insert_with(|| {
            let inner = self.inner.clone();
            CompiledFn::new(
                move |ins: &[Array]| {
                    let s = &inner.stream;
                    let p3_sh = ins[1].shape();
                    let cur_guide = ops::resize_bilinear_ac(&ins[0], p3_sh[1] * 4, p3_sh[2] * 4, s);
                    let p3_aligned = kernels::bilateral_warp_p3(&ins[1], &ins[2], &cur_guide, s);
                    let (feat0, feat1) = inner.bb.forward_shallow(&ins[0], s);
                    let (x1, x2) = inner.build_cat_shallow(&ins[0], &feat0, &feat1);
                    vec![inner.decoder.forward_from_p3(&ins[0], &x1, &x2, &p3_aligned, s)]
                },
                false,
            )
        });
        Ok(cfn.try_call(&[image, cached_p3, kf_guide])?.pop().unwrap())
    }
}

/// Cheap sanity check that this really is a BiRefNet `safetensors` file, so a
/// wrong directory produces a clear error instead of a panic deep in the
/// weight loader.
fn validate_checkpoint(st: &SafeTensors) -> std::io::Result<()> {
    let required = [
        "bb.patch_embed.proj.weight",
        "bb.patch_embed.norm.weight",
        "bb.norm0.weight",
        "bb.norm3.weight",
        "squeeze_module.0.conv_in.weight",
        "squeeze_module.0.conv_out.weight",
        "decoder.decoder_block1.conv_in.weight",
        "decoder.decoder_block4.conv_out.weight",
        "decoder.conv_out1.0.weight",
        "decoder.ipt_blk5.conv1.weight",
        "bb.layers.2.blocks.0.attn.relative_position_bias_table",
    ];
    let missing: Vec<&str> = required.iter().copied().filter(|n| !st.has(n)).collect();
    if !missing.is_empty() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!(
                "{} does not look like a BiRefNet checkpoint (missing: {})",
                "model.safetensors",
                missing.join(", ")
            ),
        ));
    }
    Ok(())
}

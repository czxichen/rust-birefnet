//! Deformable convolution, bit-exact with `torchvision.ops.deform_conv2d`.
//!
//! BiRefNet's `ASPPDeformable` uses it with `offset_groups = 1`, `stride = 1`
//! and `modulation` enabled.  The offset tensor holds `2*kh*kw` channels
//! ordered as `(dy, dx)` pairs, one pair per kernel position, matching
//! torchvision's CUDA/CPU kernel.
//!
//! Sampling reproduces torchvision's `bilinear_interpolate`: a sample whose
//! coordinate is outside `[-1, H) x [-1, W)` contributes zero, and each of the
//! four corners is individually zeroed when it falls outside the input.

use crate::mlx::{self as m, Array, Stream};

pub struct DeformConv {
    /// Regular conv weight repacked for GEMM: `(kh * kw * Cin, Cout)`.
    pub wp: Array,
    /// Folded bias (BatchNorm is folded into `w`/`b` at load), `(Cout,)`.
    pub b: Option<Array>,
    /// Offset and modulator convs packed into one `(3*kh*kw, kh, kw, Cin)`
    /// conv: they share the same input, so a single kernel launch computes
    /// both (and the result is split along the channel axis).
    pub om_w: Array,
    pub om_b: Array,
    /// Transposed `(Cin, 3)` view for `k=1, pad=0, stride=1` so `om` runs via
    /// fused `addmm` instead of an unaligned 3-channel `conv2d_nhwc` + `add`.
    pub om_linear_w: Option<Array>,
    pub kh: i32,
    pub kw: i32,
    pub padding: i32,
    pub stride: i32,
}

fn deform_chunk_elems() -> usize {
    static ELEMS: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *ELEMS.get_or_init(|| {
        std::env::var("BIREFNET_DEFORM_CHUNK_ELEMS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(24_000_000)
    })
}

impl DeformConv {
    pub fn load(
        l: &super::weights::Loader,
        prefix: &str,
        bn: Option<&str>,
        padding: i32,
    ) -> Self {
        // `Loader::conv_packed_gemm` folds the trailing BatchNorm into the
        // regular conv weight and packs `(kh*kw*Cin, Cout)` directly on CPU.
        let reg = l.conv_packed_gemm(&format!("{prefix}.regular_conv.weight"), bn);
        let shape = l.st.shape(&format!("{prefix}.regular_conv.weight")).unwrap();
        let (_cout, cin, kh, kw) = (
            shape[0] as i32,
            shape[1] as i32,
            shape[2] as i32,
            shape[3] as i32,
        );
        let off = l.conv(&format!("{prefix}.offset_conv.weight"), None);
        let modu = l.conv(&format!("{prefix}.modulator_conv.weight"), None);
        let (om_w, om_b, om_linear_w) = with_loader_stream(|st| {
            let mut om_w = concat_channels(&off.w, &modu.w, st);
            let mut om_b = concat_bias(
                &off.b.expect("offset conv bias"),
                &modu.b.expect("modulator conv bias"),
            );
            // Pad k=7 (Cout=147) to 160 so MLX's implicit-GEMM conv2d hits an
            // aligned 32-wide output tile (22.2 ms -> 16.8 ms at 256x256).
            if kh == 7 && kw == 7 {
                let pad_ch = 160 - 3 * kh * kw;
                let zw = m::Array::zeros(&[pad_ch, kh, kw, cin], om_w.dtype(), st);
                let zb = m::Array::zeros(&[pad_ch], om_b.dtype(), st);
                om_w = m::concatenate(&[&om_w, &zw], 0, st);
                om_b = m::concatenate(&[&om_b, &zb], 0, st);
            }
            let om_lin = if kh == 1 && kw == 1 && padding == 0 {
                // om_w is (3, 1, 1, Cin) -> reshape (3, Cin) -> transpose (Cin, 3)
                let w2d = m::reshape(&om_w, &[3, cin], st);
                let wt = m::contiguous(&m::transpose(&w2d, st), st);
                wt.eval();
                Some(wt)
            } else {
                None
            };
            om_w.eval();
            om_b.eval();
            (om_w, om_b, om_lin)
        });
        Self {
            wp: reg.w,
            b: reg.b,
            om_w,
            om_b,
            om_linear_w,
            kh,
            kw,
            padding,
            stride: 1,
        }
    }

    /// Fused-kernel implementation: MLX launches one thread per (row, col,
    /// tap, 8-channel group) that reads `om` directly, computes
    /// `2*sigmoid(mod)` and the four bilinear reads in registers, then a
    /// single `addmm` contracts `(rows*W, kk*Cin) x (kk*Cin, Cout) + bias`.
    fn forward_fused(&self, x: &Array, om: &Array, s: &Stream) -> Array {
        let sh = x.shape();
        let (b, h, w, cin) = (sh[0], sh[1], sh[2], sh[3]);
        let cout = self.wp.shape()[1];
        let kk = self.kh * self.kw;
        let wp = &self.wp;

        let target_elems = deform_chunk_elems();
        let per_row = (w * kk * cin).max(1) as usize;
        let rows = (target_elems / per_row).clamp(1, h.max(1) as usize) as i32;
        let mut chunks: Vec<Array> = Vec::new();
        let mut r0 = 0;
        while r0 < h {
            let r1 = (r0 + rows).min(h);
            let om_c = m::slice_axis(om, 1, r0, r1, s);
            let sample = super::kernels::deform_sample_om(
                x,
                &om_c,
                r0,
                self.kh,
                self.kw,
                self.padding,
                s,
            );
            let s2d = m::reshape(&sample, &[b * (r1 - r0) * w, kk * cin], s);
            let mm = match &self.b {
                Some(bias) => m::addmm(bias, &s2d, wp, 1.0, 1.0, s),
                None => m::matmul(&s2d, wp, s),
            };
            chunks.push(m::reshape(&mm, &[b, (r1 - r0) * w, cout], s));
            r0 = r1;
        }
        let out = concat_chunks(chunks, s);
        m::reshape(&out, &[b, h, w, cout], s)
    }

    /// Vectorised deformable convolution.
    ///
    /// All `kh*kw` taps are processed together: coordinates are computed for
    /// the whole `(B,H,W,taps)` grid at once, the four bilinear corners are
    /// gathered with four `take_axis` calls per output-row chunk, and the
    /// per-tap weighted samples are contracted with a single matmul of shape
    /// `(taps*Cin, Cout)`.  This keeps the graph at a few hundred nodes instead
    /// of the ~12k a per-tap loop would produce, which matters because Metal
    /// kernel dispatch dominates for the small ASPP feature maps.
    pub fn forward(&self, x: &Array, s: &Stream) -> Array {
        self.forward_with_om_relu(x, None, false, s)
    }

    /// Run deformable conv with optional pre-computed `om` (e.g. fused dual
    /// `k=1` linear projection in `AsppDeformable`) and optional fused `ReLU`.
    pub fn forward_with_om_relu(
        &self,
        x: &Array,
        pre_om: Option<Array>,
        relu: bool,
        s: &Stream,
    ) -> Array {
        let sh = x.shape();
        let (b, h, w, cin) = (sh[0], sh[1], sh[2], sh[3]);
        let cout = self.wp.shape()[1];
        let (kh, kw) = (self.kh, self.kw);
        let kk = kh * kw;

        let om = match pre_om {
            Some(o) => o,
            None => {
                if let Some(om_wt) = &self.om_linear_w {
                    let x2d = m::reshape(x, &[b * h * w, cin], s);
                    let y2d = m::addmm(&self.om_b, &x2d, om_wt, 1.0, 1.0, s);
                    m::reshape(&y2d, &[b, h, w, 3 * kk], s)
                } else {
                    let conv = m::conv2d_nhwc(x, &self.om_w, self.stride, self.padding, 1, 1, s);
                    m::add(&conv, &self.om_b, s)
                }
            }
        };

        // Fastest FP16 path: single-pass hardware `simdgroup_matrix` implicit
        // GEMM with inline bilinear sampling and fused bias + ReLU (zero
        // global `sample` intermediate buffer).
        if let Some(ref b_arr) = self.b {
            if super::kernels::deform_enabled(s)
                && x.dtype() == m::DType::F16
                && cin == 64
                && cout % 256 == 0
                && (kh == 1 || kh == 3 || kh == 5 || kh == 7)
            {
                return super::kernels::deform_fused_gemm_f16(
                    x,
                    &om,
                    &self.wp,
                    b_arr,
                    kh,
                    kw,
                    self.padding,
                    relu,
                    s,
                );
            }
        }

        // FP32 / general channel-count Metal sampling path.
        if super::kernels::deform_enabled(s)
            && super::kernels::dtype_ok_pub(x.dtype())
            && cin % 8 == 0
            && (kh == 1 || kh == 3 || kh == 5 || kh == 7)
        {
            let y = self.forward_fused(x, &om, s);
            return if relu { m::relu(&y, s) } else { y };
        }

        let offset = m::slice_axis(&om, 3, 0, 2 * kk, s);
        let mod_raw = m::slice_axis(&om, 3, 2 * kk, 3 * kk, s);
        let modulator = m::mul_scalar(&m::sigmoid(&mod_raw, s), 2.0, s); // (B,H,W,kk)

        // Split (dy, dx) pairs: (B,H,W,kk,2) -> dy (B,H,W,kk), dx likewise.
        let off = m::reshape(&offset, &[b, h, w, kk, 2], s);
        let dy = m::squeeze_axis(&m::slice_axis(&off, 4, 0, 1, s), 4, s);
        let dx = m::squeeze_axis(&m::slice_axis(&off, 4, 1, 2, s), 4, s);

        // Base sampling grid per tap: h - padding + ki, w - padding + kj.
        let mut by = Vec::with_capacity((h * kk) as usize);
        let mut bx = Vec::with_capacity((w * kk) as usize);
        for y in 0..h {
            for p in 0..kk {
                by.push((y - self.padding + p / kw) as f32);
            }
        }
        for xx in 0..w {
            for p in 0..kk {
                bx.push((xx - self.padding + p % kw) as f32);
            }
        }
        let base_y = Array::from_f32(&by, &[1, h, 1, kk]);
        let base_x = Array::from_f32(&bx, &[1, 1, w, kk]);

        let cy = m::astype(&dy, m::DType::F32, s);
        let cy = m::add(&cy, &base_y, s);
        let cx = m::astype(&dx, m::DType::F32, s);
        let cx = m::add(&cx, &base_x, s);

        // inside = (cy > -1) & (cy < H) & (cx > -1) & (cx < W)
        let inside = {
            let m1 = Array::scalar_f32(-1.0);
            let hh = Array::scalar_f32(h as f32);
            let ww = Array::scalar_f32(w as f32);
            let a = m::greater(&cy, &m1, s);
            let b_ = m::less(&cy, &hh, s);
            let c = m::greater(&cx, &m1, s);
            let d = m::less(&cx, &ww, s);
            let ab = m::logical_and(&a, &b_, s);
            let cd = m::logical_and(&c, &d, s);
            m::logical_and(&ab, &cd, s)
        };

        let y0f = m::floor(&cy, s);
        let x0f = m::floor(&cx, s);
        let lh = m::sub(&cy, &y0f, s);
        let lw = m::sub(&cx, &x0f, s);
        let one = Array::scalar_f32(1.0);
        let hh_w = m::sub(&one, &lh, s);
        let hw_w = m::sub(&one, &lw, s);

        let y0 = m::astype(&y0f, m::DType::I32, s);
        let x0 = m::astype(&x0f, m::DType::I32, s);
        let ione = Array::scalar_i32(1);
        let y1 = m::add(&y0, &ione, s);
        let x1 = m::add(&x0, &ione, s);
        let zero_i = Array::scalar_i32(0);
        let hmax_i = Array::scalar_i32(h - 1);
        let wmax_i = Array::scalar_i32(w - 1);
        let clamp = |v: &Array, lo: &Array, hi: &Array| m::minimum(&m::maximum(v, lo, s), hi, s);
        let y0c = clamp(&y0, &zero_i, &hmax_i);
        let y1c = clamp(&y1, &zero_i, &hmax_i);
        let x0c = clamp(&x0, &zero_i, &wmax_i);
        let x1c = clamp(&x1, &zero_i, &wmax_i);

        let y0ok = m::greater_equal(&y0, &zero_i, s);
        let x0ok = m::greater_equal(&x0, &zero_i, s);
        let y1ok = m::less_equal(&y1, &hmax_i, s);
        let x1ok = m::less_equal(&x1, &wmax_i, s);
        let vy0x0 = m::logical_and(&inside, &m::logical_and(&y0ok, &x0ok, s), s);
        let vy0x1 = m::logical_and(&inside, &m::logical_and(&y0ok, &x1ok, s), s);
        let vy1x0 = m::logical_and(&inside, &m::logical_and(&y1ok, &x0ok, s), s);
        let vy1x1 = m::logical_and(&inside, &m::logical_and(&y1ok, &x1ok, s), s);

        // interpolation weight * validity * modulator, per tap
        let f32m = |a: &Array| m::astype(a, m::DType::F32, s);
        let corner = |wy: &Array, wx: &Array, valid: &Array| {
            m::mul(&m::mul(&m::mul(wy, wx, s), &f32m(valid), s), &modulator, s)
        };
        let w00 = corner(&hh_w, &hw_w, &vy0x0);
        let w01 = corner(&hh_w, &lw, &vy0x1);
        let w10 = corner(&lh, &hw_w, &vy1x0);
        let w11 = corner(&lh, &lw, &vy1x1);

        let wscalar = Array::scalar_i32(w);
        let idx_of = |yy: &Array, xx: &Array| -> Array {
            let i = m::add(&m::mul(yy, &wscalar, s), xx, s);
            m::reshape(&i, &[b, h * w * kk], s)
        };
        let i00 = idx_of(&y0c, &x0c);
        let i01 = idx_of(&y0c, &x1c);
        let i10 = idx_of(&y1c, &x0c);
        let i11 = idx_of(&y1c, &x1c);
        let x_flat = m::reshape(x, &[b, h * w, cin], s);

        // (kk*Cin, Cout) contraction matrix from the (kk, Cin, Cout) weights
        let wp = &self.wp;

        // Cast/reshape the per-tap weights once (they are views after this).
        let x_dt = x.dtype();
        let target_w_dt = if x_dt == m::DType::F32 {
            m::DType::F32
        } else {
            m::DType::F16
        };
        let prep = |a: &Array| -> Array {
            let q = m::astype(a, target_w_dt, s);
            m::reshape(&q, &[b, h * w * kk, 1], s)
        };
        let w00 = prep(&w00);
        let w01 = prep(&w01);
        let w10 = prep(&w10);
        let w11 = prep(&w11);

        // Chunk output rows so the (rows*W*kk*Cin) sample buffer stays bounded.
        let target_elems = deform_chunk_elems();
        let per_row = (w * kk * cin).max(1) as usize;
        let rows = (target_elems / per_row).clamp(1, h.max(1) as usize) as i32;
        let mut chunks: Vec<Array> = Vec::new();
        let mut r0 = 0;
        while r0 < h {
            let r1 = (r0 + rows).min(h);
            let s0 = r0 * w * kk;
            let s1 = r1 * w * kk;
            let sl = |a: &Array, ax: i32, lo: i32, hi: i32| m::slice_axis(a, ax, lo, hi, s);

            // gather the four corners for all taps of these output rows
            let g = |idx: &Array| -> Array {
                let ic = sl(idx, 1, s0, s1);
                m::take_axis(&x_flat, &ic, 1, s) // (B, rows*W*kk, Cin)
            };
            let wv = |a: &Array| sl(a, 1, s0, s1);
            let g00 = g(&i00);
            let g01 = g(&i01);
            let g10 = g(&i10);
            let g11 = g(&i11);
            let s00 = m::mul(&g00, &wv(&w00), s);
            let s01 = m::mul(&g01, &wv(&w01), s);
            let s10 = m::mul(&g10, &wv(&w10), s);
            let s11 = m::mul(&g11, &wv(&w11), s);
            let sample = m::add(&m::add(&s00, &s01, s), &m::add(&s10, &s11, s), s);
            // (B, rows*W*kk, Cin) -> (B, rows*W, kk*Cin) -> (B, rows*W, Cout)
            let sample = m::reshape(&sample, &[b, (r1 - r0) * w, kk * cin], s);
            chunks.push(m::matmul(&sample, wp, s));
            r0 = r1;
        }
        let out = if chunks.len() == 1 {
            chunks.pop().unwrap()
        } else {
            let refs: Vec<&Array> = chunks.iter().collect();
            m::concatenate(&refs, 1, s)
        };
        let mut y = m::reshape(&out, &[b, h, w, cout], s);
        if let Some(bias) = &self.b {
            y = m::add(&y, bias, s);
        }
        if relu {
            m::relu(&y, s)
        } else {
            y
        }
    }
}

fn concat_chunks(mut chunks: Vec<Array>, s: &Stream) -> Array {
    if chunks.len() == 1 {
        return chunks.pop().unwrap();
    }
    let refs: Vec<&Array> = chunks.iter().collect();
    m::concatenate(&refs, 1, s)
}

/// Concatenate two conv weights along the output-channel axis.
fn concat_channels(a: &Array, b: &Array, s: &Stream) -> Array {
    m::concatenate(&[a, b], 0, s)
}

fn concat_bias(a: &Array, b: &Array) -> Array {
    let mut v = a.to_f32_vec();
    v.extend_from_slice(&b.to_f32_vec());
    match a.dtype() {
        m::DType::F16 => Array::from_f16(
            &v.iter().map(|&x| half::f16::from_f32(x)).collect::<Vec<_>>(),
            &[v.len() as i32],
        ),
        _ => Array::from_f32(&v, &[v.len() as i32]),
    }
}

/// Weight loading happens before the model stream exists; a temporary stream
/// is enough for the concatenation.
fn with_loader_stream<R>(f: impl FnOnce(&Stream) -> R) -> R {
    use std::cell::RefCell;
    thread_local! {
        static S: RefCell<Option<Stream>> = const { RefCell::new(None) };
    }
    S.with(|c| {
        let mut b = c.borrow_mut();
        if b.is_none() {
            *b = Some(Stream::default_fastest());
        }
        f(b.as_ref().unwrap())
    })
}

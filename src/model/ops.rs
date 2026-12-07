//! Numeric building blocks shared by backbone and decoder.
//!
//! The whole network runs channels-last (NHWC) in fp16: this is MLX's native
//! conv layout (no per-op transposes) and doubles ALU throughput on Apple GPUs
//! compared to fp32.

use std::cell::RefCell;

use crate::mlx::{self as m, Array, Stream};

pub const LN_EPS: f32 = 1e-5;

// ---------------------------------------------------------------------------
// debug dumping (used by the numerical-parity tests)
// ---------------------------------------------------------------------------

thread_local! {
    static DUMP_DIR: RefCell<Option<String>> = const { RefCell::new(None) };
    static DUMP_ACTIVE: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
}

/// Temporarily enable/disable dumping (e.g. to skip the auxiliary
/// half-resolution backbone pass that would overwrite the traces).
pub fn set_dump_active(active: bool) {
    DUMP_ACTIVE.with(|c| c.set(active));
}

/// Enable per-node tensor dumping to `dir` (one `.npy` per call to [`dump`]).
pub fn set_dump_dir(dir: Option<String>) {
    DUMP_DIR.with(|d| *d.borrow_mut() = dir);
}

pub fn dump_enabled() -> bool {
    DUMP_DIR.with(|d| d.borrow().is_some())
}

/// Write `a` (as fp32) to `$DUMP_DIR/{name}.npy`.
pub fn dump(name: &str, a: &Array, s: &Stream) {
    if !DUMP_ACTIVE.with(|c| c.get()) {
        return;
    }
    let dir = match DUMP_DIR.with(|d| d.borrow().clone()) {
        Some(d) => d,
        None => return,
    };
    let f32a = if a.dtype() == m::DType::F32 {
        a.clone()
    } else {
        m::astype(a, m::DType::F32, s)
    };
    let data = f32a.to_f32_vec_on(s);
    let shape: Vec<usize> = a.shape().iter().map(|&v| v as usize).collect();
    // Reference traces use "dots -> underscores"; keep our dumps identical.
    let path = format!("{dir}/{}.npy", name.replace('.', "_"));
    crate::util::npy::write_f32(&path, &shape, &data).expect("dump write");
}

// ---------------------------------------------------------------------------
// layers
// ---------------------------------------------------------------------------

#[derive(Clone)]
pub struct QuantizedWeight {
    pub wq: Array,
    pub scales: Array,
    pub biases: Array,
    pub group_size: i32,
    pub bits: i32,
}

#[derive(Clone)]
pub struct Linear {
    /// `(in, out)` — already transposed from PyTorch's `(out, in)`.
    pub w: Array,
    pub b: Option<Array>,
    /// Optional 8-bit affine quantized weight (replaces `w` during forward).
    pub q: Option<QuantizedWeight>,
}

impl Linear {
    pub fn forward(&self, x: &Array, s: &Stream) -> Array {
        if let Some(q) = &self.q {
            let y = m::quantized_matmul(
                x,
                &q.wq,
                &q.scales,
                &q.biases,
                true,
                q.group_size,
                q.bits,
                s,
            );
            return match &self.b {
                Some(b) => m::add(&y, b, s),
                None => y,
            };
        }
        match &self.b {
            Some(b) => {
                let sh = x.shape();
                if sh.len() == 2 {
                    m::addmm(b, x, &self.w, 1.0, 1.0, s)
                } else {
                    let rows: i32 = sh[..sh.len() - 1].iter().product();
                    let in_f = sh[sh.len() - 1];
                    let x2 = m::reshape(x, &[rows, in_f], s);
                    let y2 = m::addmm(b, &x2, &self.w, 1.0, 1.0, s);
                    let mut out_sh = sh;
                    let last = out_sh.len() - 1;
                    out_sh[last] = y2.shape()[1];
                    m::reshape(&y2, &out_sh, s)
                }
            }
            None => m::matmul(x, &self.w, s),
        }
    }
}

#[derive(Clone)]
pub struct LayerNorm {
    pub w: Array,
    pub b: Array,
    pub eps: f32,
}

impl LayerNorm {
    pub fn forward(&self, x: &Array, s: &Stream) -> Array {
        m::layer_norm(x, &self.w, &self.b, self.eps, s)
    }
}

#[derive(Clone)]
pub struct Conv2d {
    /// `(O, kh, kw, I)` — PyTorch `(O, I, kh, kw)` already permuted.
    pub w: Array,
    pub b: Option<Array>,
    pub stride: i32,
    pub padding: i32,
    pub dilation: i32,
}

impl Conv2d {
    pub fn forward(&self, x: &Array, s: &Stream) -> Array {
        let y = m::conv2d_nhwc(x, &self.w, self.stride, self.padding, self.dilation, 1, s);
        match &self.b {
            Some(b) => m::add(&y, b, s),
            None => y,
        }
    }
}

// ---------------------------------------------------------------------------
// shape helpers
// ---------------------------------------------------------------------------

pub fn hwc(x: &Array) -> (i32, i32, i32) {
    let sh = x.shape();
    assert_eq!(sh.len(), 4, "expected NHWC, got {:?}", sh);
    (sh[1], sh[2], sh[3])
}

/// PyTorch `F.pad(x, (0,0,0,pr,0,pb))` on an NHWC tensor.
pub fn pad_hw(x: &Array, bottom: i32, right: i32, s: &Stream) -> Array {
    if bottom == 0 && right == 0 {
        return x.clone();
    }
    let zero = m::scalar_like(x, 0.0);
    m::pad2d_nhwc(x, 0, bottom, 0, right, &zero, s)
}

/// `torch.roll(x, shifts=(-sh,-sh), dims=(1,2))` — cyclic shift up-left.
///
/// Uses MLX's native multi-axis roll (one Metal kernel) instead of two
/// slice+concatenate pairs; verified bit-identical and ~2x faster for the
/// largest stage (264x264x192: 2.0 ms -> 1.0 ms).
pub fn roll_shift(x: &Array, c: i32, s: &Stream) -> Array {
    if c == 0 {
        return x.clone();
    }
    m::roll_axes(x, &[-c, -c], &[1, 2], s)
}

/// Inverse of [`roll_shift`]: `torch.roll(x, shifts=(sh,sh))`.
pub fn roll_unshift(x: &Array, c: i32, s: &Stream) -> Array {
    if c == 0 {
        return x.clone();
    }
    m::roll_axes(x, &[c, c], &[1, 2], s)
}

/// `window_partition`: (B,H,W,C) -> (B*nH*nW, ws*ws, C).
pub fn window_partition(x: &Array, ws: i32, s: &Stream) -> Array {
    let sh = x.shape();
    let (b, h, w, c) = (sh[0], sh[1], sh[2], sh[3]);
    assert_eq!(h % ws, 0, "H={h} not divisible by window");
    assert_eq!(w % ws, 0, "W={w} not divisible by window");
    let (nh, nw) = (h / ws, w / ws);
    let r = m::reshape(x, &[b, nh, ws, nw, ws, c], s);
    let t = m::transpose_axes(&r, &[0, 1, 3, 2, 4, 5], s);
    m::reshape(&t, &[b * nh * nw, ws * ws, c], s)
}

/// `window_reverse`: (B*nH*nW, ws*ws, C) -> (B, H, W, C).
pub fn window_reverse(x: &Array, ws: i32, nh: i32, nw: i32, c: i32, s: &Stream) -> Array {
    let b = x.shape()[0] / (nh * nw);
    let r = m::reshape(x, &[b, nh, nw, ws, ws, c], s);
    let t = m::transpose_axes(&r, &[0, 1, 3, 2, 4, 5], s);
    m::reshape(&t, &[b, nh * ws, nw * ws, c], s)
}

/// Conv-style space-to-depth (kernel == stride == `block`): channel order is
/// `(c, kh, kw)`, i.e. exactly PyTorch's conv weight layout `(O, I, kh, kw)`
/// flattened, so a `kernel=block, stride=block` conv becomes a plain matmul.
pub fn space_to_depth(x: &Array, block: i32, s: &Stream) -> Array {
    let sh = x.shape();
    let (b, h, w, c) = (sh[0], sh[1], sh[2], sh[3]);
    assert_eq!(h % block, 0);
    assert_eq!(w % block, 0);
    let (ph, pw) = (h / block, w / block);
    let r = m::reshape(x, &[b, ph, block, pw, block, c], s);
    let t = m::transpose_axes(&r, &[0, 1, 3, 5, 2, 4], s); // (b, ph, pw, c, kh, kw)
    m::reshape(&t, &[b, ph, pw, c * block * block], s)
}

/// `einops.rearrange(x, 'b c (hg h) (wg w) -> b (c hg wg) h w')`, kept in
/// NHWC so the following conv sees the same layout as the rest of the net.
///
/// `grid = hg = wg`; the output has `3*grid^2` channels at `H/grid` spatial
/// resolution, with channels ordered `(c, hg, wg)` exactly as in PyTorch.
pub fn pixel_unshuffle(x: &Array, grid: i32, s: &Stream) -> Array {
    let sh = x.shape();
    let (b, h, w, c) = (sh[0], sh[1], sh[2], sh[3]);
    assert_eq!(h % grid, 0);
    assert_eq!(w % grid, 0);
    let (ph, pw) = (h / grid, w / grid);
    // NHWC memory order is (b, [hg ph], [wg pw], c).
    let r = m::reshape(x, &[b, grid, ph, grid, pw, c], s);
    let t = m::transpose_axes(&r, &[0, 2, 4, 5, 1, 3], s); // (b, ph, pw, c, hg, wg)
    m::reshape(&t, &[b, ph, pw, c * grid * grid], s)
}

// ---------------------------------------------------------------------------
// exact bilinear resampling (PyTorch `align_corners=True`, antialias=False)
// ---------------------------------------------------------------------------

/// CPU-side 1-D resampling plan for `align_corners=True`.
struct AxisPlan {
    lo: Array,
    hi: Array,
    wlo: Array,
    whi: Array,
}

fn axis_plan(input: i32, output: i32, dt: m::DType) -> AxisPlan {
    let mut lo = Vec::with_capacity(output as usize);
    let mut hi = Vec::with_capacity(output as usize);
    let mut wlo = Vec::with_capacity(output as usize);
    let mut whi = Vec::with_capacity(output as usize);
    let scale = if output > 1 {
        (input - 1) as f64 / (output - 1) as f64
    } else {
        0.0
    };
    for d in 0..output {
        let src = d as f64 * scale;
        let i0 = src.floor() as i64;
        let i0c = i0.clamp(0, (input - 1) as i64);
        let frac = src - i0 as f64;
        let i1c = if i0 < (input - 1) as i64 {
            i0 + 1
        } else {
            i0c
        };
        lo.push(i0c as i32);
        hi.push(i1c as i32);
        wlo.push((1.0 - frac) as f32);
        whi.push(frac as f32);
    }
    AxisPlan {
        lo: Array::from_i32(&lo, &[output]),
        hi: Array::from_i32(&hi, &[output]),
        wlo: cast_weights(&wlo, output, dt),
        whi: cast_weights(&whi, output, dt),
    }
}

fn cast_weights(v: &[f32], n: i32, dt: m::DType) -> Array {
    match dt {
        m::DType::F16 | m::DType::BF16 => Array::from_f16(
            &v.iter().map(|&x| half::f16::from_f32(x)).collect::<Vec<_>>(),
            &[n],
        ),
        _ => Array::from_f32(v, &[n]),
    }
}

/// Exact GELU (`0.5 * x * (1 + erf(x / sqrt(2)))`), fused into adjacent ops by `mlx_compile`.
#[inline]
pub fn gelu(x: &Array, s: &Stream) -> Array {
    m::gelu(x, s)
}

/// Bilinear resize of an NHWC tensor with PyTorch's `align_corners=True`
/// semantics.  Uses a fused one-pass Metal kernel when available (8-channel
/// vectorised), otherwise two separable gather passes.
pub fn resize_bilinear_ac(x: &Array, oh: i32, ow: i32, s: &Stream) -> Array {
    let sh = x.shape();
    if sh[1] == oh && sh[2] == ow {
        return x.clone();
    }
    if super::kernels::resize_enabled(s)
        && super::kernels::dtype_ok_pub(x.dtype())
        && sh[3] > 0
        && oh > 0
        && ow > 0
    {
        return super::kernels::resize_bilinear_ac_band(x, oh, ow, 0, oh, s);
    }
    resize_bilinear_ac_ops(x, oh, ow, s)
}

fn resize_bilinear_ac_ops(x: &Array, oh: i32, ow: i32, s: &Stream) -> Array {
    let (h, w, _) = hwc(x);
    if h == oh && w == ow {
        return x.clone();
    }
    let dt = x.dtype();
    let mut y = x.clone();
    if w != ow {
        let p = axis_plan(w, ow, dt);
        let a = m::take_axis(&y, &p.lo, 2, s); // (B,H,OW,C)
        let b = m::take_axis(&y, &p.hi, 2, s);
        let wa = m::reshape(&p.wlo, &[1, 1, ow, 1], s);
        let wb = m::reshape(&p.whi, &[1, 1, ow, 1], s);
        y = m::add(&m::mul(&a, &wa, s), &m::mul(&b, &wb, s), s);
    }
    if h != oh {
        let p = axis_plan(h, oh, dt);
        let a = m::take_axis(&y, &p.lo, 1, s); // (B,OH,W,C)
        let b = m::take_axis(&y, &p.hi, 1, s);
        let wa = m::reshape(&p.wlo, &[1, oh, 1, 1], s);
        let wb = m::reshape(&p.whi, &[1, oh, 1, 1], s);
        y = m::add(&m::mul(&a, &wa, s), &m::mul(&b, &wb, s), s);
    }
    y
}

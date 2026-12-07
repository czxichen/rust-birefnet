//! Fused Metal kernels for the operations where the generic op graph wastes
//! the most bandwidth.
//!
//! All of them are compiled by MLX at first use (no Xcode / `metal` CLI
//! needed) and cached for the process lifetime.  The generic op-based
//! implementations in `ops.rs` / `deform.rs` / `decoder.rs` remain as a
//! fallback for CPU streams or when `BIREFNET_NO_METAL_KERNELS=1` is set.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

use crate::mlx::{Array, DType, DeviceKind, KernelDesc, MetalKernel, Stream, TmplArg};

/// Channels processed per thread (vectorised 128-bit loads/stores) in the
/// resize, window, and deform kernels.
const VEC: i32 = 8;

fn header() -> String {
    let mut h = String::from(
        "#include <metal_stdlib>\n#include <metal_math>\nusing namespace metal;\n",
    );
    h.push_str(&format!("#define VEC {VEC}\n"));
    h
}

fn simdgroup_header() -> &'static str {
    "#include <metal_stdlib>\n#include <metal_math>\n#include <metal_simdgroup_matrix>\nusing namespace metal;\n"
}

struct SendArray(Array);
// SAFETY: `R0_CACHE` only stores materialised, immutable 1-element `i32`
// arrays; cloning an `mlx_array` bumps an atomic reference count.
unsafe impl Send for SendArray {}

static RESIZE: OnceLock<MetalKernel> = OnceLock::new();
static DEFORM: OnceLock<Mutex<HashMap<String, Arc<MetalKernel>>>> = OnceLock::new();
static DEFORM_GEMM_F16: OnceLock<MetalKernel> = OnceLock::new();
static QKV_WIN_SPLIT: OnceLock<MetalKernel> = OnceLock::new();
static ATTN_WIN_REV_CROP: OnceLock<MetalKernel> = OnceLock::new();
static BIAS_ADD_LN: OnceLock<MetalKernel> = OnceLock::new();
static TAIL_FUSED: OnceLock<MetalKernel> = OnceLock::new();
static BILATERAL_FLOW: OnceLock<MetalKernel> = OnceLock::new();
static SMOOTH_FLOW: OnceLock<MetalKernel> = OnceLock::new();
static WARP_P3: OnceLock<MetalKernel> = OnceLock::new();
static R0_CACHE: OnceLock<Mutex<HashMap<i32, SendArray>>> = OnceLock::new();

fn cached_r0(row0: i32) -> Array {
    let map = R0_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    let mut guard = map.lock().unwrap();
    guard
        .entry(row0)
        .or_insert_with(|| {
            let a = Array::from_i32(&[row0], &[1]);
            a.eval();
            SendArray(a)
        })
        .0
        .clone()
}

fn env_flag(cell: &OnceLock<bool>, name: &str) -> bool {
    *cell.get_or_init(|| std::env::var_os(name).is_some())
}

/// Whether fused kernels may be used (GPU stream + Metal + not disabled by env).
pub fn enabled(s: &Stream) -> bool {
    static NO_ALL: OnceLock<bool> = OnceLock::new();
    static METAL_OK: OnceLock<bool> = OnceLock::new();
    if s.device_kind() != DeviceKind::Gpu || env_flag(&NO_ALL, "BIREFNET_NO_METAL_KERNELS") {
        return false;
    }
    *METAL_OK.get_or_init(crate::mlx::metal_available)
}

/// Per-kernel kill switches, for A/B testing.
pub fn resize_enabled(s: &Stream) -> bool {
    static NO_RESIZE: OnceLock<bool> = OnceLock::new();
    enabled(s) && !env_flag(&NO_RESIZE, "BIREFNET_NO_RESIZE_KERNEL")
}
pub fn deform_enabled(s: &Stream) -> bool {
    static NO_DEFORM: OnceLock<bool> = OnceLock::new();
    enabled(s) && !env_flag(&NO_DEFORM, "BIREFNET_NO_DEFORM_KERNEL")
}
pub fn swin_win_enabled(s: &Stream) -> bool {
    static NO_SWIN: OnceLock<bool> = OnceLock::new();
    enabled(s) && !env_flag(&NO_SWIN, "BIREFNET_NO_SWIN_KERNEL")
}
pub fn tail_enabled(s: &Stream) -> bool {
    static NO_TAIL: OnceLock<bool> = OnceLock::new();
    enabled(s) && !env_flag(&NO_TAIL, "BIREFNET_NO_TAIL_KERNEL")
}

/// Public wrapper used by the dispatch helpers in `ops.rs` / `deform.rs`.
pub fn dtype_ok_pub(dt: DType) -> bool {
    dtype_ok(dt)
}

fn dtype_ok(dt: DType) -> bool {
    matches!(dt, DType::F16 | DType::F32)
}

// ---------------------------------------------------------------------------
// Padding-free Swin attention kernels:
// 1. `qkv_pad_roll_win_split`: pad (filled with `qkv.bias`) + cyclic shift +
//    window partition + Q/K/V split into `(B*NH*NW, HEADS, N, HD)`.
// 2. `attn_win_rev_unroll_crop`: SDPA output (with optional interior/border
//    split) -> head merge + window reverse + unroll + crop to `(B*H*W, C)`.
// 3. `bias_add_ln_2out`: `(x_pre + proj.bias + fc2.bias, LayerNorm(x_pre + proj.bias))`.
// ---------------------------------------------------------------------------

const QKV_PAD_ROLL_WIN_SPLIT_SRC: &str = r#"
    const int H = qkv_shape[1];
    const int W = qkv_shape[2];
    const int C = HEADS * HD;
    const int hd_vec = HD / VEC;
    const int N = WS * WS;

    const int xg   = int(thread_position_in_grid.x);
    const int d0   = (xg % hd_vec) * VEC;
    const int tok  = xg / hd_vec;
    const int yg   = int(thread_position_in_grid.y);
    const int head = yg % HEADS;
    const int w_idx = yg / HEADS;
    const int zg   = int(thread_position_in_grid.z);
    const int h_idx = zg % NH;
    const int b    = zg / NH;
    if (tok >= N || w_idx >= NW || h_idx >= NH) return;

    const int py = h_idx * WS + (tok / WS);
    const int px = w_idx * WS + (tok % WS);
    const int sy = (SHIFT == 0) ? py : ((py + SHIFT) % HP);
    const int sx = (SHIFT == 0) ? px : ((px + SHIFT) % WP);

    int win_id;
    if (SPLIT_BORDER) {
        const int nh_i = NH - 1;
        const int nw_i = NW - 1;
        const int n_int = nh_i * nw_i;
        if (h_idx < nh_i && w_idx < nw_i) {
            win_id = h_idx * nw_i + w_idx;
        } else if (h_idx < nh_i) {
            win_id = n_int + h_idx;
        } else {
            win_id = n_int + nh_i + w_idx;
        }
    } else {
        win_id = h_idx * NW + w_idx;
    }

    const bool is_pad = (sy >= H || sx >= W);
    const device T* base = is_pad ? qkv_b : (qkv + (((long)b * H + sy) * W + sx) * (3 * C));
    const int ch = head * HD + d0;
    const long dst_off = ((((long)b * (NH * NW) + win_id) * HEADS + head) * N + tok) * HD + d0;

    const device vec<T, 4>* sq = (const device vec<T, 4>*)(base + ch);
    const device vec<T, 4>* sk = (const device vec<T, 4>*)(base + C + ch);
    const device vec<T, 4>* sv = (const device vec<T, 4>*)(base + 2 * C + ch);

    device vec<T, 4>* dq = (device vec<T, 4>*)(q + dst_off);
    device vec<T, 4>* dk = (device vec<T, 4>*)(k + dst_off);
    device vec<T, 4>* dv = (device vec<T, 4>*)(v + dst_off);

    dq[0] = sq[0];
    dq[1] = sq[1];
    dk[0] = sk[0];
    dk[1] = sk[1];
    dv[0] = sv[0];
    dv[1] = sv[1];
"#;

/// Fused `pad_hw` (filled with `qkv_b`) + (`roll_shift` if `shift > 0`) +
/// `window_partition` + Q/K/V split directly from `(B, H, W, 3*C)` into three
/// `(B*NH*NW, HEADS, WS*WS, HD)` tensors.  Requires `HD % 8 == 0`.
#[allow(clippy::too_many_arguments)]
pub fn qkv_pad_roll_win_split(
    qkv: &Array,
    qkv_b: &Array,
    heads: i32,
    hd: i32,
    ws: i32,
    shift: i32,
    hp: i32,
    wp: i32,
    split_border: bool,
    s: &Stream,
) -> (Array, Array, Array) {
    let sh = qkv.shape();
    let b = sh[0];
    let (nh, nw) = (hp / ws, wp / ws);
    let n = ws * ws;
    let k_kernel = QKV_WIN_SPLIT.get_or_init(|| {
        let hdr = header();
        MetalKernel::new(KernelDesc {
            name: "birefnet_qkv_pad_roll_win_split",
            inputs: &["qkv", "qkv_b"],
            outputs: &["q", "k", "v"],
            source: QKV_PAD_ROLL_WIN_SPLIT_SRC,
            header: &hdr,
        })
    });
    let nx = n * (hd / VEC);
    let tx = if nx % 192 == 0 {
        192
    } else if nx % 128 == 0 {
        128
    } else if nx % 64 == 0 {
        64
    } else {
        nx.min(256)
    };
    let out_sh = [b * nh * nw, heads, n, hd];
    let dt = qkv.dtype();
    let mut outs = k_kernel.apply_tmpl_multi(
        &[qkv, qkv_b],
        &[(&out_sh, dt), (&out_sh, dt), (&out_sh, dt)],
        (nx, heads * nw, b * nh),
        (tx, 1, 1),
        &[
            TmplArg::DType("T", dt),
            TmplArg::Int("WS", ws),
            TmplArg::Int("SHIFT", shift),
            TmplArg::Int("HP", hp),
            TmplArg::Int("WP", wp),
            TmplArg::Int("NH", nh),
            TmplArg::Int("NW", nw),
            TmplArg::Int("HEADS", heads),
            TmplArg::Int("HD", hd),
            TmplArg::Bool("SPLIT_BORDER", split_border),
        ],
        s,
    );
    let v = outs.pop().unwrap();
    let k = outs.pop().unwrap();
    let q = outs.pop().unwrap();
    (q, k, v)
}

const ATTN_WIN_REV_CROP_SRC: &str = r#"
    const int C = HEADS * HD;
    const int cvec = C / VEC;
    const int N = WS * WS;

    const int x0 = int(thread_position_in_grid.x);
    const int c0 = (x0 % cvec) * VEC;
    const int x  = x0 / cvec;
    const int y  = int(thread_position_in_grid.y);
    const int b  = int(thread_position_in_grid.z);
    if (x >= W_DIM) return;

    const int head = c0 / HD;
    const int d0   = c0 % HD;

    const int py = (SHIFT == 0) ? y : ((y + HP - SHIFT) % HP);
    const int px = (SHIFT == 0) ? x : ((x + WP - SHIFT) % WP);
    const int h_idx = py / WS;
    const int w_idx = px / WS;
    const int tok = (py % WS) * WS + (px % WS);

    int win_id;
    if (SPLIT_BORDER) {
        const int nh_i = NH - 1;
        const int nw_i = NW - 1;
        const int n_int = nh_i * nw_i;
        if (h_idx < nh_i && w_idx < nw_i) {
            win_id = h_idx * nw_i + w_idx;
        } else if (h_idx < nh_i) {
            win_id = n_int + h_idx;
        } else {
            win_id = n_int + nh_i + w_idx;
        }
    } else {
        win_id = h_idx * NW + w_idx;
    }

    const device T* wsrc;
    if (SPLIT_BORDER) {
        if (win_id < N_INT) {
            wsrc = attn_int + (((long)win_id * HEADS + head) * N + tok) * HD + d0;
        } else {
            wsrc = attn_brd + (((long)(win_id - N_INT) * HEADS + head) * N + tok) * HD + d0;
        }
    } else {
        const long gwin = (long)b * (NH * NW) + win_id;
        wsrc = attn_int + ((gwin * HEADS + head) * N + tok) * HD + d0;
    }

    const device vec<T, 4>* src4 = (const device vec<T, 4>*)wsrc;
    device vec<T, 4>* dst4 = (device vec<T, 4>*)(out + (((long)b * H_DIM + y) * W_DIM + x) * C + c0);
    dst4[0] = src4[0];
    dst4[1] = src4[1];
"#;

/// Fused head-merge (`(nW, heads, N, HD)`) + `window_reverse` + (`roll_unshift`
/// if `shift > 0`) + crop to `(b * h * w, HEADS * HD)`.  Supports split
/// `(attn_int, attn_brd)` without concatenating border windows.
#[allow(clippy::too_many_arguments)]
pub fn attn_win_rev_unroll_crop(
    attn_int: &Array,
    attn_brd: &Array,
    b: i32,
    h: i32,
    w: i32,
    ws: i32,
    shift: i32,
    hp: i32,
    wp: i32,
    heads: i32,
    hd: i32,
    n_int: i32,
    split_border: bool,
    s: &Stream,
) -> Array {
    let c = heads * hd;
    let (nh, nw) = (hp / ws, wp / ws);
    let k = ATTN_WIN_REV_CROP.get_or_init(|| {
        let hdr = header();
        MetalKernel::new(KernelDesc {
            name: "birefnet_attn_win_rev_unroll_crop",
            inputs: &["attn_int", "attn_brd"],
            outputs: &["out"],
            source: ATTN_WIN_REV_CROP_SRC,
            header: &hdr,
        })
    });
    let gx = w * (c / VEC);
    k.apply_tmpl(
        &[attn_int, attn_brd],
        &[b * h * w, c],
        attn_int.dtype(),
        (gx, h, b),
        (gx.min(256), 1, 1),
        &[
            TmplArg::DType("T", attn_int.dtype()),
            TmplArg::Int("H_DIM", h),
            TmplArg::Int("W_DIM", w),
            TmplArg::Int("WS", ws),
            TmplArg::Int("SHIFT", shift),
            TmplArg::Int("HP", hp),
            TmplArg::Int("WP", wp),
            TmplArg::Int("NH", nh),
            TmplArg::Int("NW", nw),
            TmplArg::Int("HEADS", heads),
            TmplArg::Int("HD", hd),
            TmplArg::Int("N_INT", n_int),
            TmplArg::Bool("SPLIT_BORDER", split_border),
        ],
        s,
    )
}

const BIAS_ADD_LN_SRC: &str = r#"
    const int C = C_DIM;
    const int lane = int(thread_position_in_grid.x); // one SIMDgroup per token
    const long row = long(thread_position_in_grid.y);
    if (row >= long(xpre_shape[0])) return;

    const long off = row * C;
    const device T* src = xpre + off;
    device T* x_dst  = x_biased + off;
    device T* ln_dst = ln_out + off;

    if (C_DIM <= 768 && (C_DIM % 64) == 0) {
        constexpr int NV2 = (C_DIM <= 768 && (C_DIM % 64) == 0) ? (C_DIM / 64) : 1;
        const device vec<T, 2>* src2  = (const device vec<T, 2>*)src;
        const device vec<T, 2>* pb2   = (const device vec<T, 2>*)proj_b;
        const device vec<T, 2>* gam2  = (const device vec<T, 2>*)gamma;
        const device vec<T, 2>* bet2  = (const device vec<T, 2>*)beta;
        const device vec<T, 2>* fc2b2 = (const device vec<T, 2>*)fc2_b;
        device vec<T, 2>* x_dst2  = (device vec<T, 2>*)x_dst;
        device vec<T, 2>* ln_dst2 = (device vec<T, 2>*)ln_dst;

        float2 vals[NV2];
        float sum = 0.f;
        #pragma clang loop unroll(full)
        for (int i = 0; i < NV2; i++) {
            int idx = i * 32 + lane;
            float2 v = float2(vec<T, 2>(float2(src2[idx]) + float2(pb2[idx])));
            vals[i] = v;
            sum += v.x + v.y;
            x_dst2[idx] = vec<T, 2>(v + float2(fc2b2[idx]));
        }
        float mean = simd_sum(sum) / float(C_DIM);
        float var_sum = 0.f;
        #pragma clang loop unroll(full)
        for (int i = 0; i < NV2; i++) {
            float2 d = vals[i] - mean;
            var_sum += d.x * d.x + d.y * d.y;
        }
        float inv_std = metal::rsqrt(simd_sum(var_sum) / float(C_DIM) + 1e-5f);
        #pragma clang loop unroll(full)
        for (int i = 0; i < NV2; i++) {
            int idx = i * 32 + lane;
            ln_dst2[idx] = vec<T, 2>((vals[i] - mean) * inv_std * float2(gam2[idx]) + float2(bet2[idx]));
        }
    } else {
        float sum = 0.f;
        for (int c = lane; c < C; c += 32) {
            float xr = float(T(float(src[c]) + float(proj_b[c])));
            sum += xr;
            x_dst[c] = T(xr + float(fc2_b[c]));
        }
        float mean = simd_sum(sum) / float(C);
        float var_sum = 0.f;
        for (int c = lane; c < C; c += 32) {
            float d = float(T(float(src[c]) + float(proj_b[c]))) - mean;
            var_sum += d * d;
        }
        float inv_std = metal::rsqrt(simd_sum(var_sum) / float(C) + 1e-5f);
        for (int c = lane; c < C; c += 32) {
            float xr = float(T(float(src[c]) + float(proj_b[c])));
            ln_dst[c] = T((xr - mean) * inv_std * float(gamma[c]) + float(beta[c]));
        }
    }
"#;

/// Given `xpre = shortcut + attn @ W_proj` `(M, C)`, returns
/// `(xpre + proj_b + fc2_b, LayerNorm(xpre + proj_b))` in one pass.
pub fn bias_add_ln_2out(
    xpre: &Array,
    proj_b: &Array,
    gamma: &Array,
    beta: &Array,
    fc2_b: &Array,
    s: &Stream,
) -> (Array, Array) {
    let sh = xpre.shape();
    let (rows, c) = (sh[0], sh[1]);
    let k = BIAS_ADD_LN.get_or_init(|| {
        let hdr = header();
        MetalKernel::new(KernelDesc {
            name: "birefnet_bias_add_ln_2out",
            inputs: &["xpre", "proj_b", "gamma", "beta", "fc2_b"],
            outputs: &["x_biased", "ln_out"],
            source: BIAS_ADD_LN_SRC,
            header: &hdr,
        })
    });
    let dt = xpre.dtype();
    let out_sh = [rows, c];
    let ty = 8.min(rows.max(1));
    let gy = ((rows + ty - 1) / ty) * ty;
    let mut outs = k.apply_tmpl_multi(
        &[xpre, proj_b, gamma, beta, fc2_b],
        &[(&out_sh, dt), (&out_sh, dt)],
        (32, gy, 1),
        (32, ty, 1),
        &[TmplArg::DType("T", dt), TmplArg::Int("C_DIM", c)],
        s,
    );
    let ln_out = outs.pop().unwrap();
    let x_biased = outs.pop().unwrap();
    (x_biased, ln_out)
}

// ---------------------------------------------------------------------------
// exact bilinear resize, align_corners=True (matches PyTorch)
// ---------------------------------------------------------------------------

const RESIZE_SRC: &str = r#"
    const int Cin = in_shape[3];
    const int IH = in_shape[1];
    const int IW = in_shape[2];
    const int row0 = r0[0];
    const int band = BAND;
    const int cvec = (Cin + VEC - 1) / VEC;

    int x0_g = int(thread_position_in_grid.x);
    int c0 = (x0_g % cvec) * VEC;
    int ox = x0_g / cvec;
    int oy = int(thread_position_in_grid.y);
    int b = int(thread_position_in_grid.z);

    // global output row -> align_corners=True source coordinate
    int gy = row0 + oy;
    float sy = (OH > 1) ? (float(gy) * float(IH - 1) / float(OH - 1)) : 0.f;
    float sx = (OW > 1) ? (float(ox) * float(IW - 1) / float(OW - 1)) : 0.f;
    int y0 = min(int(floor(sy)), IH - 1);
    float fy = sy - float(y0);
    int y1 = min(y0 + 1, IH - 1);
    int x0 = min(int(floor(sx)), IW - 1);
    float fx = sx - float(x0);
    int x1 = min(x0 + 1, IW - 1);

    const device T* p00 = in + (((long)b * IH + y0) * IW + x0) * Cin + c0;
    const device T* p01 = in + (((long)b * IH + y0) * IW + x1) * Cin + c0;
    const device T* p10 = in + (((long)b * IH + y1) * IW + x0) * Cin + c0;
    const device T* p11 = in + (((long)b * IH + y1) * IW + x1) * Cin + c0;
    device T* dst = out + (((long)b * band + oy) * OW + ox) * Cin + c0;

    float w00 = (1.f - fy) * (1.f - fx);
    float w01 = (1.f - fy) * fx;
    float w10 = fy * (1.f - fx);
    float w11 = fy * fx;
    if (TAIL) {
        for (int j = 0; j < VEC; j++) {
            if (c0 + j >= Cin) break;
            dst[j] = T(w00 * float(p00[j]) + w01 * float(p01[j])
                     + w10 * float(p10[j]) + w11 * float(p11[j]));
        }
    } else {
        const device vec<T, 4>* q00 = (const device vec<T, 4>*)p00;
        const device vec<T, 4>* q01 = (const device vec<T, 4>*)p01;
        const device vec<T, 4>* q10 = (const device vec<T, 4>*)p10;
        const device vec<T, 4>* q11 = (const device vec<T, 4>*)p11;
        device vec<T, 4>* qdst = (device vec<T, 4>*)dst;
        float4 v0 = w00 * float4(q00[0]) + w01 * float4(q01[0]) + w10 * float4(q10[0]) + w11 * float4(q11[0]);
        float4 v1 = w00 * float4(q00[1]) + w01 * float4(q01[1]) + w10 * float4(q10[1]) + w11 * float4(q11[1]);
        qdst[0] = vec<T, 4>(v0);
        qdst[1] = vec<T, 4>(v1);
    }
"#;

/// One-pass bilinear resize (align_corners=True) with 8-channel vectorisation.
pub fn resize_bilinear_ac_band(
    x: &Array,
    oh: i32,
    ow: i32,
    row0: i32,
    out_h: i32,
    s: &Stream,
) -> Array {
    let sh = x.shape();
    let (b, c) = (sh[0], sh[3]);
    let k = RESIZE.get_or_init(|| {
        let hdr = header();
        MetalKernel::new(KernelDesc {
            name: "birefnet_resize_bilinear_ac",
            inputs: &["in", "r0"],
            outputs: &["out"],
            source: RESIZE_SRC,
            header: &hdr,
        })
    });
    let cvec = (c + VEC - 1) / VEC;
    let gx = ow * cvec;
    let tx = gx.min(256);
    let tail = c % VEC != 0;
    let r0 = cached_r0(row0);
    k.apply_tmpl(
        &[x, &r0],
        &[b, out_h, ow, c],
        x.dtype(),
        (gx, out_h, b),
        (tx, 1, 1),
        &[
            TmplArg::DType("T", x.dtype()),
            TmplArg::Int("OH", oh),
            TmplArg::Int("OW", ow),
            TmplArg::Int("BAND", out_h),
            TmplArg::Bool("TAIL", tail),
        ],
        s,
    )
}

// ---------------------------------------------------------------------------
// deformable-conv: fused implicit-GEMM (`simdgroup_matrix` FP16) + FP32 sample
// ---------------------------------------------------------------------------

/// Fused Implicit-GEMM Deformable Convolution for FP16 (`Cin == 64`, `Cout % 256 == 0`).
///
/// Each 256-thread (8-SIMD-group) threadgroup processes a `4x8 = 32` 2D spatial
/// tile of output pixels across `256` output channels in a single pass:
/// * Bilinear sampling + `2*sigmoid(mod)` writes directly into 4.6 KB threadgroup
///   memory `As[32][72]` (zero global intermediate `im2col` allocation, saving
///   ~1 GB of DRAM traffic per frame).
/// * Hardware `simdgroup_multiply_accumulate` (`simdgroup_half8x8 -> float8x8`)
///   contracts `As` against L2-resident `wp`, followed by bias + optional ReLU.
const DEFORM_GEMM_F16_SRC: &str = r#"
    const int H = x_shape[1];
    const int W = x_shape[2];
    const int HW = H * W;
    const int om_ch = om_shape[3];

    const int tid = int(thread_position_in_threadgroup.x); // 0..255
    const int sg_id = tid >> 5;                            // 0..7
    const int lane = tid & 31;
    const int sg_m = sg_id >> 2;                           // 0..1 (2 * 16 = 32 pixels)
    const int sg_n = sg_id & 3;                            // 0..3 (4 * 64 = 256 channels)

    const int tiles_x = (W + 7) >> 3;
    const int tiles_y = (H + 3) >> 2;
    const int tiles_per_img = tiles_x * tiles_y;
    const int blk_m = int(threadgroup_position_in_grid.y);
    const int b_idx = blk_m / tiles_per_img;
    const int tile_rem = blk_m % tiles_per_img;
    const int base_y = (tile_rem / tiles_x) * 4;
    const int base_x = (tile_rem % tiles_x) * 8;
    const int n_tile = int(threadgroup_position_in_grid.z) * 256;

    threadgroup float4 As_raw[32 * 9];
    threadgroup half (*As)[72] = (threadgroup half (*)[72])As_raw;

    simdgroup_float8x8 acc[2][8];
    #pragma clang loop unroll(full)
    for (int mi = 0; mi < 2; mi++) {
        #pragma clang loop unroll(full)
        for (int nj = 0; nj < 8; nj++) {
            acc[mi][nj] = make_filled_simdgroup_matrix<float, 8, 8>(0.f);
        }
    }

    const int pix = tid >> 3;        // 0..31 (4 rows x 8 cols)
    const int c0  = (tid & 7) << 3;  // 0, 8, .., 56
    const int oh  = base_y + (pix >> 3);
    const int ow  = base_x + (pix & 7);
    const bool valid_pix = (b_idx < x_shape[0]) && (oh < H) && (ow < W);

    const device half* x_batch = x + (long)b_idx * HW * 64 + c0;
    const device half* omp = om + (((long)b_idx * H + oh) * W + ow) * om_ch;

    for (int p = 0; p < KK; p++) {
        half4 out0 = half4(0.h);
        half4 out1 = half4(0.h);
        int in_bounds = 0;
        int y0c = 0, y1c = 0, x0c = 0, x1c = 0;
        float w00 = 0.f, w01 = 0.f, w10 = 0.f, w11 = 0.f;
        if ((lane & 7) == 0 && valid_pix) {
            float dy = float(omp[2 * p]);
            float dx = float(omp[2 * p + 1]);
            float cy = float(oh - PAD + (p / KW)) + dy;
            float cx = float(ow - PAD + (p % KW)) + dx;
            if (cy > -1.f && cy < float(H) && cx > -1.f && cx < float(W)) {
                in_bounds = 1;
                float m_raw = float(omp[2 * KK + p]);
                float m_val = 2.0f / (1.0f + metal::exp(-m_raw));
                float fy = floor(cy), fx = floor(cx);
                int y0 = int(fy), x0 = int(fx);
                int y1 = y0 + 1, x1 = x0 + 1;
                float lh = cy - fy, lw = cx - fx;
                bool y0ok = y0 >= 0, x0ok = x0 >= 0, y1ok = y1 < H, x1ok = x1 < W;
                y0c = min(max(y0, 0), H - 1);
                y1c = min(max(y1, 0), H - 1);
                x0c = min(max(x0, 0), W - 1);
                x1c = min(max(x1, 0), W - 1);
                w00 = (y0ok && x0ok) ? (1.f - lh) * (1.f - lw) * m_val : 0.f;
                w01 = (y0ok && x1ok) ? (1.f - lh) * lw * m_val : 0.f;
                w10 = (y1ok && x0ok) ? lh * (1.f - lw) * m_val : 0.f;
                w11 = (y1ok && x1ok) ? lh * lw * m_val : 0.f;
            }
        }
        ushort leader = ushort(lane & ~7);
        in_bounds = simd_shuffle(in_bounds, leader);
        if (in_bounds) {
            y0c = simd_shuffle(y0c, leader);
            y1c = simd_shuffle(y1c, leader);
            x0c = simd_shuffle(x0c, leader);
            x1c = simd_shuffle(x1c, leader);
            w00 = simd_shuffle(w00, leader);
            w01 = simd_shuffle(w01, leader);
            w10 = simd_shuffle(w10, leader);
            w11 = simd_shuffle(w11, leader);

            const device half4* p00 = (const device half4*)(x_batch + ((long)y0c * W + x0c) * 64);
            const device half4* p01 = (const device half4*)(x_batch + ((long)y0c * W + x1c) * 64);
            const device half4* p10 = (const device half4*)(x_batch + ((long)y1c * W + x0c) * 64);
            const device half4* p11 = (const device half4*)(x_batch + ((long)y1c * W + x1c) * 64);

            out0 = half4(w00 * float4(p00[0]) + w01 * float4(p01[0]) + w10 * float4(p10[0]) + w11 * float4(p11[0]));
            out1 = half4(w00 * float4(p00[1]) + w01 * float4(p01[1]) + w10 * float4(p10[1]) + w11 * float4(p11[1]));
        }
        threadgroup half4* as_dst = (threadgroup half4*)(&As[pix][c0]);
        as_dst[0] = out0;
        as_dst[1] = out1;

        threadgroup_barrier(mem_flags::mem_threadgroup);

        const device half* w_tap = wp + (long)(p * 64) * COUT + n_tile + sg_n * 64;
        #pragma clang loop unroll(full)
        for (int k8 = 0; k8 < 8; k8++) {
            simdgroup_half8x8 a0, a1;
            simdgroup_load(a0, &As[sg_m * 16 + 0][k8 * 8], 72);
            simdgroup_load(a1, &As[sg_m * 16 + 8][k8 * 8], 72);
            const device half* w_k = w_tap + (long)(k8 * 8) * COUT;
            #pragma clang loop unroll(full)
            for (int nj = 0; nj < 8; nj++) {
                simdgroup_half8x8 b_frag;
                simdgroup_load(b_frag, w_k + nj * 8, COUT);
                simdgroup_multiply_accumulate(acc[0][nj], a0, b_frag, acc[0][nj]);
                simdgroup_multiply_accumulate(acc[1][nj], a1, b_frag, acc[1][nj]);
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Disjoint 64-float per-SIMDgroup scratch inside `As_raw` (2 KB total, 16-byte aligned).
    threadgroup float* sg_scratch = ((threadgroup float*)As_raw) + sg_id * 64;
    #pragma clang loop unroll(full)
    for (int mi = 0; mi < 2; mi++) {
        int r_base = sg_m * 16 + mi * 8;
        #pragma clang loop unroll(full)
        for (int nj = 0; nj < 8; nj++) {
            int col_base = n_tile + sg_n * 64 + nj * 8;
            simdgroup_store(acc[mi][nj], sg_scratch, 8);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            if (lane < 16) {
                int p_local = r_base + (lane >> 1);
                int c = col_base + ((lane & 1) << 2);
                int py = base_y + (p_local >> 3);
                int px = base_x + (p_local & 7);
                if (b_idx < x_shape[0] && py < H && px < W && c < COUT) {
                    float4 v = *(threadgroup float4*)(sg_scratch + (lane << 2))
                             + float4(*(const device half4*)(bias + c));
                    if (RELU) v = max(v, float4(0.f));
                    *(device half4*)(out + (((long)b_idx * H + py) * W + px) * COUT + c) = half4(v);
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
"#;

#[allow(clippy::too_many_arguments)]
pub fn deform_fused_gemm_f16(
    x: &Array,
    om: &Array,
    wp: &Array,
    bias: &Array,
    kh: i32,
    kw: i32,
    pad: i32,
    relu: bool,
    s: &Stream,
) -> Array {
    let xs = x.shape();
    let (b, h, w) = (xs[0], xs[1], xs[2]);
    let cout = wp.shape()[1];
    let k = DEFORM_GEMM_F16.get_or_init(|| {
        MetalKernel::new(KernelDesc {
            name: "birefnet_deform_gemm_f16",
            inputs: &["x", "om", "wp", "bias"],
            outputs: &["out"],
            source: DEFORM_GEMM_F16_SRC,
            header: simdgroup_header(),
        })
    });
    let tiles_per_img = ((w + 7) / 8) * ((h + 3) / 4);
    let n_tiles = (cout + 255) / 256;
    k.apply_tmpl(
        &[x, om, wp, bias],
        &[b, h, w, cout],
        DType::F16,
        (256, b * tiles_per_img, n_tiles),
        (256, 1, 1),
        &[
            TmplArg::Int("KK", kh * kw),
            TmplArg::Int("KW", kw),
            TmplArg::Int("PAD", pad),
            TmplArg::Int("COUT", cout),
            TmplArg::Bool("RELU", relu),
        ],
        s,
    )
}

/// Specialised sampling kernel for FP32 or non-standard channel widths.
fn deform_om_source(kh: i32, kw: i32, pad: i32) -> String {
    format!(
        r#"
    const int Cin = x_shape[3];
    const int H = x_shape[1];
    const int W = x_shape[2];
    const int rows = om_shape[1];
    const int om_ch = om_shape[3];
    const int row0 = r0[0];
    const int kk = {kk};
    const int cvec = Cin / VEC;

    int x0_g = int(thread_position_in_grid.x);
    int c0 = (x0_g % cvec) * VEC;
    int p = x0_g / cvec;
    int ow = int(thread_position_in_grid.y);
    int z0 = int(thread_position_in_grid.z);
    int oh = z0 % rows;
    int b = z0 / rows;

    const device T* omp = om + (((long)b * rows + oh) * W + ow) * om_ch;
    float dy = float(omp[2 * p]);
    float dx = float(omp[2 * p + 1]);
    float cy = float(row0 + oh - {pad} + (p / {kw})) + dy;
    float cx = float(ow - {pad} + (p % {kw})) + dx;
    float m_raw = float(omp[2 * kk + p]);
    float m = 2.0f / (1.0f + metal::exp(-m_raw));

    device vec<T, 4>* dst4 = (device vec<T, 4>*)(out + ((((long)b * rows + oh) * W + ow) * kk + p) * Cin + c0);

    bool inside = (cy > -1.f) && (cy < float(H)) && (cx > -1.f) && (cx < float(W));
    if (!inside) {{
        vec<T, 4> z = vec<T, 4>(T(0.f));
        dst4[0] = z;
        dst4[1] = z;
        return;
    }}
    float fy = floor(cy);
    float fx = floor(cx);
    int y0 = int(fy), x0 = int(fx);
    int y1 = y0 + 1, x1 = x0 + 1;
    float lh = cy - fy, lw = cx - fx;
    bool y0ok = y0 >= 0, x0ok = x0 >= 0, y1ok = y1 < H, x1ok = x1 < W;
    int y0c = min(max(y0, 0), H - 1), y1c = min(max(y1, 0), H - 1);
    int x0c = min(max(x0, 0), W - 1), x1c = min(max(x1, 0), W - 1);

    const device T* base = x + ((long)b * H * W) * Cin + c0;
    const device vec<T, 4>* p00 = (const device vec<T, 4>*)(base + ((long)y0c * W + x0c) * Cin);
    const device vec<T, 4>* p01 = (const device vec<T, 4>*)(base + ((long)y0c * W + x1c) * Cin);
    const device vec<T, 4>* p10 = (const device vec<T, 4>*)(base + ((long)y1c * W + x0c) * Cin);
    const device vec<T, 4>* p11 = (const device vec<T, 4>*)(base + ((long)y1c * W + x1c) * Cin);

    float w00 = (y0ok && x0ok) ? (1.f - lh) * (1.f - lw) * m : 0.f;
    float w01 = (y0ok && x1ok) ? (1.f - lh) * lw * m : 0.f;
    float w10 = (y1ok && x0ok) ? lh * (1.f - lw) * m : 0.f;
    float w11 = (y1ok && x1ok) ? lh * lw * m : 0.f;

    float4 v0 = w00 * float4(p00[0]) + w01 * float4(p01[0]) + w10 * float4(p10[0]) + w11 * float4(p11[0]);
    float4 v1 = w00 * float4(p00[1]) + w01 * float4(p01[1]) + w10 * float4(p10[1]) + w11 * float4(p11[1]);
    dst4[0] = vec<T, 4>(v0);
    dst4[1] = vec<T, 4>(v1);
"#,
        kk = kh * kw,
        kw = kw,
        pad = pad,
    )
}

fn choose_deform_threadgroup(gx: i32, w: i32, b_rows: i32) -> (i32, i32, i32) {
    let mut best_score = (-1, -1, -1);
    let mut best_tg = None;
    for tx in (1..=gx.min(128)).rev() {
        if gx % tx != 0 {
            continue;
        }
        for &ty in &[8, 4, 2, 1] {
            if ty > w {
                continue;
            }
            for &tz in &[4, 2, 1] {
                if tz > b_rows {
                    continue;
                }
                let prod = tx * ty * tz;
                if prod <= 384 && prod % 32 == 0 && prod >= 128 {
                    let score = (ty.min(tz), prod, tx);
                    if best_tg.is_none() || score > best_score {
                        best_score = score;
                        best_tg = Some((tx, ty, tz));
                    }
                }
            }
        }
    }
    best_tg.unwrap_or((gx.min(256), 1, 1))
}

pub fn deform_sample_om(
    x: &Array,
    om: &Array,
    row0: i32,
    kh: i32,
    kw: i32,
    pad: i32,
    s: &Stream,
) -> Array {
    let key = format!("om_k{kh}x{kw}p{pad}");
    let map = DEFORM.get_or_init(|| Mutex::new(HashMap::new()));
    let kernel = {
        let mut m = map.lock().unwrap();
        if let Some(k) = m.get(&key) {
            k.clone()
        } else {
            let src = deform_om_source(kh, kw, pad);
            let name = format!("birefnet_deform_{key}");
            let hdr = header();
            let k = Arc::new(MetalKernel::new(KernelDesc {
                name: &name,
                inputs: &["x", "om", "r0"],
                outputs: &["out"],
                source: &src,
                header: &hdr,
            }));
            m.insert(key, k.clone());
            k
        }
    };
    let xs = x.shape();
    let os = om.shape();
    let (b, c) = (xs[0], xs[3]);
    let (rows, w) = (os[1], os[2]);
    let kk = kh * kw;
    let cvec = c / VEC;
    let gx = kk * cvec;
    let tg = choose_deform_threadgroup(gx, w, b * rows);
    let r0_arr = cached_r0(row0);
    kernel.apply(
        &[x, om, &r0_arr],
        &[b, rows * w, kk * c],
        x.dtype(),
        (gx, w, b * rows),
        tg,
        Some(("T", x.dtype())),
        s,
    )
}

// ---------------------------------------------------------------------------
// Fused decoder tail: 1-ch bilinear upsample + 9-region collapsed 5x5 ipt_blk1
// ---------------------------------------------------------------------------

const TAIL_FUSED_SRC: &str = r#"
    const int IH = p1_1ch_shape[1];
    const int IW = p1_1ch_shape[2];
    const int H = img_shape[1];
    const int W = img_shape[2];

    const int ox = int(thread_position_in_grid.x);
    const int oy = int(thread_position_in_grid.y);
    const int b  = int(thread_position_in_grid.z);
    const int lx = int(thread_position_in_threadgroup.x);
    const int ly = int(thread_position_in_threadgroup.y);
    const int base_x = int(threadgroup_position_in_grid.x) * 16 - 2;
    const int base_y = int(threadgroup_position_in_grid.y) * 16 - 2;

    // Cooperative load of 20x20 RGB halo tile into threadgroup shared memory
    // (20*20*3 floats = 4.8 KB), reducing global memory reads by ~16x.
    threadgroup float tile[20][20][3];
    const int tid = ly * 16 + lx;
    for (int idx = tid; idx < 400; idx += 256) {
        int ty = idx / 20;
        int tx = idx % 20;
        int iy = base_y + ty;
        int ix = base_x + tx;
        if (iy >= 0 && iy < H && ix >= 0 && ix < W) {
            const device T* ip = img + (((long)b * H + iy) * W + ix) * 3;
            tile[ty][tx][0] = float(ip[0]);
            tile[ty][tx][1] = float(ip[1]);
            tile[ty][tx][2] = float(ip[2]);
        } else {
            tile[ty][tx][0] = 0.f;
            tile[ty][tx][1] = 0.f;
            tile[ty][tx][2] = 0.f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (ox >= W || oy >= H) return;

    float sy = (H > 1) ? (float(oy) * float(IH - 1) / float(H - 1)) : 0.f;
    float sx = (W > 1) ? (float(ox) * float(IW - 1) / float(W - 1)) : 0.f;
    int y0 = min(int(floor(sy)), IH - 1);
    float fy = sy - float(y0);
    int y1 = min(y0 + 1, IH - 1);
    int x0 = min(int(floor(sx)), IW - 1);
    float fx = sx - float(x0);
    int x1 = min(x0 + 1, IW - 1);

    const device float* pbase = p1_1ch + (long)b * IH * IW;
    float acc = (1.f - fy) * ((1.f - fx) * pbase[y0 * IW + x0] + fx * pbase[y0 * IW + x1])
              + fy         * ((1.f - fx) * pbase[y1 * IW + x0] + fx * pbase[y1 * IW + x1]);

    int ry = (oy == 0) ? 0 : ((oy == H - 1) ? 2 : 1);
    int rx = (ox == 0) ? 0 : ((ox == W - 1) ? 2 : 1);
    int reg = ry * 3 + rx;
    acc += regb[reg];
    const device float* rw = regw + reg * 75;
    for (int dy = 0; dy < 5; dy++) {
        for (int dx = 0; dx < 5; dx++) {
            const device float* kp = rw + (dy * 5 + dx) * 3;
            acc += tile[ly + dy][lx + dx][0] * kp[0]
                 + tile[ly + dy][lx + dx][1] * kp[1]
                 + tile[ly + dy][lx + dx][2] * kp[2];
        }
    }
    out[((long)b * H + oy) * W + ox] = T(acc);
"#;

pub fn fused_tail_1ch(
    p1_1ch: &Array,
    img: &Array,
    regw: &Array,
    regb: &Array,
    s: &Stream,
) -> Array {
    let sh = img.shape();
    let (b, h, w) = (sh[0], sh[1], sh[2]);
    let k = TAIL_FUSED.get_or_init(|| {
        let hdr = header();
        MetalKernel::new(KernelDesc {
            name: "birefnet_fused_tail_1ch",
            inputs: &["p1_1ch", "img", "regw", "regb"],
            outputs: &["out"],
            source: TAIL_FUSED_SRC,
            header: &hdr,
        })
    });
    let gx = ((w + 15) / 16) * 16;
    let gy = ((h + 15) / 16) * 16;
    k.apply(
        &[p1_1ch, img, regw, regb],
        &[b, h, w, 1],
        img.dtype(),
        (gx, gy, b),
        (16, 16, 1),
        Some(("T", img.dtype())),
        s,
    )
}

// ---------------------------------------------------------------------------
// Streaming temporal alignment: bilateral 5x5 patch optical flow + color-guided
// bilinear warp of cached Decoder `p3` (~0.18 ms on GPU).
// ---------------------------------------------------------------------------

const BILATERAL_FLOW_SRC: &str = r#"
    const int H4 = cur_img_shape[1];
    const int W4 = cur_img_shape[2];
    const int Hp = H4 >> 2;
    const int Wp = W4 >> 2;

    const int px = int(thread_position_in_grid.x);
    const int py = int(thread_position_in_grid.y);
    if (px >= Wp || py >= Hp) return;

    const int cy = min(py * 4 + 2, H4 - 1);
    const int cx = min(px * 4 + 2, W4 - 1);
    const int c_off = (cy * W4 + cx) * 3;
    const float3 c_rgb = float3(cur_img[c_off], cur_img[c_off + 1], cur_img[c_off + 2]);

    float3 patch_c[25];
    float  patch_w[25];
    int idx = 0;
    for (int oy = -2; oy <= 2; oy++) {
        const int yy = clamp(cy + oy * 2, 0, H4 - 1);
        for (int ox = -2; ox <= 2; ox++) {
            const int xx = clamp(cx + ox * 2, 0, W4 - 1);
            const int o = (yy * W4 + xx) * 3;
            const float3 v = float3(cur_img[o], cur_img[o + 1], cur_img[o + 2]);
            patch_c[idx] = v;
            const float diff = fabs(v.x - c_rgb.x) + fabs(v.y - c_rgb.y) + fabs(v.z - c_rgb.z);
            patch_w[idx] = metal::exp(-diff * 1.2f);
            idx++;
        }
    }

    auto eval_cost = [&](int dy, int dx) -> float {
        float sad = 0.0f;
        int k = 0;
        for (int oy = -2; oy <= 2; oy++) {
            const int yy = clamp(cy + dy + oy * 2, 0, H4 - 1);
            for (int ox = -2; ox <= 2; ox++) {
                const int xx = clamp(cx + dx + ox * 2, 0, W4 - 1);
                const int o = (yy * W4 + xx) * 3;
                const float3 kv = float3(kf_img[o], kf_img[o + 1], kf_img[o + 2]);
                const float3 dv = fabs(patch_c[k] - kv);
                sad += patch_w[k] * (dv.x + dv.y + dv.z);
                k++;
            }
        }
        return sad;
    };

    const int RADIUS = 13; // +-13 in 256x256 = +-52px at 1024x1024 (4px per step!)
    const float cost0 = eval_cost(0, 0);
    int best_dy = 0;
    int best_dx = 0;
    float best_raw = cost0;
    float best_pen = cost0;

    if (cost0 > 0.05f) {
        // Coarse step-3 search (+-12), then 3x3 step-1 refinement -> 81 + 8 = 89 evals
        for (int dy = -12; dy <= 12; dy += 3) {
            for (int dx = -12; dx <= 12; dx += 3) {
                float raw = eval_cost(dy, dx);
                float pen = raw + float(abs(dy) + abs(dx)) * 0.008f;
                if (pen < best_pen) {
                    best_pen = pen;
                    best_raw = raw;
                    best_dy = dy;
                    best_dx = dx;
                }
            }
        }
        const int c_dy = best_dy;
        const int c_dx = best_dx;
        for (int oy = -1; oy <= 1; oy++) {
            for (int ox = -1; ox <= 1; ox++) {
                if (oy == 0 && ox == 0) continue;
                const int dy = clamp(c_dy + oy, -RADIUS, RADIUS);
                const int dx = clamp(c_dx + ox, -RADIUS, RADIUS);
                float raw = eval_cost(dy, dx);
                float pen = raw + float(abs(dy) + abs(dx)) * 0.008f;
                if (pen < best_pen) {
                    best_pen = pen;
                    best_raw = raw;
                    best_dy = dy;
                    best_dx = dx;
                }
            }
        }
    }

    float sub_dy = float(best_dy);
    float sub_dx = float(best_dx);
    if (cost0 > 0.05f && ((best_dy == 0 && best_dx == 0) || best_raw < cost0 * 0.97f)) {
        if (best_dy > -RADIUS && best_dy < RADIUS) {
            float cm = eval_cost(best_dy - 1, best_dx);
            float cp = eval_cost(best_dy + 1, best_dx);
            float den = 2.0f * (cm - 2.0f * best_raw + cp);
            if (den > 1e-3f && best_raw <= min(cm, cp) + 1e-3f) {
                sub_dy += clamp((cm - cp) / den, -0.5f, 0.5f);
            }
        }
        if (best_dx > -RADIUS && best_dx < RADIUS) {
            float cm = eval_cost(best_dy, best_dx - 1);
            float cp = eval_cost(best_dy, best_dx + 1);
            float den = 2.0f * (cm - 2.0f * best_raw + cp);
            if (den > 1e-3f && best_raw <= min(cm, cp) + 1e-3f) {
                sub_dx += clamp((cm - cp) / den, -0.5f, 0.5f);
            }
        }
    } else {
        sub_dy = 0.0f;
        sub_dx = 0.0f;
    }

    const int out_off = (py * Wp + px) * 2;
    out_flow[out_off]     = sub_dy * 0.25f;
    out_flow[out_off + 1] = sub_dx * 0.25f;
"#;

const SMOOTH_FLOW_SRC: &str = r#"
    const int H = flow_shape[1];
    const int W = flow_shape[2];
    const int H4 = cur_img_shape[1];
    const int W4 = cur_img_shape[2];

    const int px = int(thread_position_in_grid.x);
    const int py = int(thread_position_in_grid.y);
    if (px >= W || py >= H) return;

    const int cy = min(py * 4 + 2, H4 - 1);
    const int cx = min(px * 4 + 2, W4 - 1);
    const int co = (cy * W4 + cx) * 3;
    const float3 c_rgb = float3(cur_img[co], cur_img[co + 1], cur_img[co + 2]);

    float sum_dy = 0.0f;
    float sum_dx = 0.0f;
    float sum_w  = 0.0f;
    for (int oy = -1; oy <= 1; oy++) {
        const int yy = clamp(py + oy, 0, H - 1);
        const int ncy = min(yy * 4 + 2, H4 - 1);
        for (int ox = -1; ox <= 1; ox++) {
            const int xx = clamp(px + ox, 0, W - 1);
            const int ncx = min(xx * 4 + 2, W4 - 1);
            const int no = (ncy * W4 + ncx) * 3;
            const float3 n_rgb = float3(cur_img[no], cur_img[no + 1], cur_img[no + 2]);
            const float cdiff = fabs(n_rgb.x - c_rgb.x) + fabs(n_rgb.y - c_rgb.y) + fabs(n_rgb.z - c_rgb.z);
            const int fo = (yy * W + xx) * 2;
            const float fdy = flow[fo];
            const float fdx = flow[fo + 1];
            const float mag_boost = 1.0f + 3.0f * metal::sqrt(fdy * fdy + fdx * fdx);
            const float w = metal::exp(-cdiff * 2.0f) * mag_boost;
            sum_dy += w * fdy;
            sum_dx += w * fdx;
            sum_w  += w;
        }
    }

    const int out_off = (py * W + px) * 2;
    out_flow[out_off]     = clamp(float(py) + sum_dy / sum_w, 0.0f, float(H - 1));
    out_flow[out_off + 1] = clamp(float(px) + sum_dx / sum_w, 0.0f, float(W - 1));
"#;

const WARP_P3_SRC: &str = r#"
    const int H = p3_shape[1];
    const int W = p3_shape[2];
    const int C = p3_shape[3];
    const int cvec = (C + VEC - 1) / VEC;

    const int x0_g = int(thread_position_in_grid.x);
    const int c0 = (x0_g % cvec) * VEC;
    const int px = x0_g / cvec;
    const int py = int(thread_position_in_grid.y);
    if (px >= W || py >= H) return;

    const int fo = (py * W + px) * 2;
    const float sy = coords[fo];
    const float sx = coords[fo + 1];

    const int y0 = int(floor(sy));
    const int x0 = int(floor(sx));
    const int y1 = min(y0 + 1, H - 1);
    const int x1 = min(x0 + 1, W - 1);
    const float wy = sy - float(y0);
    const float wx = sx - float(x0);

    const float w00 = (1.0f - wy) * (1.0f - wx);
    const float w01 = (1.0f - wy) * wx;
    const float w10 = wy * (1.0f - wx);
    const float w11 = wy * wx;

    const device T* p00 = p3 + ((long)y0 * W + x0) * C + c0;
    const device T* p01 = p3 + ((long)y0 * W + x1) * C + c0;
    const device T* p10 = p3 + ((long)y1 * W + x0) * C + c0;
    const device T* p11 = p3 + ((long)y1 * W + x1) * C + c0;
    device T* dst = out + ((long)py * W + px) * C + c0;

    if (TAIL) {
        for (int j = 0; j < VEC; j++) {
            if (c0 + j >= C) break;
            dst[j] = T(w00 * float(p00[j]) + w01 * float(p01[j])
                     + w10 * float(p10[j]) + w11 * float(p11[j]));
        }
    } else {
        const device vec<T, 4>* q00 = (const device vec<T, 4>*)p00;
        const device vec<T, 4>* q01 = (const device vec<T, 4>*)p01;
        const device vec<T, 4>* q10 = (const device vec<T, 4>*)p10;
        const device vec<T, 4>* q11 = (const device vec<T, 4>*)p11;
        device vec<T, 4>* qdst = (device vec<T, 4>*)dst;
        qdst[0] = vec<T, 4>(w00 * float4(q00[0]) + w01 * float4(q01[0]) + w10 * float4(q10[0]) + w11 * float4(q11[0]));
        qdst[1] = vec<T, 4>(w00 * float4(q00[1]) + w01 * float4(q01[1]) + w10 * float4(q10[1]) + w11 * float4(q11[1]));
    }
"#;

/// Align a temporally cached `p3` `(1, Hp, Wp, C)` onto the current frame using
/// bilateral 5x5 patch optical flow between `kf_guide` and `cur_guide`
/// (both `(1, 2*Hp, 2*Wp, 3)`).
pub fn bilateral_warp_p3(
    p3: &Array,
    kf_guide: &Array,
    cur_guide: &Array,
    s: &Stream,
) -> Array {
    if !enabled(s) || !dtype_ok(p3.dtype()) || !dtype_ok(cur_guide.dtype()) {
        return p3.clone();
    }
    let sh = p3.shape();
    if sh[0] != 1 {
        return p3.clone();
    }
    let (h, w, c) = (sh[1], sh[2], sh[3]);
    let kf = BILATERAL_FLOW.get_or_init(|| {
        let hdr = header();
        MetalKernel::new(KernelDesc {
            name: "birefnet_bilateral_flow",
            inputs: &["kf_img", "cur_img"],
            outputs: &["out_flow"],
            source: BILATERAL_FLOW_SRC,
            header: &hdr,
        })
    });
    let ks = SMOOTH_FLOW.get_or_init(|| {
        let hdr = header();
        MetalKernel::new(KernelDesc {
            name: "birefnet_smooth_flow",
            inputs: &["flow", "cur_img"],
            outputs: &["out_flow"],
            source: SMOOTH_FLOW_SRC,
            header: &hdr,
        })
    });
    let kw = WARP_P3.get_or_init(|| {
        let hdr = header();
        MetalKernel::new(KernelDesc {
            name: "birefnet_warp_p3",
            inputs: &["p3", "coords"],
            outputs: &["out"],
            source: WARP_P3_SRC,
            header: &hdr,
        })
    });
    let flow = kf.apply_tmpl(
        &[kf_guide, cur_guide],
        &[1, h, w, 2],
        DType::F32,
        (w, h, 1),
        (8.min(w), 8.min(h), 1),
        &[],
        s,
    );
    let coords = ks.apply_tmpl(
        &[&flow, cur_guide],
        &[1, h, w, 2],
        DType::F32,
        (w, h, 1),
        (8.min(w), 8.min(h), 1),
        &[],
        s,
    );
    let cvec = (c + VEC - 1) / VEC;
    let gx = w * cvec;
    let tx = gx.min(256);
    let tail = c % VEC != 0;
    kw.apply_tmpl(
        &[p3, &coords],
        &sh,
        p3.dtype(),
        (gx, h, 1),
        (tx, 1, 1),
        &[TmplArg::DType("T", p3.dtype()), TmplArg::Bool("TAIL", tail)],
        s,
    )
}

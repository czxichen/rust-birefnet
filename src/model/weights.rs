//! Converts PyTorch `state_dict` tensors into MLX arrays.
//!
//! Two transformations happen here, once per model load:
//!
//! 1. **BatchNorm folding.**  Every `BatchNorm2d` in this network directly
//!    follows a convolution, so `y = BN(conv(x))` is algebraically identical to
//!    a conv with `w' = w * gamma/sqrt(var+eps)` and
//!    `b' = (b - mean) * gamma/sqrt(var+eps) + beta`.  Folding removes 66 ops
//!    per forward pass and is numerically neutral (it is what eval-mode
//!    inference frameworks do).
//! 2. **Layout conversion.**  PyTorch stores conv weights as `(O, I, kh, kw)`
//!    and linear weights as `(out, in)`; MLX wants `(O, kh, kw, I)` (NHWC) and
//!    `(in, out)`.

use std::borrow::Cow;

use half::f16;

use crate::mlx::{Array, DType, Stream};
use crate::safetensors::SafeTensors;

pub const BN_EPS: f32 = 1e-5;

pub struct Loader<'a> {
    pub st: &'a SafeTensors,
    pub dtype: DType,
    pub s: &'a Stream,
}

/// A conv weight plus its (possibly BatchNorm-folded) bias.
pub struct ConvParams {
    pub w: Array,
    pub b: Option<Array>,
}

impl<'a> Loader<'a> {
    pub fn new(st: &'a SafeTensors, dtype: DType, s: &'a Stream) -> Self {
        Self { st, dtype, s }
    }

    /// Build an array in the model dtype from f32 host data.
    pub fn mk(&self, data: &[f32], shape: &[i32]) -> Array {
        match self.dtype {
            DType::F16 => Array::from_f16(
                &data.iter().map(|&v| f16::from_f32(v)).collect::<Vec<_>>(),
                shape,
            ),
            _ => Array::from_f32(data, shape),
        }
    }

    fn bias_name(weight_name: &str) -> String {
        weight_name
            .strip_suffix(".weight")
            .map(|p| format!("{p}.bias"))
            .unwrap_or_else(|| format!("{weight_name}.bias"))
    }

    /// Load a conv weight `(O, I, kh, kw)` -> `(O, kh, kw, I)`, folding `bn`
    /// (a module prefix such as `decoder.decoder_block4.bn_in`) when given.
    pub fn conv(&self, weight_name: &str, bn: Option<&str>) -> ConvParams {
        let shape = self
            .st
            .shape(weight_name)
            .unwrap_or_else(|| panic!("missing conv weight: {weight_name}"));
        assert_eq!(shape.len(), 4, "{weight_name} is not a 4-D conv weight");
        let (o, i, kh, kw) = (shape[0], shape[1], shape[2], shape[3]);
        let w = self.st.to_f32_cow(weight_name);

        let has_bias = self.st.has(&Self::bias_name(weight_name));
        let mut bias: Vec<f32> = if has_bias {
            self.st.to_f32(&Self::bias_name(weight_name))
        } else {
            vec![0.0; o]
        };

        let mut scale = vec![1f32; o];
        if let Some(prefix) = bn {
            let gamma = self.st.to_f32_cow(&format!("{prefix}.weight"));
            let beta = self.st.to_f32_cow(&format!("{prefix}.bias"));
            let mean = self.st.to_f32_cow(&format!("{prefix}.running_mean"));
            let var = self.st.to_f32_cow(&format!("{prefix}.running_var"));
            for oc in 0..o {
                scale[oc] = gamma[oc] / (var[oc] + BN_EPS).sqrt();
                bias[oc] = (bias[oc] - mean[oc]) * scale[oc] + beta[oc];
            }
        }

        let w = match self.dtype {
            DType::F16 => {
                let mut out_w = vec![f16::ZERO; o * kh * kw * i];
                for (oc, &sc) in scale.iter().enumerate() {
                    let oc_src = oc * i;
                    let oc_dst = oc * kh;
                    for ic in 0..i {
                        let ic_src = (oc_src + ic) * kh;
                        for y in 0..kh {
                            let y_src = (ic_src + y) * kw;
                            let y_dst = (oc_dst + y) * kw;
                            for x in 0..kw {
                                out_w[(y_dst + x) * i + ic] = f16::from_f32(w[y_src + x] * sc);
                            }
                        }
                    }
                }
                Array::from_f16(&out_w, &[o as i32, kh as i32, kw as i32, i as i32])
            }
            _ => {
                let mut out_w = vec![0f32; o * kh * kw * i];
                for (oc, &sc) in scale.iter().enumerate() {
                    let oc_src = oc * i;
                    let oc_dst = oc * kh;
                    for ic in 0..i {
                        let ic_src = (oc_src + ic) * kh;
                        for y in 0..kh {
                            let y_src = (ic_src + y) * kw;
                            let y_dst = (oc_dst + y) * kw;
                            for x in 0..kw {
                                out_w[(y_dst + x) * i + ic] = w[y_src + x] * sc;
                            }
                        }
                    }
                }
                Array::from_f32(&out_w, &[o as i32, kh as i32, kw as i32, i as i32])
            }
        };
        let b = if has_bias || bn.is_some() {
            Some(self.mk(&bias, &[o as i32]))
        } else {
            None
        };
        ConvParams { w, b }
    }

    /// Load a 1x1 conv weight `(O, I, 1, 1)` directly as a 2D `Linear` weight
    /// `(I, O)` with optional BatchNorm folding, so forward uses fused `addmm`.
    pub fn conv1x1_as_linear(&self, weight_name: &str, bn: Option<&str>) -> super::ops::Linear {
        let shape = self
            .st
            .shape(weight_name)
            .unwrap_or_else(|| panic!("missing conv1x1 weight: {weight_name}"));
        assert_eq!(shape.len(), 4, "{weight_name} is not a 4-D conv weight");
        assert_eq!((shape[2], shape[3]), (1, 1), "{weight_name} is not 1x1");
        let (o, i) = (shape[0], shape[1]);
        let w = self.st.to_f32_cow(weight_name);

        let has_bias = self.st.has(&Self::bias_name(weight_name));
        let mut bias: Vec<f32> = if has_bias {
            self.st.to_f32(&Self::bias_name(weight_name))
        } else {
            vec![0.0; o]
        };

        let mut scale = vec![1f32; o];
        if let Some(prefix) = bn {
            let gamma = self.st.to_f32_cow(&format!("{prefix}.weight"));
            let beta = self.st.to_f32_cow(&format!("{prefix}.bias"));
            let mean = self.st.to_f32_cow(&format!("{prefix}.running_mean"));
            let var = self.st.to_f32_cow(&format!("{prefix}.running_var"));
            for oc in 0..o {
                scale[oc] = gamma[oc] / (var[oc] + BN_EPS).sqrt();
                bias[oc] = (bias[oc] - mean[oc]) * scale[oc] + beta[oc];
            }
        }

        let w_nk = match self.dtype {
            DType::F16 => {
                let mut t = vec![f16::ZERO; o * i];
                for (oc, &sc) in scale.iter().enumerate() {
                    let row = &w[oc * i..(oc + 1) * i];
                    let dst = &mut t[oc * i..(oc + 1) * i];
                    for (ic, &val) in row.iter().enumerate() {
                        dst[ic] = f16::from_f32(val * sc);
                    }
                }
                Array::from_f16(&t, &[o as i32, i as i32])
            }
            _ => {
                let mut t = vec![0f32; o * i];
                for (oc, &sc) in scale.iter().enumerate() {
                    let row = &w[oc * i..(oc + 1) * i];
                    let dst = &mut t[oc * i..(oc + 1) * i];
                    for (ic, &val) in row.iter().enumerate() {
                        dst[ic] = val * sc;
                    }
                }
                Array::from_f32(&t, &[o as i32, i as i32])
            }
        };
        let w_arr = crate::mlx::transpose(&w_nk, self.s);
        w_arr.eval();
        let b = if has_bias || bn.is_some() {
            Some(self.mk(&bias, &[o as i32]))
        } else {
            None
        };
        super::ops::Linear { w: w_arr, b, q: None }
    }

    /// Load a linear weight `(out, in)` -> `(in, out)`, optionally quantizing
    /// to 8-bit affine (`group_size = 64`) for memory-bound Swin blocks.
    pub fn linear_opt_q8(
        &self,
        weight_name: &str,
        q8: bool,
        s: &crate::mlx::Stream,
    ) -> super::ops::Linear {
        let shape = self
            .st
            .shape(weight_name)
            .unwrap_or_else(|| panic!("missing linear weight: {weight_name}"));
        assert_eq!(shape.len(), 2);
        let (out_f, in_f) = (shape[0], shape[1]);
        if q8 && self.dtype == DType::F16 && in_f.is_multiple_of(64) && out_f >= 128 {
            let w_f32 = self.st.to_f32_cow(weight_name);
            let w_f16: Vec<f16> = w_f32.iter().map(|&v| f16::from_f32(v)).collect();
            let w_raw = Array::from_f16(&w_f16, &[out_f as i32, in_f as i32]);
            let (wq, scales, biases) = crate::mlx::quantize(&w_raw, 64, 8, s);
            wq.eval();
            scales.eval();
            biases.eval();
            let bias_name = Self::bias_name(weight_name);
            let b = if self.st.has(&bias_name) {
                Some(self.mk(&self.st.to_f32_cow(&bias_name), &[out_f as i32]))
            } else {
                None
            };
            return super::ops::Linear {
                w: Array::empty(),
                b,
                q: Some(super::ops::QuantizedWeight {
                    wq,
                    scales,
                    biases,
                    group_size: 64,
                    bits: 8,
                }),
            };
        }
        let (w, b) = self.linear(weight_name);
        super::ops::Linear { w, b, q: None }
    }

    /// Load a linear weight `(out, in)` as a zero-copy `(in, out)` transpose view
    /// so GEMMs hit MLX's native `(N, K)^T` layout without CPU transposition.
    pub fn linear(&self, weight_name: &str) -> (Array, Option<Array>) {
        let shape = self
            .st
            .shape(weight_name)
            .unwrap_or_else(|| panic!("missing linear weight: {weight_name}"));
        assert_eq!(shape.len(), 2);
        let (out_f, in_f) = (shape[0], shape[1]);
        let w = self.st.to_f32_cow(weight_name);
        let w_nk = match self.dtype {
            DType::F16 => {
                let t: Vec<f16> = w.iter().map(|&v| f16::from_f32(v)).collect();
                Array::from_f16(&t, &[out_f as i32, in_f as i32])
            }
            _ => Array::from_f32(&w, &[out_f as i32, in_f as i32]),
        };
        let w_arr = crate::mlx::transpose(&w_nk, self.s);
        w_arr.eval();
        let bias_name = Self::bias_name(weight_name);
        let b = if self.st.has(&bias_name) {
            Some(self.mk(&self.st.to_f32_cow(&bias_name), &[out_f as i32]))
        } else {
            None
        };
        (w_arr, b)
    }

    /// Load a conv weight `(O, I, kh, kw)` directly packed as `(kh*kw*I, O)` for
    /// deformable conv GEMM, with optional BatchNorm folding, avoiding an MLX
    /// upload/download round-trip.
    pub fn conv_packed_gemm(&self, weight_name: &str, bn: Option<&str>) -> ConvParams {
        let shape = self
            .st
            .shape(weight_name)
            .unwrap_or_else(|| panic!("missing conv weight: {weight_name}"));
        assert_eq!(shape.len(), 4, "{weight_name} is not a 4-D conv weight");
        let (o, i, kh, kw) = (shape[0], shape[1], shape[2], shape[3]);
        let w = self.st.to_f32_cow(weight_name);
        let has_bias = self.st.has(&Self::bias_name(weight_name));
        let mut bias: Vec<f32> = if has_bias {
            self.st.to_f32(&Self::bias_name(weight_name))
        } else {
            vec![0.0; o]
        };
        let mut scale = vec![1f32; o];
        if let Some(prefix) = bn {
            let gamma = self.st.to_f32_cow(&format!("{prefix}.weight"));
            let beta = self.st.to_f32_cow(&format!("{prefix}.bias"));
            let mean = self.st.to_f32_cow(&format!("{prefix}.running_mean"));
            let var = self.st.to_f32_cow(&format!("{prefix}.running_var"));
            for oc in 0..o {
                scale[oc] = gamma[oc] / (var[oc] + BN_EPS).sqrt();
                bias[oc] = (bias[oc] - mean[oc]) * scale[oc] + beta[oc];
            }
        }
        let kk = kh * kw;
        let w_arr = match self.dtype {
            DType::F16 => {
                let mut out_w = vec![f16::ZERO; kk * i * o];
                for (oc, &sc) in scale.iter().enumerate() {
                    let oc_src = oc * i;
                    for ic in 0..i {
                        let ic_src = (oc_src + ic) * kk;
                        for p in 0..kk {
                            out_w[(p * i + ic) * o + oc] = f16::from_f32(w[ic_src + p] * sc);
                        }
                    }
                }
                Array::from_f16(&out_w, &[(kk * i) as i32, o as i32])
            }
            _ => {
                let mut out_w = vec![0f32; kk * i * o];
                for (oc, &sc) in scale.iter().enumerate() {
                    let oc_src = oc * i;
                    for ic in 0..i {
                        let ic_src = (oc_src + ic) * kk;
                        for p in 0..kk {
                            out_w[(p * i + ic) * o + oc] = w[ic_src + p] * sc;
                        }
                    }
                }
                Array::from_f32(&out_w, &[(kk * i) as i32, o as i32])
            }
        };
        let b = if has_bias || bn.is_some() {
            Some(self.mk(&bias, &[o as i32]))
        } else {
            None
        };
        ConvParams { w: w_arr, b }
    }

    /// LayerNorm parameters (weight, bias).
    pub fn norm(&self, prefix: &str) -> (Array, Array) {
        let w: Cow<'_, [f32]> = self.st.to_f32_cow(&format!("{prefix}.weight"));
        let b: Cow<'_, [f32]> = self.st.to_f32_cow(&format!("{prefix}.bias"));
        let n = w.len() as i32;
        (self.mk(&w, &[n]), self.mk(&b, &[n]))
    }

    /// Expand a Swin relative-position-bias table into the additive attention
    /// bias, shape `(1, heads, N, N)`.
    pub fn rel_pos_bias(&self, prefix: &str, heads: i32) -> Array {
        let table = self.st.to_f32(&format!("{prefix}.relative_position_bias_table"));
        let index: Vec<i64> = self.st.i64(&format!("{prefix}.relative_position_index"));
        let n = (index.len() as f64).sqrt() as usize;
        assert_eq!(n * n, index.len(), "relative_position_index not square");
        let mut out = vec![0f32; heads as usize * n * n];
        for r in 0..n {
            for c in 0..n {
                let idx = index[r * n + c] as usize;
                for h in 0..heads as usize {
                    out[h * n * n + r * n + c] = table[idx * heads as usize + h];
                }
            }
        }
        self.mk(&out, &[1, heads, n as i32, n as i32])
    }
}

/// Region-ID map `(hp, wp)` for Swin shifted-window attention on the host.
fn shift_region_map(hp: i32, wp: i32, ws: i32, shift: i32) -> Vec<i32> {
    let mut img = vec![0i32; (hp * wp) as usize];
    let hs = [0i32, hp - ws, hp - shift];
    let he = [hp - ws, hp - shift, hp];
    let wss = [0i32, wp - ws, wp - shift];
    let wse = [wp - ws, wp - shift, wp];
    let mut cnt = 0i32;
    for hi in 0..3 {
        for wi in 0..3 {
            for y in hs[hi]..he[hi] {
                for x in wss[wi]..wse[wi] {
                    img[(y * wp + x) as usize] = cnt;
                }
            }
            cnt += 1;
        }
    }
    img
}

fn mask_from_window_regions(
    win: &Array,
    n_win: i32,
    n: i32,
    dtype: crate::mlx::DType,
    s: &crate::mlx::Stream,
) -> Array {
    use crate::mlx as m;
    let a = m::reshape(win, &[n_win, n, 1], s);
    let b = m::reshape(win, &[n_win, 1, n], s);
    let diff = m::sub(&a, &b, s);
    let zero = m::scalar_like(&diff, 0.0);
    let neq = m::not_equal(&diff, &zero, s);
    let scaled = m::mul_scalar(&m::astype(&neq, dtype, s), -100.0, s);
    let out = m::expand_dims(&scaled, 1, s);
    out.eval();
    out
}

/// Additive mask for the shifted-window attention.
///
/// The region-id map is built on the host (it is only `hp*wp` entries) and the
/// `(nW, 1, ws*ws, ws*ws)` comparison is done on the GPU: 484x144x144 entries
/// on the CPU took ~300 ms per resolution, on the GPU it is <2 ms.
pub fn shift_attn_mask(
    hp: i32,
    wp: i32,
    ws: i32,
    shift: i32,
    dtype: crate::mlx::DType,
    s: &crate::mlx::Stream,
) -> Array {
    let img = shift_region_map(hp, wp, ws, shift);
    let n = ws * ws;
    let nh = hp / ws;
    let nw = wp / ws;
    let img = Array::from_i32(&img, &[1, hp, wp, 1]);
    let win = crate::model::ops::window_partition(&img, ws, s); // (nW, n, 1)
    mask_from_window_regions(&win, nh * nw, n, dtype, s)
}

/// Build ONLY the `nh + nw - 1` border windows' attention mask directly without
/// materializing the full `(nh*nw, 1, ws*ws, ws*ws)` tensor (~20 MB saved at 1024²).
/// Order matches `SPLIT_BORDER`: `(0..nh-1, nw-1)` then `(nh-1, 0..nw)`.
pub fn border_shift_attn_mask(
    hp: i32,
    wp: i32,
    ws: i32,
    shift: i32,
    dtype: crate::mlx::DType,
    s: &crate::mlx::Stream,
) -> Array {
    let img = shift_region_map(hp, wp, ws, shift);
    let n = ws * ws;
    let nh = hp / ws;
    let nw = wp / ws;
    let n_brd = nh + nw - 1;
    let mut brd_regions = Vec::with_capacity((n_brd * n) as usize);
    let mut push_win = |h_idx: i32, w_idx: i32| {
        let y0 = h_idx * ws;
        let x0 = w_idx * ws;
        for ty in 0..ws {
            let row = ((y0 + ty) * wp + x0) as usize;
            brd_regions.extend_from_slice(&img[row..row + ws as usize]);
        }
    };
    for h_idx in 0..(nh - 1) {
        push_win(h_idx, nw - 1);
    }
    for w_idx in 0..nw {
        push_win(nh - 1, w_idx);
    }
    let win = Array::from_i32(&brd_regions, &[n_brd, n, 1]);
    mask_from_window_regions(&win, n_brd, n, dtype, s)
}

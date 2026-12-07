//! Swin Transformer v1 backbone (the `swin_v1_l` variant used by BiRefNet).

use std::cell::{Cell, RefCell};
use std::collections::HashMap;

use crate::mlx::{self as m, Array, Stream};
use crate::model::ops::{self, dump, LayerNorm, Linear};

use super::weights::Loader;

pub struct SwinConfig {
    pub embed_dim: i32,
    pub depths: Vec<i32>,
    pub num_heads: Vec<i32>,
    pub window: i32,
    pub out_indices: Vec<usize>,
}

impl SwinConfig {
    /// Derive the architecture from the checkpoint itself, so the same code
    /// can run `swin_v1_t/s/b/l` BiRefNet variants.
    pub fn detect(st: &crate::safetensors::SafeTensors) -> Self {
        let embed_dim = st
            .shape("bb.patch_embed.proj.weight")
            .expect("BiRefNet checkpoint: missing bb.patch_embed.proj.weight")[0] as i32;
        let mut depths = Vec::new();
        let mut num_heads = Vec::new();
        for stage in 0..4 {
            let mut depth = 0;
            while st.has(&format!("bb.layers.{stage}.blocks.{depth}.norm1.weight")) {
                depth += 1;
            }
            if depth == 0 {
                break;
            }
            depths.push(depth);
            num_heads.push(
                st.shape(&format!(
                    "bb.layers.{stage}.blocks.0.attn.relative_position_bias_table"
                ))
                .expect("BiRefNet checkpoint: missing relative_position_bias_table")[1] as i32,
            );
        }
        let window_tokens = st
            .shape("bb.layers.0.blocks.0.attn.relative_position_index")
            .expect("BiRefNet checkpoint: missing relative_position_index")[0] as i32;
        let window = (window_tokens as f64).sqrt() as i32;
        assert!(window > 0, "invalid Swin window size");
        SwinConfig {
            embed_dim,
            depths,
            num_heads,
            window,
            out_indices: vec![0, 1, 2, 3],
        }
    }
}

pub struct PatchMerging {
    norm: LayerNorm,
    reduction: Linear,
}

impl PatchMerging {
    pub fn load(l: &Loader, prefix: &str, q8: bool, s: &Stream) -> Self {
        let (w, b) = l.norm(&format!("{prefix}.norm"));
        let reduction = l.linear_opt_q8(&format!("{prefix}.reduction.weight"), q8, s);
        Self {
            norm: LayerNorm { w, b, eps: ops::LN_EPS },
            reduction,
        }
    }

    pub fn forward(&self, x: &Array, s: &Stream) -> Array {
        let sh = x.shape();
        let (b, h, w, c) = (sh[0], sh[1], sh[2], sh[3]);
        let x = ops::pad_hw(x, h % 2, w % 2, s);
        let (h2, w2) = ((h + 1) / 2, (w + 1) / 2);
        // (B, 2*H2, 2*W2, C) -> (B, H2, 2_dy, W2, 2_dx, C) -> permute to (B, H2, W2, 2_dx, 2_dy, C)
        // Flattens the trailing (2, 2, C) into (4*C) ordered (0,0), (1,0), (0,1), (1,1),
        // exactly matching PyTorch's `cat([x0, x1, x2, x3], -1)` without 4 slice+cat allocations.
        let r = m::reshape(&x, &[b, h2, 2, w2, 2, c], s);
        let t = m::transpose_axes(&r, &[0, 1, 3, 4, 2, 5], s);
        let flat = m::reshape(&t, &[b * h2 * w2, 4 * c], s);
        let normed = self.norm.forward(&flat, s);
        let red = self.reduction.forward(&normed, s); // (B, h2*w2, 2C)
        m::reshape(&red, &[b, h2, w2, 2 * c], s)
    }
}

pub struct WindowAttention {
    pub qkv: Linear,
    pub proj: Linear,
    /// `(1, heads, N, N)` additive bias, precomputed at load time.
    pub rel_bias: Array,
    pub heads: i32,
    pub head_dim: i32,
    pub scale: f32,
    /// Debug-only: dump the module output under this name.
    pub dump_name: Option<String>,
}

#[derive(Clone)]
pub struct ShiftMaskEntry {
    pub full: Option<Array>,
    /// Compact `(nh + nw - 1, 1, ws*ws, ws*ws)` mask for border windows only,
    /// paired with `n_interior = (nh - 1) * (nw - 1)`.
    pub border: Option<(Array, i32)>,
}

impl WindowAttention {
    /// Run SDPA over pre-split `(q, k, v)` of shape `(nW, heads, N, head_dim)`.
    /// When `border_mask` is `Some((mk_brd, n_int))` and `chunk` is disabled,
    /// returns `(out_interior, Some(out_border))` directly so callers avoid
    /// concatenating border windows before window reversal.
    fn sdpa_qkv(
        &self,
        (q, k, v): (&Array, &Array, &Array),
        mask: Option<&Array>,
        border_mask: Option<(&Array, i32)>,
        chunk: i32,
        s: &Stream,
    ) -> (Array, Option<Array>) {
        let nw = q.shape()[0];
        let eff_chunk = if chunk <= 0 || chunk >= nw { nw } else { chunk };
        if let Some((mk_brd, n_int)) = border_mask.filter(|_| eff_chunk >= nw) {
            // Fast split path: interior windows (91% of Stage 0, 83% of Stage 1,
            // 69% of Stage 2) have an identically zero shift mask and reuse the
            // L1-resident `rel_bias` directly without allocating a 4-D `cm` tensor.
            let q_int = m::slice_axis(q, 0, 0, n_int, s);
            let k_int = m::slice_axis(k, 0, 0, n_int, s);
            let v_int = m::slice_axis(v, 0, 0, n_int, s);
            let out_int = m::sdpa(&q_int, &k_int, &v_int, self.scale, Some(&self.rel_bias), s);

            let q_brd = m::slice_axis(q, 0, n_int, nw, s);
            let k_brd = m::slice_axis(k, 0, n_int, nw, s);
            let v_brd = m::slice_axis(v, 0, n_int, nw, s);
            let cm_brd = m::add(&self.rel_bias, mk_brd, s);
            let out_brd = m::sdpa(&q_brd, &k_brd, &v_brd, self.scale, Some(&cm_brd), s);
            (out_int, Some(out_brd))
        } else if eff_chunk >= nw {
            let out = match mask {
                None => m::sdpa(q, k, v, self.scale, Some(&self.rel_bias), s),
                Some(mk) => {
                    let cm = m::add(&self.rel_bias, mk, s);
                    m::sdpa(q, k, v, self.scale, Some(&cm), s)
                }
            };
            (out, None)
        } else {
            let mut outs: Vec<Array> =
                Vec::with_capacity(((nw + eff_chunk - 1) / eff_chunk) as usize);
            let mut i = 0;
            while i < nw {
                let j = (i + eff_chunk).min(nw);
                let qc = m::slice_axis(q, 0, i, j, s);
                let kc = m::slice_axis(k, 0, i, j, s);
                let vc = m::slice_axis(v, 0, i, j, s);
                let out_c = match mask {
                    None => m::sdpa(&qc, &kc, &vc, self.scale, Some(&self.rel_bias), s),
                    Some(mk) => {
                        let mc = m::slice_axis(mk, 0, i, j, s);
                        let cm = m::add(&self.rel_bias, &mc, s);
                        m::sdpa(&qc, &kc, &vc, self.scale, Some(&cm), s)
                    }
                };
                outs.push(out_c);
                i = j;
            }
            let refs: Vec<&Array> = outs.iter().collect();
            (m::concatenate(&refs, 0, s), None)
        }
    }

    /// `x`: `(nW, N, C)` -> `(nW, N, C)`.
    pub fn forward(
        &self,
        x: &Array,
        mask: Option<&Array>,
        border_mask: Option<(&Array, i32)>,
        chunk: i32,
        s: &Stream,
    ) -> Array {
        let sh = x.shape();
        let (nw, n, c) = (sh[0], sh[1], sh[2]);
        let (h, d) = (self.heads, self.head_dim);
        let x_2d = m::reshape(x, &[nw * n, c], s);
        let qkv = self.qkv.forward(&x_2d, s); // 2D in -> (nW*N, 3C), zero internal reshape
        let qkv = m::reshape(&qkv, &[nw, n, 3, h, d], s);
        let qkv = m::transpose_axes(&qkv, &[2, 0, 3, 1, 4], s); // (3, nW, h, N, d)
        let q = m::squeeze_axis(&m::slice_axis(&qkv, 0, 0, 1, s), 0, s);
        let k = m::squeeze_axis(&m::slice_axis(&qkv, 0, 1, 2, s), 0, s);
        let v = m::squeeze_axis(&m::slice_axis(&qkv, 0, 2, 3, s), 0, s);

        let (attn_int, attn_brd) = self.sdpa_qkv((&q, &k, &v), mask, border_mask, chunk, s);
        let attn_out = match attn_brd {
            Some(brd) => m::concatenate(&[&attn_int, &brd], 0, s),
            None => attn_int,
        };
        let oc = m::transpose_axes(&attn_out, &[0, 2, 1, 3], s); // (nW, N, h, d)
        let merged_2d = m::reshape(&oc, &[nw * n, c], s);
        let out_2d = self.proj.forward(&merged_2d, s); // 2D in -> (nW*N, C)
        let out = m::reshape(&out_2d, &[nw, n, c], s);
        if let Some(name) = &self.dump_name {
            dump(name, &out, s);
        }
        out
    }
}

pub struct SwinBlock {
    pub norm1: LayerNorm,
    pub attn: WindowAttention,
    pub norm2: LayerNorm,
    pub fc1: Linear,
    pub fc2: Linear,
    pub shift: i32,
    pub window: i32,
    /// Debug-only: dump the residual-stream block output under this name.
    pub dump_name: Option<String>,
}

impl SwinBlock {
    /// Run MLP (`fc1 -> gelu -> fc2`) + residual addition, chunking along the
    /// token dimension when `total_rows >= 32768` (Stage 0 at 1024²) to cut
    /// peak intermediate `(M, 4*C)` memory from ~192 MB to ~48 MB.
    fn mlp_add_residual_2d(
        &self,
        x_2d: &Array,
        n2_2d: &Array,
        total_rows: i32,
        fused_bias_in_x: bool,
        s: &Stream,
    ) -> Array {
        let chunks = if total_rows >= 32768 { 4 } else { 1 };
        let run_one = |xc: &Array, n2c: &Array| -> Array {
            let hdn = ops::gelu(&self.fc1.forward(n2c, s), s);
            if fused_bias_in_x {
                m::addmm(xc, &hdn, &self.fc2.w, 1.0, 1.0, s)
            } else {
                let mlp = self.fc2.forward(&hdn, s);
                m::add(xc, &mlp, s)
            }
        };
        if chunks == 1 {
            return run_one(x_2d, n2_2d);
        }
        let step = (total_rows + chunks - 1) / chunks;
        let mut outs = Vec::with_capacity(chunks as usize);
        let mut r0 = 0;
        while r0 < total_rows {
            let r1 = (r0 + step).min(total_rows);
            let xc = m::slice_axis(x_2d, 0, r0, r1, s);
            let n2c = m::slice_axis(n2_2d, 0, r0, r1, s);
            outs.push(run_one(&xc, &n2c));
            r0 = r1;
        }
        let refs: Vec<&Array> = outs.iter().collect();
        m::concatenate(&refs, 0, s)
    }

    pub fn forward(
        &self,
        x: &Array,
        mask: Option<&ShiftMaskEntry>,
        chunk: i32,
        s: &Stream,
    ) -> Array {
        let sh = x.shape();
        let (b, h, w, c) = (sh[0], sh[1], sh[2], sh[3]);
        let ws = self.window;
        let shortcut = x.clone();
        let hp = ((h + ws - 1) / ws) * ws;
        let wp = ((w + ws - 1) / ws) * ws;
        let (nh, nw) = (hp / ws, wp / ws);

        if super::kernels::swin_win_enabled(s)
            && super::kernels::dtype_ok_pub(x.dtype())
            && c % 32 == 0
            && self.attn.head_dim % 8 == 0
            && !ops::dump_enabled()
        {
            if let Some(qkv_b) = &self.attn.qkv.b {
                let total_win = b * nh * nw;
                let can_split_border = self.shift > 0
                    && b == 1
                    && nh >= 2
                    && nw >= 2
                    && (chunk <= 0 || chunk >= total_win)
                    && mask.and_then(|m| m.border.as_ref()).is_some();

                let total_rows = b * h * w;
                let n1 = self.norm1.forward(x, s);
                let n1_2d = m::reshape(&n1, &[total_rows, c], s);
                let qkv_2d = self.attn.qkv.forward(&n1_2d, s);
                let qkv_4d = m::reshape(&qkv_2d, &[b, h, w, 3 * c], s);
                let (q, k, v) = super::kernels::qkv_pad_roll_win_split(
                    &qkv_4d,
                    qkv_b,
                    self.attn.heads,
                    self.attn.head_dim,
                    ws,
                    self.shift,
                    hp,
                    wp,
                    can_split_border,
                    s,
                );

                let full_mk = mask.and_then(|m| m.full.as_ref());
                let brd_mk = if can_split_border {
                    mask.and_then(|m| m.border.as_ref().map(|(arr, n_int)| (arr, *n_int)))
                } else {
                    None
                };
                let (attn_int, attn_brd) =
                    self.attn.sdpa_qkv((&q, &k, &v), full_mk, brd_mk, chunk, s);

                let merged_2d = match &attn_brd {
                    Some(brd) => super::kernels::attn_win_rev_unroll_crop(
                        &attn_int,
                        brd,
                        b,
                        h,
                        w,
                        ws,
                        self.shift,
                        hp,
                        wp,
                        self.attn.heads,
                        self.attn.head_dim,
                        brd_mk.unwrap().1,
                        true,
                        s,
                    ),
                    None => super::kernels::attn_win_rev_unroll_crop(
                        &attn_int,
                        &attn_int,
                        b,
                        h,
                        w,
                        ws,
                        self.shift,
                        hp,
                        wp,
                        self.attn.heads,
                        self.attn.head_dim,
                        total_win,
                        false,
                        s,
                    ),
                };

                let shortcut_2d = m::reshape(&shortcut, &[total_rows, c], s);
                if self.attn.proj.q.is_none() && self.fc2.q.is_none() {
                    if let (Some(proj_b), Some(fc2_b)) = (&self.attn.proj.b, &self.fc2.b) {
                        let x_pre = m::addmm(&shortcut_2d, &merged_2d, &self.attn.proj.w, 1.0, 1.0, s);
                        let (x_biased_2d, n2_2d) = super::kernels::bias_add_ln_2out(
                            &x_pre,
                            proj_b,
                            &self.norm2.w,
                            &self.norm2.b,
                            fc2_b,
                            s,
                        );
                        let out_2d =
                            self.mlp_add_residual_2d(&x_biased_2d, &n2_2d, total_rows, true, s);
                        return m::reshape(&out_2d, &[b, h, w, c], s);
                    }
                }

                let proj_out = self.attn.proj.forward(&merged_2d, s);
                let x_2d = m::add(&shortcut_2d, &proj_out, s);
                let n2_2d = self.norm2.forward(&x_2d, s);
                let out_2d = self.mlp_add_residual_2d(&x_2d, &n2_2d, total_rows, false, s);
                return m::reshape(&out_2d, &[b, h, w, c], s);
            }
        }

        let xn = self.norm1.forward(x, s);
        let mut xn = ops::pad_hw(&xn, hp - h, wp - w, s);
        if self.shift > 0 {
            xn = ops::roll_shift(&xn, self.shift, s);
        }
        let win = ops::window_partition(&xn, ws, s);
        let full_mk = mask.and_then(|m| m.full.as_ref());
        let y = self.attn.forward(&win, full_mk, None, chunk, s);
        let y = ops::window_reverse(&y, ws, nh, nw, c, s);
        let y = if self.shift > 0 {
            ops::roll_unshift(&y, self.shift, s)
        } else {
            y
        };
        let y = m::slice(&y, &[0, 0, 0, 0], &[b, h, w, c], &[1, 1, 1, 1], s);
        let x = m::add(&shortcut, &y, s);

        let total_rows = b * h * w;
        let n2 = self.norm2.forward(&x, s);
        let n2_2d = m::reshape(&n2, &[total_rows, c], s);
        let x_2d = m::reshape(&x, &[total_rows, c], s);
        let out_2d = self.mlp_add_residual_2d(&x_2d, &n2_2d, total_rows, false, s);
        let out = m::reshape(&out_2d, &[b, h, w, c], s);
        if let Some(name) = &self.dump_name {
            dump(name, &out, s);
        }
        out
    }
}

pub struct Stage {
    pub blocks: Vec<SwinBlock>,
    pub downsample: Option<PatchMerging>,
    pub window: i32,
    pub dtype: m::DType,
    pub index: usize,
    pub active_blocks: Cell<Option<usize>>,
}

fn build_shift_mask_entry(
    hp: i32,
    wp: i32,
    ws: i32,
    shift: i32,
    dtype: m::DType,
    need_full: bool,
    s: &Stream,
) -> ShiftMaskEntry {
    let (nh, nw) = (hp / ws, wp / ws);
    let border = if nh >= 2 && nw >= 2 {
        let n_int = (nh - 1) * (nw - 1);
        let brd = super::weights::border_shift_attn_mask(hp, wp, ws, shift, dtype, s);
        Some((brd, n_int))
    } else {
        None
    };
    let full = if need_full || border.is_none() {
        Some(super::weights::shift_attn_mask(hp, wp, ws, shift, dtype, s))
    } else {
        None
    };
    ShiftMaskEntry { full, border }
}

/// Empirically cross-validated Stage-2 block drop priority (least impactful to
/// most critical across portrait & dynamic-matting checkpoints).  Preserves
/// early feature extraction (`0..4`), the pivotal mid-stage `P5 (10,11)` pair,
/// and late transition blocks (`14,15`) instead of naively truncating `[limit..18]`.
const STAGE2_DROP_ORDER: [usize; 18] = [
    4, 13, 16, 17, 12, 5, 8, 9, 15, 14, 3, 2, 11, 10, 7, 6, 1, 0,
];

impl Stage {
    /// Returns `(block_out, downsample_out)`.
    pub fn forward(
        &self,
        x: &Array,
        masks: &mut HashMap<(i32, i32, i32, i32), ShiftMaskEntry>,
        chunk: i32,
        default_limit: Option<usize>,
        s: &Stream,
    ) -> (Array, Option<Array>) {
        let sh = x.shape();
        let (h, w) = (sh[1], sh[2]);
        let ws = self.window;
        let shift = ws / 2;
        let hp = ((h + ws - 1) / ws) * ws;
        let wp = ((w + ws - 1) / ws) * ws;

        let total = self.blocks.len();
        let limit = self
            .active_blocks
            .get()
            .or(default_limit)
            .unwrap_or(total)
            .clamp(1, total);

        let mut drop_mask = [false; 32];
        let res_scale = if self.index == 2 && total == 18 && limit < 18 {
            for &bi in STAGE2_DROP_ORDER.iter().take(18 - limit) {
                drop_mask[bi] = true;
            }
            if limit >= 16 {
                1.0f32
            } else {
                1.0 + 0.03 * (16 - limit) as f32
            }
        } else {
            for flag in drop_mask.iter_mut().take(total).skip(limit) {
                *flag = true;
            }
            1.0f32
        };

        let mut cur = x.clone();
        let b = sh[0];
        let (nh, nw) = (hp / ws, wp / ws);
        let total_win = b * nh * nw;
        let need_full = (chunk > 0 && chunk < total_win)
            || b != 1
            || ops::dump_enabled()
            || !super::kernels::swin_win_enabled(s)
            || nh < 2
            || nw < 2;
        for (bi, blk) in self.blocks.iter().enumerate() {
            if bi < 32 && drop_mask[bi] {
                continue;
            }
            let mask = if blk.shift > 0 {
                let key = (hp, wp, ws, shift);
                let entry = masks
                    .entry(key)
                    .or_insert_with(|| build_shift_mask_entry(hp, wp, ws, shift, self.dtype, need_full, s));
                if need_full && entry.full.is_none() {
                    entry.full = Some(super::weights::shift_attn_mask(hp, wp, ws, shift, self.dtype, s));
                }
                Some(entry.clone())
            } else {
                None
            };
            if (res_scale - 1.0).abs() > 1e-5 {
                let next = blk.forward(&cur, mask.as_ref(), chunk, s);
                let delta = m::sub(&next, &cur, s);
                cur = m::add(&cur, &m::mul_scalar(&delta, res_scale, s), s);
            } else {
                cur = blk.forward(&cur, mask.as_ref(), chunk, s);
            }
        }
        match &self.downsample {
            Some(ds) => {
                let down = ds.forward(&cur, s);
                (cur, Some(down))
            }
            None => (cur, None),
        }
    }
}

pub struct Swin {
    pub dtype: m::DType,
    /// `(patch_size^2*in_ch, embed_dim)` view used for the matmul formulation.
    pub patch_embed_mat: Array,
    pub patch_embed_b: Option<Array>,
    pub patch_size: i32,
    pub patch_norm: LayerNorm,
    pub stages: Vec<Stage>,
    pub out_norms: Vec<LayerNorm>,
    pub cfg: SwinConfig,
    pub masks: RefCell<HashMap<(i32, i32, i32, i32), ShiftMaskEntry>>,
    pub chunk: Cell<i32>,
}

impl Swin {
    pub fn load(
        st: &crate::safetensors::SafeTensors,
        s: &Stream,
        dtype: m::DType,
        q8: bool,
    ) -> Self {
        let cfg = SwinConfig::detect(st);
        let l = Loader::new(st, dtype, s);
        let mk_linear = |name: &str, use_q8: bool| -> Linear {
            l.linear_opt_q8(name, use_q8, s)
        };
        let pe_shape = st
            .shape("bb.patch_embed.proj.weight")
            .expect("missing bb.patch_embed.proj.weight");
        let (o, i, kh, kw) = (
            pe_shape[0] as i32,
            pe_shape[1] as i32,
            pe_shape[2] as i32,
            pe_shape[3] as i32,
        );
        assert_eq!(kh, kw, "patch embed must be square");
        let patch_size = kh;
        let patch_embed_mat = {
            // Read the original (O, I, kh, kw) layout: the matmul operand is
            // (I*kh*kw, O) with k = ((c*kh) + kh_i)*kw + kw_i, matching
            // `space_to_depth`'s channel order.
            let host = st.to_f32("bb.patch_embed.proj.weight");
            let mut t = vec![0f32; (kh * kw * i * o) as usize];
            for oc in 0..o as usize {
                for c in 0..i as usize {
                    for ky in 0..kh as usize {
                        for kx in 0..kw as usize {
                            let k = ((c * kh as usize) + ky) * kw as usize + kx;
                            t[k * o as usize + oc] =
                                host[((oc * i as usize + c) * kh as usize + ky) * kw as usize + kx];
                        }
                    }
                }
            }
            l.mk(&t, &[kh * kw * i, o])
        };
        let patch_embed_b = if st.has("bb.patch_embed.proj.bias") {
            Some(l.mk(&st.to_f32("bb.patch_embed.proj.bias"), &[o]))
        } else {
            None
        };
        let (pw, pb) = l.norm("bb.patch_embed.norm");
        let mut stages = Vec::new();
        for stage in 0..cfg.depths.len() {
            let mut blocks = Vec::new();
            let stage_q8 = q8 && stage >= 2;
            for bi in 0..cfg.depths[stage] {
                let p = format!("bb.layers.{stage}.blocks.{bi}");
                let (n1w, n1b) = l.norm(&format!("{p}.norm1"));
                let qkv = mk_linear(&format!("{p}.attn.qkv.weight"), stage_q8);
                let proj = mk_linear(&format!("{p}.attn.proj.weight"), stage_q8);
                let (n2w, n2b) = l.norm(&format!("{p}.norm2"));
                let fc1 = mk_linear(&format!("{p}.mlp.fc1.weight"), stage_q8);
                let fc2 = mk_linear(&format!("{p}.mlp.fc2.weight"), stage_q8);
                let heads = cfg.num_heads[stage];
                let dim = n1w.shape()[0];
                blocks.push(SwinBlock {
                    norm1: LayerNorm { w: n1w, b: n1b, eps: ops::LN_EPS },
                    attn: WindowAttention {
                        qkv,
                        proj,
                        rel_bias: l.rel_pos_bias(&format!("{p}.attn"), heads),
                        heads,
                        head_dim: dim / heads,
                        scale: find_scale(st, &p, dim, heads),
                        dump_name: if stage == 0 && bi == 1 {
                            Some(format!("{p}.attn"))
                        } else {
                            None
                        },
                    },
                    norm2: LayerNorm { w: n2w, b: n2b, eps: ops::LN_EPS },
                    fc1,
                    fc2,
                    shift: if bi % 2 == 0 { 0 } else { cfg.window / 2 },
                    window: cfg.window,
                    dump_name: if stage == 0 {
                        Some(format!("bb.layers.{stage}.blocks.{bi}"))
                    } else {
                        None
                    },
                });
            }
            let downsample = if stage < cfg.depths.len() - 1 {
                Some(PatchMerging::load(
                    &l,
                    &format!("bb.layers.{stage}.downsample"),
                    q8 && stage >= 1,
                    s,
                ))
            } else {
                None
            };
            stages.push(Stage {
                blocks,
                downsample,
                window: cfg.window,
                dtype,
                index: stage,
                active_blocks: Cell::new(None),
            });
        }
        let out_norms = cfg
            .out_indices
            .iter()
            .map(|&i| {
                let (w, b) = l.norm(&format!("bb.norm{i}"));
                LayerNorm { w, b, eps: ops::LN_EPS }
            })
            .collect();
        Self {
            dtype,
            patch_embed_mat,
            patch_size,
            patch_embed_b,
            patch_norm: LayerNorm { w: pw, b: pb, eps: ops::LN_EPS },
            stages,
            out_norms,
            cfg,
            masks: RefCell::new(HashMap::new()),
            chunk: Cell::new(0),
        }
    }

    /// Pre-populate and evaluate shifted-window attention masks for input `(h, w)`
    /// outside any `mlx_compile` trace, so `forward` only reads cached masks.
    pub fn ensure_masks(&self, h: i32, w: i32, s: &Stream) {
        self.ensure_masks_up_to(h, w, self.stages.len(), s);
    }

    pub fn ensure_masks_up_to(&self, h: i32, w: i32, max_stages: usize, s: &Stream) {
        let ps = self.patch_size;
        let mut ch = (h + ps - 1) / ps;
        let mut cw = (w + ps - 1) / ps;
        let mut masks = self.masks.borrow_mut();
        if masks.len() > 16 {
            masks.clear();
        }
        let chunk = self.chunk.get();
        let force_full = ops::dump_enabled() || !super::kernels::swin_win_enabled(s);
        for stage in self.stages.iter().take(max_stages) {
            let ws = stage.window;
            let shift = ws / 2;
            let hp = ((ch + ws - 1) / ws) * ws;
            let wp = ((cw + ws - 1) / ws) * ws;
            let (nh, nw) = (hp / ws, wp / ws);
            let need_full = force_full || (chunk > 0 && chunk < nh * nw) || nh < 2 || nw < 2;
            let has_shift = stage.blocks.iter().any(|b| b.shift > 0);
            if has_shift {
                let key = (hp, wp, ws, shift);
                let entry = masks
                    .entry(key)
                    .or_insert_with(|| build_shift_mask_entry(hp, wp, ws, shift, self.dtype, need_full, s));
                if need_full && entry.full.is_none() {
                    entry.full = Some(super::weights::shift_attn_mask(hp, wp, ws, shift, self.dtype, s));
                }
            }
            if stage.downsample.is_some() {
                ch = (ch + 1) / 2;
                cw = (cw + 1) / 2;
            }
        }
    }

    fn run_patch_embed(&self, x: &Array, s: &Stream) -> Array {
        let sh = x.shape();
        let (b, h, w, _) = (sh[0], sh[1], sh[2], sh[3]);
        let ps = self.patch_size;
        let pb = (ps - h % ps) % ps;
        let pr = (ps - w % ps) % ps;
        let xp = ops::pad_hw(x, pb, pr, s);
        let (hp, wp) = (h + pb, w + pr);
        let (ph, pw) = (hp / ps, wp / ps);
        let patches = ops::space_to_depth(&xp, ps, s);
        let flat = m::reshape(&patches, &[b * ph * pw, ps * ps * 3], s);
        let y = match &self.patch_embed_b {
            Some(bias) => m::addmm(bias, &flat, &self.patch_embed_mat, 1.0, 1.0, s),
            None => m::matmul(&flat, &self.patch_embed_mat, s),
        };
        let c = self.patch_embed_mat.shape()[1];
        m::reshape(&y, &[b, ph, pw, c], s)
    }

    /// NHWC input -> four NHWC feature maps with `embed_dim * 2^i` channels.
    pub fn forward(&self, x: &Array, s: &Stream) -> Vec<Array> {
        self.forward_with_stage2_default(x, None, s)
    }

    pub fn forward_with_stage2_default(
        &self,
        x: &Array,
        stage2_default_limit: Option<usize>,
        s: &Stream,
    ) -> Vec<Array> {
        let mut cur = self.run_patch_embed(x, s);
        dump("bb.patch_embed.out", &cur, s);
        cur = self.patch_norm.forward(&cur, s);
        let mut outs = Vec::new();
        for (i, stage) in self.stages.iter().enumerate() {
            let def_lim = if i == 2 { stage2_default_limit } else { None };
            let (out, down) = {
                let mut masks = self.masks.borrow_mut();
                stage.forward(&cur, &mut masks, self.chunk.get(), def_lim, s)
            };
            if self.cfg.out_indices.contains(&i) {
                let sh = out.shape();
                let feats = self.out_norms[i].forward(&out, s);
                dump(&format!("bb.stage{i}"), &feats, s);
                debug_assert_eq!(sh.len(), 4);
                outs.push(feats);
            }
            cur = down.unwrap_or(out);
        }
        outs
    }

    /// NHWC input -> shallow feature maps `(Stage 0, Stage 1)`.
    /// Skips Stage 2 (18 blocks) and Stage 3 (2 blocks) for temporal feature caching
    /// and hybrid half-scale shallow context extraction.
    pub fn forward_shallow(&self, x: &Array, s: &Stream) -> (Array, Array) {
        let mut cur = self.run_patch_embed(x, s);
        cur = self.patch_norm.forward(&cur, s);

        let (out0, down0) = {
            let mut masks = self.masks.borrow_mut();
            self.stages[0].forward(&cur, &mut masks, self.chunk.get(), None, s)
        };
        let feat0 = self.out_norms[0].forward(&out0, s);

        let (out1, _) = {
            let mut masks = self.masks.borrow_mut();
            self.stages[1].forward(&down0.unwrap(), &mut masks, self.chunk.get(), None, s)
        };
        let feat1 = self.out_norms[1].forward(&out1, s);

        (feat0, feat1)
    }

    /// Current block count limit on a stage, if `stage` is valid.
    pub fn stage_blocks(&self, stage: usize) -> Option<Option<usize>> {
        self.stages.get(stage).map(|st| st.active_blocks.get())
    }

    /// Set an optional limit on how many blocks to run in a given stage (e.g. for block pruning).
    pub fn set_stage_blocks(&self, stage: usize, n: Option<usize>) {
        if let Some(st) = self.stages.get(stage) {
            let total = st.blocks.len();
            if let Some(count) = n {
                assert!(
                    (1..=total).contains(&count),
                    "invalid block count {count} for stage {stage} with {total} blocks (must be 1..={total})"
                );
            }
            st.active_blocks.set(n);
        }
    }
}

/// Swin's qk scale is `head_dim ** -0.5` unless overridden in the checkpoint;
/// this checkpoint does not store a custom scale, so mirror the constructor.
fn find_scale(_st: &crate::safetensors::SafeTensors, _p: &str, dim: i32, heads: i32) -> f32 {
    let head_dim = dim / heads;
    (head_dim as f32).powf(-0.5)
}

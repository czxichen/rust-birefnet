//! BiRefNet decoder: ASPPDeformable, BasicDecBlk, lateral blocks and the
//! full top-down decoder with gradient-derived attention (GDT).

use crate::mlx::{self as m, Array, Stream};
use crate::model::deform::DeformConv;
use crate::model::ops::{dump, resize_bilinear_ac, Conv2d, Linear};

use super::weights::Loader;

pub struct AsppDeformable {
    pub aspp1: DeformConv,
    pub aspp_deforms: Vec<DeformConv>,
    /// Combined `(Cin, 6)` weight + `(6,)` bias when both `aspp1` and
    /// `aspp_deforms[0]` are `1x1` deformable convs sharing the same input `x`.
    pub dual_k1_om: Option<(Array, Array)>,
    pub gap_conv: Linear,
    /// Pre-split `(planes, cout)` slices of `conv1.weight` (one per deform
    /// branch plus the final slice for `global_avg_pool`), allowing sequential
    /// `addmm` accumulation without materialising the 5-way `concatenate`
    /// (`167.8 MB` at 256x256) or broadcasting the 1x1 GAP branch before GEMM.
    pub conv1_splits: Vec<Array>,
    pub conv1_b: Option<Array>,
    pub planes: i32,
    pub cout: i32,
}

impl AsppDeformable {
    pub fn load(l: &Loader, prefix: &str, s: &Stream) -> Self {
        let aspp1 = DeformConv::load(l, &format!("{prefix}.aspp1.atrous_conv"), Some(&format!("{prefix}.aspp1.bn")), 0);
        let mut aspp_deforms = Vec::new();
        let mut i = 0;
        while l.st.has(&format!(
            "{prefix}.aspp_deforms.{i}.atrous_conv.regular_conv.weight"
        )) {
            let shape = l
                .st
                .shape(&format!("{prefix}.aspp_deforms.{i}.atrous_conv.regular_conv.weight"))
                .unwrap();
            let k = shape[2] as i32;
            aspp_deforms.push(DeformConv::load(
                l,
                &format!("{prefix}.aspp_deforms.{i}.atrous_conv"),
                Some(&format!("{prefix}.aspp_deforms.{i}.bn")),
                k / 2,
            ));
            i += 1;
        }
        let dual_k1_om = match (
            &aspp1.om_linear_w,
            aspp_deforms.first().and_then(|d| d.om_linear_w.as_ref()),
        ) {
            (Some(w0), Some(w1)) => {
                let w_cat = m::contiguous(&m::concatenate(&[w0, w1], 1, s), s);
                let b_cat = m::contiguous(&m::concatenate(&[&aspp1.om_b, &aspp_deforms[0].om_b], 0, s), s);
                w_cat.eval();
                b_cat.eval();
                Some((w_cat, b_cat))
            }
            _ => None,
        };
        let gap_conv = l.conv1x1_as_linear(&format!("{prefix}.global_avg_pool.1.weight"), Some(&format!("{prefix}.global_avg_pool.2")));
        let conv1 = l.conv1x1_as_linear(&format!("{prefix}.conv1.weight"), Some(&format!("{prefix}.bn1")));
        let planes = gap_conv.w.shape()[1]; // ASPP branch width (conv1 inputs / 5)
        let cout = conv1.w.shape()[1];
        let n_branches = 2 + aspp_deforms.len();
        assert_eq!(conv1.w.shape()[0], (n_branches as i32) * planes);
        let mut conv1_splits = Vec::with_capacity(n_branches);
        for bi in 0..n_branches {
            let c0 = (bi as i32) * planes;
            let c1 = c0 + planes;
            let sl = m::contiguous(&m::slice_axis(&conv1.w, 0, c0, c1, s), s);
            sl.eval();
            conv1_splits.push(sl);
        }
        Self {
            aspp1,
            aspp_deforms,
            dual_k1_om,
            gap_conv,
            conv1_splits,
            conv1_b: conv1.b,
            planes,
            cout,
        }
    }

    pub fn forward(&self, x: &Array, s: &Stream) -> Array {
        let sh = x.shape();
        let (b, h, w, cin) = (sh[0], sh[1], sh[2], sh[3]);
        let hw = h * w;

        // Global average pool is 1x1, so projecting `g` at 1x1 BEFORE spatial
        // broadcast is algebraically identical to `broadcast(g) @ W_gap` while
        // saving H*W-fold redundant GEMM FLOPs and 1/5th of the concat buffer.
        let pooled = m::mean_axis(&m::mean_axis(x, 1, true, s), 2, true, s);
        let g = m::relu(&self.gap_conv.forward(&pooled, s), s);
        let g_2d = m::reshape(&g, &[b, self.planes], s);
        let w_gap = self.conv1_splits.last().unwrap();
        let g_proj = match &self.conv1_b {
            Some(bias) => m::addmm(bias, &g_2d, w_gap, 1.0, 1.0, s),
            None => m::matmul(&g_2d, w_gap, s),
        };

        let (om0, mut om_d0) = if let Some((dw, db)) = &self.dual_k1_om {
            let x2d = m::reshape(x, &[b * hw, cin], s);
            let om_both = m::reshape(&m::addmm(db, &x2d, dw, 1.0, 1.0, s), &[b, h, w, 6], s);
            (
                Some(m::slice_axis(&om_both, 3, 0, 3, s)),
                Some(m::slice_axis(&om_both, 3, 3, 6, s)),
            )
        } else {
            (None, None)
        };

        if b == 1 {
            let p0 = self.aspp1.forward_with_om_relu(x, om0, true, s);
            let p0_2d = m::reshape(&p0, &[hw, self.planes], s);
            let mut acc = m::addmm(&g_proj, &p0_2d, &self.conv1_splits[0], 1.0, 1.0, s);
            drop(p0_2d);
            drop(p0);
            for (i, d) in self.aspp_deforms.iter().enumerate() {
                let pre = if i == 0 { om_d0.take() } else { None };
                let pi = d.forward_with_om_relu(x, pre, true, s);
                let pi_2d = m::reshape(&pi, &[hw, self.planes], s);
                acc = m::addmm(&acc, &pi_2d, &self.conv1_splits[i + 1], 1.0, 1.0, s);
            }
            let y = m::reshape(&acc, &[1, h, w, self.cout], s);
            m::relu(&y, s)
        } else {
            let mut acc = m::reshape(&g_proj, &[b, 1, self.cout], s);
            let p0 = self.aspp1.forward_with_om_relu(x, om0, true, s);
            let p0_3d = m::reshape(&p0, &[b, hw, self.planes], s);
            acc = m::add(&acc, &m::matmul(&p0_3d, &self.conv1_splits[0], s), s);
            drop(p0_3d);
            drop(p0);
            for (i, d) in self.aspp_deforms.iter().enumerate() {
                let pre = if i == 0 { om_d0.take() } else { None };
                let pi = d.forward_with_om_relu(x, pre, true, s);
                let pi_3d = m::reshape(&pi, &[b, hw, self.planes], s);
                acc = m::add(&acc, &m::matmul(&pi_3d, &self.conv1_splits[i + 1], s), s);
            }
            let y = m::reshape(&acc, &[b, h, w, self.cout], s);
            m::relu(&y, s)
        }
    }
}

pub struct BasicDecBlk {
    pub conv_in: Conv2d,
    /// Optional split of `conv_in` into `(main_conv, ipt_conv)` so decoder
    /// stages never allocate `concatenate([main, ipt])` (`62.9 MB` at 256x256)
    /// and can drop `main` before computing `ipt`.
    pub conv_in_split: Option<(Conv2d, Conv2d)>,
    pub aspp: AsppDeformable,
    pub conv_out: Conv2d,
    pub name: Option<String>,
}

impl BasicDecBlk {
    pub fn load(l: &Loader, prefix: &str, name: Option<&str>, s: &Stream) -> Self {
        Self::load_with_ipt_split(l, prefix, name, None, s)
    }

    pub fn load_with_ipt_split(
        l: &Loader,
        prefix: &str,
        name: Option<&str>,
        ipt_channels: Option<i32>,
        s: &Stream,
    ) -> Self {
        let cin = l.conv(&format!("{prefix}.conv_in.weight"), Some(&format!("{prefix}.bn_in")));
        let cout = l.conv(&format!("{prefix}.conv_out.weight"), Some(&format!("{prefix}.bn_out")));
        let conv_in_split = ipt_channels.map(|c_ipt| {
            let total_in = cin.w.shape()[3];
            assert!(total_in > c_ipt, "{prefix}.conv_in channels {total_in} <= ipt {c_ipt}");
            let c_main = total_in - c_ipt;
            let w_main = m::contiguous(&m::slice_axis(&cin.w, 3, 0, c_main, s), s);
            let w_ipt = m::contiguous(&m::slice_axis(&cin.w, 3, c_main, total_in, s), s);
            w_main.eval();
            w_ipt.eval();
            (
                Conv2d { w: w_main, b: cin.b.clone(), stride: 1, padding: 1, dilation: 1 },
                Conv2d { w: w_ipt, b: None, stride: 1, padding: 1, dilation: 1 },
            )
        });
        let conv_in = if conv_in_split.is_some() {
            // Keep an empty placeholder when split weights are used so we do not
            // duplicate `conv_in` weights in GPU memory.
            Conv2d { w: Array::empty(), b: None, stride: 1, padding: 1, dilation: 1 }
        } else {
            Conv2d { w: cin.w, b: cin.b, stride: 1, padding: 1, dilation: 1 }
        };
        Self {
            conv_in,
            conv_in_split,
            aspp: AsppDeformable::load(l, &format!("{prefix}.dec_att"), s),
            conv_out: Conv2d { w: cout.w, b: cout.b, stride: 1, padding: 1, dilation: 1 },
            name: name.map(|v| v.to_string()),
        }
    }

    pub fn forward(&self, x: &Array, s: &Stream) -> Array {
        if let Some(n) = &self.name {
            dump(&format!("dec.{n}.in"), x, s);
        }
        let y = if let Some((c_main, c_ipt)) = &self.conv_in_split {
            let split_c = c_main.w.shape()[3];
            let total_c = x.shape()[3];
            let xm = m::slice_axis(x, 3, 0, split_c, s);
            let xi = m::slice_axis(x, 3, split_c, total_c, s);
            m::add(&c_main.forward(&xm, s), &c_ipt.forward(&xi, s), s)
        } else {
            self.conv_in.forward(x, s)
        };
        self.finish_after_conv_in(&y, s)
    }

    /// Memory-saving decoder stage entry: projects `main` to 64 channels first
    /// so `main` can be freed before `build_ipt` allocates the patch features,
    /// avoiding the full `(C_main + C_ipt)` concatenation buffer.
    pub fn forward_split(
        &self,
        main: Array,
        build_ipt: impl FnOnce() -> Array,
        s: &Stream,
    ) -> Array {
        if crate::model::ops::dump_enabled() {
            let ipt = build_ipt();
            let cat = m::concatenate(&[&main, &ipt], 3, s);
            return self.forward(&cat, s);
        }
        let (c_main, c_ipt) = self
            .conv_in_split
            .as_ref()
            .expect("forward_split requires conv_in_split");
        let y_main = c_main.forward(&main, s);
        drop(main);
        let ipt = build_ipt();
        let y_ipt = c_ipt.forward(&ipt, s);
        drop(ipt);
        let y = m::add(&y_main, &y_ipt, s);
        self.finish_after_conv_in(&y, s)
    }

    fn finish_after_conv_in(&self, conv_in_out: &Array, s: &Stream) -> Array {
        let y = m::relu(conv_in_out, s);
        if let Some(n) = &self.name {
            dump(&format!("dec.{n}.dec_att.in"), &y, s);
        }
        let y = self.aspp.forward(&y, s);
        if let Some(n) = &self.name {
            dump(&format!("dec.{n}.dec_att.out"), &y, s);
        }
        let y = self.conv_out.forward(&y, s);
        if let Some(n) = &self.name {
            dump(&format!("dec.{n}.out"), &y, s);
        }
        y
    }
}

pub struct SimpleConvs {
    pub conv1: Conv2d,
    pub conv_out: Conv2d,
}

impl SimpleConvs {
    pub fn load(l: &Loader, prefix: &str) -> Self {
        let a = l.conv(&format!("{prefix}.conv1.weight"), None);
        let b = l.conv(&format!("{prefix}.conv_out.weight"), None);
        Self {
            conv1: Conv2d { w: a.w, b: a.b, stride: 1, padding: 1, dilation: 1 },
            conv_out: Conv2d { w: b.w, b: b.b, stride: 1, padding: 1, dilation: 1 },
        }
    }
    pub fn forward(&self, x: &Array, s: &Stream) -> Array {
        self.conv_out.forward(&self.conv1.forward(x, s), s)
    }
}

/// `gdt_convs_*`: Conv3x3 -> BN -> ReLU, followed by a 1x1 attention conv.
pub struct Gdt {
    pub conv: Conv2d,
    pub attn: Linear,
    pub name: String,
}

impl Gdt {
    pub fn load(l: &Loader, idx: u32) -> Self {
        let p = format!("decoder.gdt_convs_{idx}");
        let pa = format!("decoder.gdt_convs_attn_{idx}");
        let c = l.conv(&format!("{p}.0.weight"), Some(&format!("{p}.1")));
        let attn = l.conv1x1_as_linear(&format!("{pa}.0.weight"), None);
        Self {
            conv: Conv2d { w: c.w, b: c.b, stride: 1, padding: 1, dilation: 1 },
            attn,
            name: idx.to_string(),
        }
    }

    /// Returns the multiplicative attention map, `(B,H,W,1)` in `[0,1]`.
    pub fn attn(&self, x: &Array, s: &Stream) -> Array {
        let g = m::relu(&self.conv.forward(x, s), s);
        let logit = self.attn.forward(&g, s);
        dump(&format!("dec.gdt_attn{}.logit", self.name), &logit, s);
        m::sigmoid(&logit, s)
    }
}

pub struct Decoder {
    /// Row bands used by the full-resolution tail (1 = no tiling).
    pub tail_bands: i32,
    pub ipt_blk1: Option<SimpleConvs>,
    pub ipt_blk2: SimpleConvs,
    pub ipt_blk3: SimpleConvs,
    pub ipt_blk4: SimpleConvs,
    pub ipt_blk5: SimpleConvs,
    pub block1: BasicDecBlk,
    pub block2: BasicDecBlk,
    pub block3: BasicDecBlk,
    pub block4: BasicDecBlk,
    pub conv_out1: Option<Linear>,
    pub lateral2: Linear,
    pub lateral3: Linear,
    pub lateral4: Linear,
    /// Half-input folded `lateral4` (`W_top + W_bot`) used when `fast` mode
    /// passes an un-duplicated single-scale `x3`, halving GEMM FLOPs and skipping
    /// the `concatenate([f2, f2])` allocation.
    pub lateral4_fast: Linear,
    pub gdt2: Gdt,
    pub gdt3: Gdt,
    pub gdt4: Gdt,
    /// Pre-collapsed tail weights: `tail_w_up` `(C_up, 1)` in model dtype,
    /// `tail_reg_w` `(9, 5, 5, 3)` f32, `tail_reg_b` `(9,)` f32.
    pub tail_w_up: Array,
    pub tail_reg_w: Array,
    pub tail_reg_b: Array,
}

fn collapse_tail(l: &Loader) -> (Array, Array, Array) {
    let w1_sh = l.st.shape("decoder.ipt_blk1.conv1.weight").unwrap();
    let w2_sh = l.st.shape("decoder.ipt_blk1.conv_out.weight").unwrap();
    let w3_sh = l.st.shape("decoder.conv_out1.0.weight").unwrap();
    let (m_mid, c_in) = (w1_sh[0], w1_sh[1]);
    let k_out = w2_sh[0];
    let c_total = w3_sh[1];
    assert_eq!(c_in, 3);
    assert!(c_total > k_out);
    let c_up = c_total - k_out;

    let w1 = l.st.to_f32("decoder.ipt_blk1.conv1.weight");
    let b1 = if l.st.has("decoder.ipt_blk1.conv1.bias") {
        l.st.to_f32("decoder.ipt_blk1.conv1.bias")
    } else {
        vec![0.0; m_mid]
    };
    let w2 = l.st.to_f32("decoder.ipt_blk1.conv_out.weight");
    let b2 = if l.st.has("decoder.ipt_blk1.conv_out.bias") {
        l.st.to_f32("decoder.ipt_blk1.conv_out.bias")
    } else {
        vec![0.0; k_out]
    };
    let w3 = l.st.to_f32("decoder.conv_out1.0.weight");
    let b3 = if l.st.has("decoder.conv_out1.0.bias") {
        l.st.to_f32("decoder.conv_out1.0.bias")[0] as f64
    } else {
        0.0
    };

    let tail_w_up = l.mk(&w3[..c_up], &[c_up as i32, 1]);
    let w3_ipt = &w3[c_up..c_total];

    let mut w2c = vec![0f64; 3 * 3 * m_mid];
    let mut b2c = b3;
    for k in 0..k_out {
        let wk = w3_ipt[k] as f64;
        b2c += wk * b2[k] as f64;
        for m in 0..m_mid {
            for ey in 0..3 {
                for ex in 0..3 {
                    w2c[(ey * 3 + ex) * m_mid + m] +=
                        wk * w2[((k * m_mid + m) * 3 + ey) * 3 + ex] as f64;
                }
            }
        }
    }

    let mut reg_w = vec![0f64; 9 * 5 * 5 * 3];
    let mut reg_b = vec![0f32; 9];
    for ry in 0..3 {
        for rx in 0..3 {
            let r = ry * 3 + rx;
            let mut rb = b2c;
            for ey in 0..3 {
                if (ry == 0 && ey == 0) || (ry == 2 && ey == 2) {
                    continue;
                }
                for ex in 0..3 {
                    if (rx == 0 && ex == 0) || (rx == 2 && ex == 2) {
                        continue;
                    }
                    for m in 0..m_mid {
                        let w2m = w2c[(ey * 3 + ex) * m_mid + m];
                        rb += w2m * b1[m] as f64;
                        for dy in 0..3 {
                            for dx in 0..3 {
                                let oy = ey + dy;
                                let ox = ex + dx;
                                for c in 0..3 {
                                    reg_w[((r * 5 + oy) * 5 + ox) * 3 + c] +=
                                        w2m * w1[((m * 3 + c) * 3 + dy) * 3 + dx] as f64;
                                }
                            }
                        }
                    }
                }
            }
            reg_b[r] = rb as f32;
        }
    }
    let reg_w_f32: Vec<f32> = reg_w.into_iter().map(|v| v as f32).collect();
    (
        tail_w_up,
        Array::from_f32(&reg_w_f32, &[9, 5, 5, 3]),
        Array::from_f32(&reg_b, &[9]),
    )
}

impl Decoder {
    pub fn load(l: &Loader, s: &Stream) -> Self {
        let lat = |name: &str| l.conv1x1_as_linear(&format!("decoder.{name}.conv.weight"), None);
        let (tail_w_up, tail_reg_w, tail_reg_b) = collapse_tail(l);
        let need_fallback_tail = !super::kernels::tail_enabled(s);
        let conv_out1 = need_fallback_tail
            .then(|| l.conv1x1_as_linear("decoder.conv_out1.0.weight", None));
        let ipt_blk1 = need_fallback_tail.then(|| SimpleConvs::load(l, "decoder.ipt_blk1"));
        let ipt_blk2 = SimpleConvs::load(l, "decoder.ipt_blk2");
        let ipt_blk3 = SimpleConvs::load(l, "decoder.ipt_blk3");
        let ipt_blk4 = SimpleConvs::load(l, "decoder.ipt_blk4");
        let ipt_blk5 = SimpleConvs::load(l, "decoder.ipt_blk5");
        let c_ipt2 = ipt_blk2.conv_out.w.shape()[0];
        let c_ipt3 = ipt_blk3.conv_out.w.shape()[0];
        let c_ipt4 = ipt_blk4.conv_out.w.shape()[0];
        let c_ipt5 = ipt_blk5.conv_out.w.shape()[0];
        let lateral4 = lat("lateral_block4");
        let l4_in = lateral4.w.shape()[0];
        let lateral4_fast = {
            let half_in = l4_in / 2;
            let w0 = m::slice_axis(&lateral4.w, 0, 0, half_in, s);
            let w1 = m::slice_axis(&lateral4.w, 0, half_in, l4_in, s);
            let wf = m::contiguous(&m::add(&w0, &w1, s), s);
            wf.eval();
            Linear { w: wf, b: lateral4.b.clone(), q: None }
        };
        Self {
            tail_bands: 4,
            ipt_blk1,
            ipt_blk2,
            ipt_blk3,
            ipt_blk4,
            ipt_blk5,
            block1: BasicDecBlk::load_with_ipt_split(l, "decoder.decoder_block1", Some("block1"), Some(c_ipt2), s),
            block2: BasicDecBlk::load_with_ipt_split(l, "decoder.decoder_block2", Some("block2"), Some(c_ipt3), s),
            block3: BasicDecBlk::load_with_ipt_split(l, "decoder.decoder_block3", Some("block3"), Some(c_ipt4), s),
            block4: BasicDecBlk::load_with_ipt_split(l, "decoder.decoder_block4", Some("block4"), Some(c_ipt5), s),
            conv_out1,
            lateral2: lat("lateral_block2"),
            lateral3: lat("lateral_block3"),
            lateral4,
            lateral4_fast,
            gdt2: Gdt::load(l, 2),
            gdt3: Gdt::load(l, 3),
            gdt4: Gdt::load(l, 4),
            tail_w_up,
            tail_reg_w,
            tail_reg_b,
        }
    }

    /// Upsample `p` to `(x.h, x.w)` and fuse `lateral(x) + upsample(p)` via
    /// pre-upsample bias addition + `addmm`, avoiding separate `(H, W, C)`
    /// lateral output buffers and full-res `add` kernels.
    fn add_lateral_upsampled(&self, p: &Array, x: &Array, lat: &Linear, s: &Stream) -> Array {
        let sh = x.shape();
        let (b, h, w, cin) = (sh[0], sh[1], sh[2], sh[3]);
        if lat.q.is_none() {
            // Bilinear weights sum to 1, so adding constant bias before upsample is exact.
            let p_biased = match &lat.b {
                Some(bias) => m::add(p, bias, s),
                None => p.clone(),
            };
            let p_up = resize_bilinear_ac(&p_biased, h, w, s);
            drop(p_biased);
            let cout = lat.w.shape()[1];
            let p_up_2d = m::reshape(&p_up, &[b * h * w, cout], s);
            let x_2d = m::reshape(x, &[b * h * w, cin], s);
            let out_2d = m::addmm(&p_up_2d, &x_2d, &lat.w, 1.0, 1.0, s);
            m::reshape(&out_2d, &[b, h, w, cout], s)
        } else {
            let p_up = resize_bilinear_ac(p, h, w, s);
            m::add(&p_up, &lat.forward(x, s), s)
        }
    }

    /// `features = [x1, x2, x3, x4]` (all NHWC) -> final logits `(B, H, W, 1)`.
    pub fn forward(&self, image: &Array, feats: &[Array], s: &Stream) -> Array {
        let (logits, _) = self.forward_extract_p3(image, feats, s);
        logits
    }

    /// Run the full decoder and also return the 64x64 `p3` feature map so
    /// streaming non-keyframes can skip `squeeze`, `block4`, and `block3`.
    pub fn forward_extract_p3(&self, image: &Array, feats: &[Array], s: &Stream) -> (Array, Array) {
        let h = image.shape()[1];
        let x1 = &feats[0];
        let x2 = &feats[1];
        let x3 = &feats[2];
        let x4 = &feats[3];

        // --- stage 4 ---
        let grid5 = h / x4.shape()[1]; // pixel-unshuffle grid so spatial == x4
        let p4 = self.block4.forward_split(
            x4.clone(),
            || {
                let patches5 = super::ops::pixel_unshuffle(image, grid5, s);
                dump("dec.patches5", &patches5, s);
                let ipt5 = self.ipt_blk5.forward(&patches5, s);
                dump("dec.ipt5", &ipt5, s);
                ipt5
            },
            s,
        );
        let a4 = self.gdt4.attn(&p4, s);
        let p4 = m::mul(&p4, &a4, s);
        dump("dec.p4", &p4, s);

        // --- stage 3 ---
        let lat4 = if x3.shape()[3] == self.lateral4_fast.w.shape()[0] {
            &self.lateral4_fast
        } else {
            &self.lateral4
        };
        let p3_in = self.add_lateral_upsampled(&p4, x3, lat4, s);
        drop(p4);
        let grid3 = h / x3.shape()[1]; // 1024/64 = 16
        let p3 = self.block3.forward_split(
            p3_in,
            || {
                let patches4 = super::ops::pixel_unshuffle(image, grid3, s);
                dump("dec.patches4", &patches4, s);
                let ipt4 = self.ipt_blk4.forward(&patches4, s);
                dump("dec.ipt4", &ipt4, s);
                ipt4
            },
            s,
        );
        let a3 = self.gdt3.attn(&p3, s);
        let p3 = m::mul(&p3, &a3, s);
        dump("dec.p3", &p3, s);

        let logits = self.forward_from_p3(image, x1, x2, &p3, s);
        (logits, p3)
    }

    /// Run only the high-resolution decoder stages (`block2` -> `block1` -> tail)
    /// starting from a temporally cached `p3` feature map.
    pub fn forward_from_p3(
        &self,
        image: &Array,
        x1: &Array,
        x2: &Array,
        p3: &Array,
        s: &Stream,
    ) -> Array {
        let (b, h, w, _) = {
            let sh = image.shape();
            (sh[0], sh[1], sh[2], sh[3])
        };

        // --- stage 2 ---
        let p2_in = self.add_lateral_upsampled(p3, x2, &self.lateral3, s);
        let grid2 = h / x2.shape()[1];
        let p2 = self.block2.forward_split(
            p2_in,
            || {
                let patches3 = super::ops::pixel_unshuffle(image, grid2, s);
                self.ipt_blk3.forward(&patches3, s)
            },
            s,
        );
        let a2 = self.gdt2.attn(&p2, s);
        let p2 = m::mul(&p2, &a2, s);
        dump("dec.p2", &p2, s);

        // --- stage 1 ---
        let p1_in = self.add_lateral_upsampled(&p2, x1, &self.lateral2, s);
        drop(p2);
        let grid1 = h / x1.shape()[1];
        let p1 = self.block1.forward_split(
            p1_in,
            || {
                let patches2 = super::ops::pixel_unshuffle(image, grid1, s);
                self.ipt_blk2.forward(&patches2, s)
            },
            s,
        );

        // --- full-resolution tail ---
        // Fast fused path: project p1 (256^2, C_up) -> 1 ch, then a single
        // Metal kernel combines 1-ch bilinear upsample with the exact 9-region
        // 5x5 collapse of ipt_blk1 + conv_out1 (37 ms -> 0.5 ms, -350 MB peak).
        let p1_sh = p1.shape();
        if super::kernels::tail_enabled(s)
            && super::kernels::dtype_ok_pub(p1.dtype())
            && h >= 3
            && w >= 3
            && p1_sh[3] == self.tail_w_up.shape()[0]
        {
            let (p1h, p1w, p1c) = (p1_sh[1], p1_sh[2], p1_sh[3]);
            let p1_flat = m::reshape(&p1, &[b * p1h * p1w, p1c], s);
            let p1_1ch = m::astype(&m::matmul(&p1_flat, &self.tail_w_up, s), m::DType::F32, s);
            let p1_1ch = m::reshape(&p1_1ch, &[b, p1h, p1w, 1], s);
            return super::kernels::fused_tail_1ch(
                &p1_1ch,
                image,
                &self.tail_reg_w,
                &self.tail_reg_b,
                s,
            );
        }

        // Fallback (CPU stream or BIREFNET_NO_TAIL_KERNEL=1): tiled or full tail.
        let bands = if self.tail_bands <= 1 {
            1
        } else if super::kernels::enabled(s)
            && super::kernels::dtype_ok_pub(p1.dtype())
            && h >= 512
            && h % 4 == 0
            && w % 4 == 0
            && p1.shape()[3] % 8 == 0
            && h % self.tail_bands == 0
        {
            self.tail_bands
        } else {
            1
        };
        if bands > 1 {
            return self.tail_tiled(image, &p1, bands, s);
        }
        let p1 = resize_bilinear_ac(&p1, h, w, s);
        let ipt1 = self
            .ipt_blk1
            .as_ref()
            .expect("ipt_blk1 missing on fallback path")
            .forward(image, s);
        let p1 = m::concatenate(&[&p1, &ipt1], 3, s);
        let logits = self
            .conv_out1
            .as_ref()
            .expect("conv_out1 missing on fallback path")
            .forward(&p1, s);
        let _ = b;
        logits
    }

    /// Decoder tail in horizontal bands, accuracy-neutral.
    ///
    /// Only the two *shape-invariant* stages are tiled: the bilinear upsample
    /// (our kernel derives every output row from the global `align_corners`
    /// mapping, so a band equals the corresponding rows of the full result
    /// bit-for-bit) and the final 1x1 conv.  The stacked 3x3 patch conv stays
    /// on the full image because MLX's conv kernel picks a different tiling for
    /// a different row count, which perturbs the fp16 accumulation order.
    ///
    /// Peak live memory for the tail drops from ~930 MB to ~350 MB.
    fn tail_tiled(&self, image: &Array, p1: &Array, bands: i32, s: &Stream) -> Array {
        let sh = image.shape();
        let (b, h, w, _) = (sh[0], sh[1], sh[2], sh[3]);
        let bh = h / bands;
        // full-resolution patch features (identical to the un-tiled path)
        let ipt_full = self
            .ipt_blk1
            .as_ref()
            .expect("ipt_blk1 missing on fallback path")
            .forward(image, s);
        let conv_out1 = self
            .conv_out1
            .as_ref()
            .expect("conv_out1 missing on fallback path");
        let mut outs: Vec<Array> = Vec::with_capacity(bands as usize);
        for i in 0..bands {
            let r0 = i * bh;
            let up = super::kernels::resize_bilinear_ac_band(p1, h, w, r0, bh, s);
            let ipt = m::slice(
                &ipt_full,
                &[0, r0, 0, 0],
                &[b, r0 + bh, w, ipt_full.shape()[3]],
                &[1, 1, 1, 1],
                s,
            );
            let cat = m::concatenate(&[&up, &ipt], 3, s);
            outs.push(conv_out1.forward(&cat, s));
        }
        let refs: Vec<&Array> = outs.iter().collect();
        m::concatenate(&refs, 1, s)
    }
}


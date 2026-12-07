//! Section-level benchmark + accuracy check against the PyTorch reference.
//!
//! cargo run --release --example bench -- 1024 photo

use std::time::Instant;

use birefnet_mlx::mlx::{self, Array, DType};
use birefnet_mlx::model::{BiRefNet, ModelOptions};
use birefnet_mlx::util::npy;

fn nchw_to_nhwc(x: &[f32], c: usize, h: usize, w: usize) -> Vec<f32> {
    let mut out = vec![0f32; x.len()];
    for ci in 0..c {
        for y in 0..h {
            for xx in 0..w {
                out[(y * w + xx) * c + ci] = x[(ci * h + y) * w + xx];
            }
        }
    }
    out
}

fn main() {
    mlx::init_metal_tuning_env();
    let size: usize = std::env::args().nth(1).unwrap_or("1024".into()).parse().unwrap();
    let default_name = match size {
        128 => "rand128",
        256 => "rand256",
        512 => "rand512",
        _ => "photo",
    };
    let name = std::env::args().nth(2).unwrap_or_else(|| default_name.to_string());
    let dtype = if std::env::var("F32").is_ok() { DType::F32 } else { DType::F16 };
    let runs = 4;

    let path = format!("golden/input_{name}.npy");
    let (shape, input) = npy::read_f32(&path).unwrap_or_else(|e| {
        eprintln!("cannot read {path}: {e}\n(hint: golden inputs are named input_<case>.npy, e.g. input_rand128.npy)");
        std::process::exit(1);
    });
    if shape != vec![1, 3, size, size] {
        eprintln!(
            "golden/input_{name}.npy has shape {shape:?} but --size {size} was requested.\n\
             Use a matching case, e.g. `bench 128 rand128`, `bench 512 rand512`, `bench 1024 photo`."
        );
        std::process::exit(1);
    }
    let nhwc = nchw_to_nhwc(&input, 3, size, size);
    let img = match dtype {
        DType::F16 => Array::from_f16(
            &nhwc.iter().map(|&v| half::f16::from_f32(v)).collect::<Vec<_>>(),
            &[1, size as i32, size as i32, 3],
        ),
        _ => Array::from_f32(&nhwc, &[1, size as i32, size as i32, 3]),
    };

    let model = BiRefNet::load(
        "/Users/jerin/data/model/BiRefNet-portrait",
        &ModelOptions { dtype, attn_chunk: 64, tail_bands: 4, fast: false, ..Default::default() },
    )
    .unwrap();
    let s = &model.stream;

    // --- end-to-end warm timing ---
    let mut total = f64::MAX;
    let mut peak = 0usize;
    for _ in 0..runs {
        mlx::reset_peak_memory();
        let t = Instant::now();
        let out = model.forward(&img);
        out.eval();
        total = total.min(t.elapsed().as_secs_f64() * 1e3);
        peak = peak.max(mlx::peak_memory());
    }
    println!("end-to-end ({} runs, best) : {:8.1} ms", runs, total);
    println!("peak MLX memory            : {:8.1} MB", peak as f64 / 1e6);

    let half = birefnet_mlx::model::ops::resize_bilinear_ac(
        &img,
        (size / 2) as i32,
        (size / 2) as i32,
        s,
    );

    // --- section timing (barriers between stages) ---
    let mut best_bb = f64::MAX;
    let mut best_half = f64::MAX;
    for _ in 0..runs {
        let t = Instant::now();
        let v = model.bb.forward(&img, s);
        for a in &v {
            a.eval();
        }
        best_bb = best_bb.min(t.elapsed().as_secs_f64() * 1e3);

        let t = Instant::now();
        let v = model.bb.forward(&half, s);
        for a in &v {
            a.eval();
        }
        best_half = best_half.min(t.elapsed().as_secs_f64() * 1e3);
    }
    println!("  backbone (full 1024)       : {best_bb:8.1} ms");
    println!("  backbone (half 512)        : {best_half:8.1} ms");

    // Per-stage timing on full 1024
    {
        let ps = model.bb.patch_size;
        let b = 1;
        let (ph, pw) = (1024 / ps, 1024 / ps);
        let patches = birefnet_mlx::model::ops::space_to_depth(&img, ps, s);
        let flat = mlx::reshape(&patches, &[b, ph * pw, ps * ps * 3], s);
        let y = mlx::matmul(&flat, &model.bb.patch_embed_mat, s);
        let mut cur = mlx::reshape(&y, &[b, ph, pw, model.bb.patch_embed_mat.shape()[1]], s);
        if let Some(bias) = &model.bb.patch_embed_b {
            cur = mlx::add(&cur, bias, s);
        }
        cur = model.bb.patch_norm.forward(&cur, s);
        cur.eval();

        for (si, stage) in model.bb.stages.iter().enumerate() {
            let t = Instant::now();
            let mut masks = model.bb.masks.borrow_mut();
            let (out, down) = stage.forward(&cur, &mut masks, model.bb.chunk.get(), None, s);
            out.eval();
            if let Some(d) = &down {
                d.eval();
            }
            let ms = t.elapsed().as_secs_f64() * 1e3;
            println!("    stage {} ({} blocks, dim={}) : {:6.1} ms",
                si, stage.blocks.len(), cur.shape()[3], ms);
            cur = down.unwrap_or(out);
        }
    }

    let full_feats = model.bb.forward(&img, s);
    let half_feats = model.bb.forward(&half, s);
    let mut cat_feats = Vec::new();
    for (f, hf) in full_feats.iter().zip(half_feats.iter()) {
        let up =
            birefnet_mlx::model::ops::resize_bilinear_ac(hf, f.shape()[1], f.shape()[2], s);
        cat_feats.push(mlx::concatenate(&[f, &up], 3, s));
    }
    let x4 = &cat_feats[3];
    let (h4, w4) = (x4.shape()[1], x4.shape()[2]);
    let mut parts = Vec::new();
    for f in cat_feats.iter().take(3) {
        parts.push(birefnet_mlx::model::ops::resize_bilinear_ac(f, h4, w4, s));
    }
    parts.push(x4.clone());
    let refs: Vec<&Array> = parts.iter().collect();
    let x4c = mlx::concatenate(&refs, 3, s);
    let mut best_sq = f64::MAX;
    let mut x4s = model.squeeze.forward(&x4c, s);
    for _ in 0..runs {
        let t = Instant::now();
        x4s = model.squeeze.forward(&x4c, s);
        x4s.eval();
        best_sq = best_sq.min(t.elapsed().as_secs_f64() * 1e3);
    }
    println!("  squeeze module             : {best_sq:8.1} ms");
    let dec_in = vec![
        cat_feats[0].clone(),
        cat_feats[1].clone(),
        cat_feats[2].clone(),
        x4s,
    ];
    let mut best_dec = f64::MAX;
    let mut logits = model.decoder.forward(&img, &dec_in, s);
    for _ in 0..runs {
        let t = Instant::now();
        logits = model.decoder.forward(&img, &dec_in, s);
        logits.eval();
        best_dec = best_dec.min(t.elapsed().as_secs_f64() * 1e3);
    }
    println!("  decoder                    : {best_dec:8.1} ms");

    // --- accuracy vs reference ---
    let got = logits.to_f32_vec();
    let (_, ref_logits) = npy::read_f32(&format!("golden/logit_{name}.npy")).unwrap();
    let (max, mae, iou) = {
        let mut max = 0f64;
        let mut mae = 0f64;
        let mut inter = 0usize;
        let mut uni = 0usize;
        for (a, b) in got.iter().zip(ref_logits.iter()) {
            let pa = 1.0 / (1.0 + (-*a as f64).exp());
            let pb = 1.0 / (1.0 + (-*b as f64).exp());
            max = max.max((*a as f64 - *b as f64).abs());
            mae += (pa - pb).abs();
            let (fa, fb) = (pa > 0.5, pb > 0.5);
            inter += (fa && fb) as usize;
            uni += (fa || fb) as usize;
        }
        (max, mae / got.len() as f64, inter as f64 / uni.max(1) as f64)
    };
    println!("vs reference: logit max|d|={max:.3e}  mask MAE={mae:.3e}  IoU@0.5={iou:.6}");
}

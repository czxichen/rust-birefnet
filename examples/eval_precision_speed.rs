//! Quantitative Speed vs Accuracy evaluation against PyTorch Ground Truth.
//!
//! cargo run --release --example eval_precision_speed

use std::time::Instant;
use birefnet_mlx::mlx;
use birefnet_mlx::util::npy;
use birefnet_mlx::{Options, Segmenter};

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

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

struct EvalResult {
    mode: &'static str,
    res: &'static str,
    latency_ms: f64,
    fps: f64,
    peak_mem_mb: f64,
    iou_vs_pytorch: f64,
    mae_vs_pytorch: f64,
    iou_vs_standard: f64,
    pixel_flips_vs_standard: f64,
}

fn main() {
    mlx::init_metal_tuning_env();
    let model_dir = std::env::var("BIREFNET_MODEL_DIR")
        .unwrap_or_else(|_| "/Users/jerin/data/model/BiRefNet-portrait".into());

    let size = 1024;
    let (_, input) = npy::read_f32("golden/input_photo.npy").unwrap();
    let nhwc = nchw_to_nhwc(&input, 3, size, size);

    // Channel-specific mean and std (ImageNet normalization inversion)
    let mean = [0.485f32, 0.456f32, 0.406f32];
    let std = [0.229f32, 0.224f32, 0.225f32];
    let mut rgb = vec![0u8; nhwc.len()];
    for (i, chunk) in nhwc.as_chunks::<3>().0.iter().enumerate() {
        for c in 0..3 {
            rgb[i * 3 + c] = ((chunk[c] * std[c] + mean[c]).clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
        }
    }

    // Consecutive frame (4px shift) for stream evaluation
    let mut rgb_shift = vec![0u8; rgb.len()];
    for y in 0..size {
        for x in 0..size {
            let src_x = x.saturating_sub(4);
            for c in 0..3 {
                rgb_shift[(y * size + x) * 3 + c] = rgb[(y * size + src_x) * 3 + c];
            }
        }
    }

    let golden_path = if model_dir.contains("dynamic") {
        "golden/logit_dynamic_photo.npy"
    } else {
        "golden/logit_photo.npy"
    };
    let (_, golden_logits) = npy::read_f32(golden_path).unwrap();
    let golden_probs: Vec<f32> = golden_logits.iter().map(|&x| sigmoid(x)).collect();

    let calc_metrics = |probs: &[f32], ref_probs: &[f32]| -> (f64, f64, f64) {
        assert_eq!(probs.len(), ref_probs.len());
        let mut inter = 0usize;
        let mut union = 0usize;
        let mut flips = 0usize;
        let mut mae_sum = 0.0f64;
        for (&p, &rp) in probs.iter().zip(ref_probs.iter()) {
            mae_sum += (p - rp).abs() as f64;
            let b = p > 0.5;
            let rb = rp > 0.5;
            if b != rb { flips += 1; }
            if b && rb { inter += 1; }
            if b || rb { union += 1; }
        }
        let iou = if union == 0 { 1.0 } else { inter as f64 / union as f64 };
        let mae = mae_sum / probs.len() as f64;
        let flip_pct = flips as f64 / probs.len() as f64 * 100.0;
        (iou * 100.0, mae, flip_pct)
    };

    let mut results: Vec<EvalResult> = Vec::new();

    // 1. Standard (Dual-scale, 18 blocks)
    let (mask_std, dt_std, stat_std) = {
        mlx::clear_cache();
        let mut seg = Segmenter::load(&model_dir, Options::default().with_size(size)).unwrap();
        let mut mask = vec![0f32; size * size];
        let mut stat = seg.segment_rgb_into(&rgb, size, size, &mut mask).unwrap(); // warm-up
        let t0 = Instant::now();
        for _ in 0..5 { stat = seg.segment_rgb_into(&rgb, size, size, &mut mask).unwrap(); }
        let dt = t0.elapsed().as_secs_f64() * 1000.0 / 5.0;
        (mask, dt, stat)
    };
    let (iou_std_py, mae_std_py, _) = calc_metrics(&mask_std, &golden_probs);
    let (iou_std_std, _, flips_std_std) = calc_metrics(&mask_std, &mask_std);

    results.push(EvalResult {
        mode: "1. 官方标准模式 (Standard)",
        res: "1024x1024",
        latency_ms: dt_std,
        fps: 1000.0 / dt_std,
        peak_mem_mb: stat_std.peak_memory_mb,
        iou_vs_pytorch: iou_std_py,
        mae_vs_pytorch: mae_std_py,
        iou_vs_standard: iou_std_std,
        pixel_flips_vs_standard: flips_std_std,
    });

    // 2. Fast Mode (Single-scale, 18 blocks)
    let (mask_fast, dt_fast, stat_fast) = {
        mlx::clear_cache();
        let mut seg = Segmenter::load(&model_dir, Options::default().with_size(size).with_fast(true)).unwrap();
        let mut mask = vec![0f32; size * size];
        let mut stat = seg.segment_rgb_into(&rgb, size, size, &mut mask).unwrap(); // warm-up
        let t0 = Instant::now();
        for _ in 0..5 { stat = seg.segment_rgb_into(&rgb, size, size, &mut mask).unwrap(); }
        let dt = t0.elapsed().as_secs_f64() * 1000.0 / 5.0;
        (mask, dt, stat)
    };
    let (iou_fast_py, mae_fast_py, _) = calc_metrics(&mask_fast, &golden_probs);
    let (iou_fast_std, _, flips_fast_std) = calc_metrics(&mask_fast, &mask_std);

    results.push(EvalResult {
        mode: "2. 单尺度快速模式 (Fast)",
        res: "1024x1024",
        latency_ms: dt_fast,
        fps: 1000.0 / dt_fast,
        peak_mem_mb: stat_fast.peak_memory_mb,
        iou_vs_pytorch: iou_fast_py,
        mae_vs_pytorch: mae_fast_py,
        iou_vs_standard: iou_fast_std,
        pixel_flips_vs_standard: flips_fast_std,
    });

    // 3. Balanced Mode (Single-scale, 14 blocks + Simulated Multi-scale)
    let (mask_balanced, dt_balanced, stat_bal) = {
        mlx::clear_cache();
        let mut seg = Segmenter::load(&model_dir, Options::default().with_size(size).with_balanced(true)).unwrap();
        let mut mask = vec![0f32; size * size];
        let mut stat = seg.segment_rgb_into(&rgb, size, size, &mut mask).unwrap(); // warm-up
        let t0 = Instant::now();
        for _ in 0..5 { stat = seg.segment_rgb_into(&rgb, size, size, &mut mask).unwrap(); }
        let dt = t0.elapsed().as_secs_f64() * 1000.0 / 5.0;
        (mask, dt, stat)
    };
    let (iou_bal_py, mae_bal_py, _) = calc_metrics(&mask_balanced, &golden_probs);
    let (iou_bal_std, _, flips_bal_std) = calc_metrics(&mask_balanced, &mask_std);

    results.push(EvalResult {
        mode: "3. 均衡单图模式 (Balanced)",
        res: "1024x1024",
        latency_ms: dt_balanced,
        fps: 1000.0 / dt_balanced,
        peak_mem_mb: stat_bal.peak_memory_mb,
        iou_vs_pytorch: iou_bal_py,
        mae_vs_pytorch: mae_bal_py,
        iou_vs_standard: iou_bal_std,
        pixel_flips_vs_standard: flips_bal_std,
    });

    // 4. Turbo Mode (Single-scale, 12 blocks + Simulated Multi-scale)
    let (mask_turbo, dt_turbo, stat_turbo) = {
        mlx::clear_cache();
        let mut seg = Segmenter::load(&model_dir, Options::default().with_size(size).with_turbo(true)).unwrap();
        let mut mask = vec![0f32; size * size];
        let mut stat = seg.segment_rgb_into(&rgb, size, size, &mut mask).unwrap(); // warm-up
        let t0 = Instant::now();
        for _ in 0..5 { stat = seg.segment_rgb_into(&rgb, size, size, &mut mask).unwrap(); }
        let dt = t0.elapsed().as_secs_f64() * 1000.0 / 5.0;
        (mask, dt, stat)
    };
    let (iou_turbo_py, mae_turbo_py, _) = calc_metrics(&mask_turbo, &golden_probs);
    let (iou_turbo_std, _, flips_turbo_std) = calc_metrics(&mask_turbo, &mask_std);

    results.push(EvalResult {
        mode: "4. 极速单图模式 (Turbo)",
        res: "1024x1024",
        latency_ms: dt_turbo,
        fps: 1000.0 / dt_turbo,
        peak_mem_mb: stat_turbo.peak_memory_mb,
        iou_vs_pytorch: iou_turbo_py,
        mae_vs_pytorch: mae_turbo_py,
        iou_vs_standard: iou_turbo_std,
        pixel_flips_vs_standard: flips_turbo_std,
    });

    // 5. Rectangular Turbo Mode (576x1024)
    let (mask_rect_turbo, dt_rect_turbo, stat_rect) = {
        mlx::clear_cache();
        let mut seg = Segmenter::load(&model_dir, Options::default().with_resolution(576, 1024).with_turbo(true)).unwrap();
        let mut mask = vec![0f32; size * size];
        let mut stat = seg.segment_rgb_into(&rgb, size, size, &mut mask).unwrap(); // warm-up
        let t0 = Instant::now();
        for _ in 0..5 { stat = seg.segment_rgb_into(&rgb, size, size, &mut mask).unwrap(); }
        let dt = t0.elapsed().as_secs_f64() * 1000.0 / 5.0;
        (mask, dt, stat)
    };
    let (iou_rect_py, mae_rect_py, _) = calc_metrics(&mask_rect_turbo, &golden_probs);
    let (iou_rect_std, _, flips_rect_std) = calc_metrics(&mask_rect_turbo, &mask_std);

    results.push(EvalResult {
        mode: "5. 竖屏极速单图 (Portrait Turbo)",
        res: "576x1024",
        latency_ms: dt_rect_turbo,
        fps: 1000.0 / dt_rect_turbo,
        peak_mem_mb: stat_rect.peak_memory_mb,
        iou_vs_pytorch: iou_rect_py,
        mae_vs_pytorch: mae_rect_py,
        iou_vs_standard: iou_rect_std,
        pixel_flips_vs_standard: flips_rect_std,
    });

    // 6. Video Stream Mode (1024x1024, Turbo + Temporal Cache + GPU Bilateral Flow)
    // Keyframe at t=0 is `rgb_shift` (-4px prior frame); non-keyframes at t=1..4
    // evaluate `rgb` so accuracy is measured directly against `golden_probs` /
    // `mask_std` across a genuine 4px inter-frame motion!
    let (mask_stream_1024, dt_stream, stat_str) = {
        mlx::clear_cache();
        let mut seg = Segmenter::load(&model_dir, Options::default().with_size(size).with_turbo(true)).unwrap();
        let mut session = seg.new_stream_session(5);
        let mut mask = vec![0f32; size * size];
        // Untimed warm-up of both compiled graphs (keyframe + cached non-keyframe):
        seg.segment_stream_rgb_into(&mut session, &rgb_shift, size, size, &mut mask).unwrap();
        seg.segment_stream_rgb_into(&mut session, &rgb, size, size, &mut mask).unwrap();
        session.reset();
        let mut max_mem = 0.0f64;
        let t0 = Instant::now();
        let mut stat = seg.segment_stream_rgb_into(&mut session, &rgb_shift, size, size, &mut mask).unwrap();
        max_mem = max_mem.max(stat.peak_memory_mb);
        for _ in 0..4 {
            stat = seg.segment_stream_rgb_into(&mut session, &rgb, size, size, &mut mask).unwrap();
            max_mem = max_mem.max(stat.peak_memory_mb);
        }
        stat.peak_memory_mb = max_mem;
        let dt = t0.elapsed().as_secs_f64() * 1000.0 / 5.0;
        (mask, dt, stat)
    };
    let (iou_str_py, mae_str_py, _) = calc_metrics(&mask_stream_1024, &golden_probs);
    let (iou_str_std, _, flips_str_std) = calc_metrics(&mask_stream_1024, &mask_std);

    results.push(EvalResult {
        mode: "6. 视频流式缓存 (Stream 1024)",
        res: "1024x1024",
        latency_ms: dt_stream,
        fps: 1000.0 / dt_stream,
        peak_mem_mb: stat_str.peak_memory_mb,
        iou_vs_pytorch: iou_str_py,
        mae_vs_pytorch: mae_str_py,
        iou_vs_standard: iou_str_std,
        pixel_flips_vs_standard: flips_str_std,
    });

    // 7. Video Stream Mode (576x1024, 9:16 Portrait + GPU Bilateral Flow)
    let (mask_stream_rect, dt_rect_str, stat_rstr) = {
        mlx::clear_cache();
        let mut seg = Segmenter::load(&model_dir, Options::default().with_resolution(576, 1024).with_turbo(true)).unwrap();
        let mut session = seg.new_stream_session(5);
        let mut mask = vec![0f32; size * size];
        seg.segment_stream_rgb_into(&mut session, &rgb_shift, size, size, &mut mask).unwrap();
        seg.segment_stream_rgb_into(&mut session, &rgb, size, size, &mut mask).unwrap();
        session.reset();
        let mut max_mem = 0.0f64;
        let t0 = Instant::now();
        let mut stat = seg.segment_stream_rgb_into(&mut session, &rgb_shift, size, size, &mut mask).unwrap();
        max_mem = max_mem.max(stat.peak_memory_mb);
        for _ in 0..4 {
            stat = seg.segment_stream_rgb_into(&mut session, &rgb, size, size, &mut mask).unwrap();
            max_mem = max_mem.max(stat.peak_memory_mb);
        }
        stat.peak_memory_mb = max_mem;
        let dt = t0.elapsed().as_secs_f64() * 1000.0 / 5.0;
        (mask, dt, stat)
    };
    let (iou_rstr_py, mae_rstr_py, _) = calc_metrics(&mask_stream_rect, &golden_probs);
    let (iou_rstr_std, _, flips_rstr_std) = calc_metrics(&mask_stream_rect, &mask_std);

    results.push(EvalResult {
        mode: "7. 竖屏实时视频流 (Stream 9:16)",
        res: "576x1024",
        latency_ms: dt_rect_str,
        fps: 1000.0 / dt_rect_str,
        peak_mem_mb: stat_rstr.peak_memory_mb,
        iou_vs_pytorch: iou_rstr_py,
        mae_vs_pytorch: mae_rstr_py,
        iou_vs_standard: iou_rstr_std,
        pixel_flips_vs_standard: flips_rstr_std,
    });

    println!("========================================================================================================================");
    println!("                                   BiRefNet-MLX 速度与精度全景评估对比报告 (Apple M6)                                    ");
    println!("========================================================================================================================");
    println!("{:<32} | {:<10} | {:<9} | {:<5} | {:<9} | {:<11} | {:<11} | {:<10} | {:<8}",
             "模式名称", "分辨率", "单帧耗时", "FPS", "显存峰值", "vs PyTorch", "vs 标准基线", "像素翻转率", "MAE误差");
    println!("---------------------------------|------------|-----------|-------|-----------|-------------|-------------|------------|----------");
    for r in &results {
        println!("{:<32} | {:<10} | {:6.1} ms | {:4.1} | {:6.1} MB | {:9.4}%   | {:9.4}%   | {:7.4}%   | {:8.5}",
                 r.mode, r.res, r.latency_ms, r.fps, r.peak_mem_mb,
                 r.iou_vs_pytorch, r.iou_vs_standard, r.pixel_flips_vs_standard, r.mae_vs_pytorch);
    }
    println!("========================================================================================================================");
}

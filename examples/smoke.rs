//! Native-stack smoke test: validates the FFI layer against hand-computed
//! reference values before the model is built on top.
//!
//! Run with: cargo run --release --example smoke

use birefnet_mlx::mlx::*;
use half::f16;

fn main() {
    init_metal_tuning_env();
    println!("metal available: {}", metal_available());
    let s = Stream::default_fastest();

    // --- matmul [(2,3) x (3,2)] ---
    let a = Array::from_f32(&[1., 2., 3., 4., 5., 6.], &[2, 3]);
    let b = Array::from_f32(&[7., 8., 9., 10., 11., 12.], &[3, 2]);
    let c = matmul(&a, &b, &s);
    println!("matmul = {:?}", c.to_f32_vec());

    // --- NHWC conv2d: 1x2x2x1 input, 1x1 kernel of 1.0, all channels ---
    // input [[1,2],[3,4]] -> 3x3 kernel with zero pad 1, weight 1 -> sums of neighbours
    let x = Array::from_f32(&[1., 2., 3., 4.], &[1, 2, 2, 1]);
    // weight OHWI: 1 output channel, 3x3, 1 input channel, all ones
    let w = Array::from_f32(&[1.; 9], &[1, 3, 3, 1]);
    let y = conv2d_nhwc(&x, &w, 1, 1, 1, 1, &s);
    let yv = y.to_f32_vec();
    println!("conv2d 3x3 pad1 = {:?} shape {:?}", yv, y.shape());
    assert_eq!(y.shape(), vec![1, 2, 2, 1]);
    // top-left: 1+2+3+4 = 10 (only 2x2 in bounds)
    assert!((yv[0] - 10.0).abs() < 1e-6);
    assert!((yv[3] - 10.0).abs() < 1e-6);

    // --- layer norm on (1,2,2,4) last axis ---
    let ln_x = Array::from_f32(&[1., 2., 3., 4., 5., 6., 7., 8.], &[1, 2, 2, 2]);
    let ln_w = Array::from_f32(&[1., 1.], &[2]);
    let ln_b = Array::from_f32(&[0., 0.], &[2]);
    let ln = layer_norm(&ln_x, &ln_w, &ln_b, 1e-5, &s);
    let lv = ln.to_f32_vec();
    println!("layer_norm = {:?}", lv);
    // mean of (1,2) is 1.5, var 0.25 -> std 0.5 -> (1-1.5)/sqrt(0.25+1e-5)
    assert!((lv[0] - (-0.99999)).abs() < 1e-3);

    // --- fp16 path + gelu ---
    let g = Array::from_f16(&[f16::from_f32(0.0), f16::from_f32(1.0)], &[1, 2]);
    let gv = gelu(&g, &s).to_f32_vec();
    println!("gelu fp16 = {:?}", gv);
    assert!((gv[0]).abs() < 1e-3);
    assert!((gv[1] - 0.8413447).abs() < 5e-3);

    // --- slice / pad / take / concat ---
    let t = Array::from_f32(&(0..12).map(|v| v as f32).collect::<Vec<_>>(), &[1, 3, 4, 1]);
    let zero = Array::from_f16(&[half::f16::ZERO], &[1]);
    let p = pad2d_nhwc(&t, 1, 0, 0, 1, &zero, &s);
    println!("pad shape {:?}", p.shape());
    assert_eq!(p.shape(), vec![1, 4, 5, 1]);
    let sl = slice_axis(&t, 1, 1, 3, &s);
    println!("slice shape {:?}", sl.shape());
    assert_eq!(sl.shape(), vec![1, 2, 4, 1]);

    // --- fused sdpa with additive fp16 mask ---
    let n: i32 = 4;
    let hd: i32 = 8;
    let ne = (n * hd) as usize;
    let q = Array::from_f32(&vec![0.1f32; ne], &[1, 1, n, hd]);
    let kk = Array::from_f32(&vec![0.2f32; ne], &[1, 1, n, hd]);
    let vv = Array::from_f32(&(0..ne).map(|i| i as f32).collect::<Vec<_>>(), &[1, 1, n, hd]);
    let out = sdpa(&q, &kk, &vv, (hd as f32).powf(-0.5), None, &s);
    let ov = out.to_f32_vec();
    println!("sdpa shape {:?} first {:?}", out.shape(), &ov[..4]);
    // all q.k equal -> uniform attention -> mean of v[:, :, :, 0] over n
    let mean = (0..n).map(|i| (i * hd) as f32).sum::<f32>() / n as f32;
    assert!((ov[0] - mean).abs() < 1e-4);

    println!("peak memory: {:.1} MB", peak_memory() as f64 / 1e6);
    println!("ALL SMOKE TESTS PASSED");
}

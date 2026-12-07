//! Numerical parity harness: runs the Rust/MLX model on a golden input and
//! compares every intermediate against the PyTorch reference trace.
//!
//! cargo run --release --example parity -- 128
//! cargo run --release --example parity -- 512

use std::path::Path;

use birefnet_mlx::model::{BiRefNet, ModelOptions};
use birefnet_mlx::mlx::DType;
use birefnet_mlx::util::npy;

fn load_nchw(path: &str) -> (Vec<usize>, Vec<f32>) {
    npy::read_f32(path).unwrap()
}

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

fn nhwc_to_nchw(x: &[f32], h: usize, w: usize, c: usize) -> Vec<f32> {
    let mut out = vec![0f32; x.len()];
    for y in 0..h {
        for xx in 0..w {
            for ci in 0..c {
                out[(ci * h + y) * w + xx] = x[(y * w + xx) * c + ci];
            }
        }
    }
    out
}

fn stats(name: &str, a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len(), "{name}: length mismatch {} vs {}", a.len(), b.len());
    let mut max = 0f64;
    let mut sum = 0f64;
    let mut refsum = 0f64;
    let mut dot = 0f64;
    let mut na = 0f64;
    let mut nb = 0f64;
    for (x, y) in a.iter().zip(b.iter()) {
        let d = (*x as f64 - *y as f64).abs();
        if d > max {
            max = d;
        }
        sum += d;
        refsum += (*y as f64).abs();
        dot += *x as f64 * *y as f64;
        na += (*x as f64).powi(2);
        nb += (*y as f64).powi(2);
    }
    let mean = sum / a.len() as f64;
    let rel = sum / refsum.max(1e-12);
    let cos = dot / (na.sqrt() * nb.sqrt()).max(1e-12);
    println!(
        "{name:32} max={max:.3e} mean={mean:.3e} rel={rel:.3e} cos={cos:.8}",
    );
    max
}

fn main() {
    birefnet_mlx::mlx::init_metal_tuning_env();
    let which = std::env::args().nth(1).unwrap_or_else(|| "128".to_string());
    let (size, trace_dir) = match which.as_str() {
        "128" => (128usize, "golden/trace128".to_string()),
        other => (other.parse().unwrap(), "golden/trace".to_string()),
    };
    let golden = "golden";
    let out_dir = format!("/tmp/birefnet_dump_{which}");
    std::fs::create_dir_all(&out_dir).unwrap();

    let (shape, input) = load_nchw(&format!("{golden}/input_rand{which}.npy"));
    assert_eq!(shape, vec![1, 3, size, size], "unexpected input shape");
    let nhwc = nchw_to_nhwc(&input, 3, size, size);

    let t0 = std::time::Instant::now();
    let opts = ModelOptions {
        dtype: std::env::var("PARITY_F32").map(|_| DType::F32).unwrap_or(DType::F16),
        attn_chunk: 64,
        tail_bands: 4,
        fast: false,
        ..Default::default()
    };
    println!("loading model ({:?})...", opts.dtype);
    let model = BiRefNet::load("/Users/jerin/data/model/BiRefNet-portrait", &opts).unwrap();
    println!("loaded in {:.2}s", t0.elapsed().as_secs_f64());

    birefnet_mlx::model::ops::set_dump_dir(Some(out_dir.clone()));
    let img = match opts.dtype {
        DType::F16 => birefnet_mlx::mlx::Array::from_f16(
            &nhwc.iter().map(|&v| half::f16::from_f32(v)).collect::<Vec<_>>(),
            &[1, size as i32, size as i32, 3],
        ),
        _ => birefnet_mlx::mlx::Array::from_f32(&nhwc, &[1, size as i32, size as i32, 3]),
    };
    let t1 = std::time::Instant::now();
    let logits = model.forward(&img);
    let got = logits.to_f32_vec();
    let infer = t1.elapsed().as_secs_f64();
    birefnet_mlx::model::ops::set_dump_dir(None);
    println!("forward {:.3}s  peak MLX {:.1} MB", infer, birefnet_mlx::mlx::peak_memory() as f64 / 1e6);

    // final logits: our NHWC (1,size,size,1) vs golden (1,1,size,size)
    let (_, ref_logits) = load_nchw(&format!("{golden}/logit_rand{which}.npy"));
    println!("--- final logits ---");
    stats("dec.p1_out.logits", &got, &ref_logits);

    // intermediate traces
    println!("--- intermediates ---");
    let mut entries: Vec<_> = std::fs::read_dir(&trace_dir)
        .unwrap()
        .filter_map(|e| e.ok())
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .filter(|n| n.ends_with(".npy"))
        .collect();
    entries.sort();
    let mut worst = 0f64;
    let mut worst_name = String::new();
    for f in entries {
        let base = f.trim_end_matches(".npy");
        // Our dumps keep the module path (dots), the reference uses underscores.
        let ours_path = format!("{out_dir}/{base}.npy");
        if !Path::new(&ours_path).exists() {
            println!("{base:32} (missing in rust dump)");
            continue;
        }
        let (_, their) = load_nchw(&format!("{trace_dir}/{f}"));
        let (oshape, ours) = load_nchw(&ours_path);
        // PyTorch traces are NCHW (except window tokens); ours are NHWC.
        let already_nhwc = base.starts_with("bb_layers_0_blocks") && !base.ends_with("attn");
        let mapped = if oshape.len() == 4 && !already_nhwc {
            let (c, h, w) = (oshape[3], oshape[1], oshape[2]);
            nhwc_to_nchw(&ours, h, w, c)
        } else {
            ours.clone()
        };
        let d = stats(base, &mapped, &their);
        if d > worst {
            worst = d;
            worst_name = base.to_string();
        }
    }
    println!("worst: {worst_name} max={worst:.3e}");
}

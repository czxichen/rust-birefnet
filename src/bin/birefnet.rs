//! Command line front-end for the BiRefNet MLX inference library.
//!
//! ```text
//! birefnet --model /path/to/BiRefNet-portrait --input portrait.jpg --output cutout.png
//! birefnet --model ... --input photo.jpg --mask mask.png --bench 5
//! ```

use std::path::PathBuf;
use std::time::Instant;

use birefnet_mlx::{mlx, Mask, Options, Segmenter, Stats};

struct Args {
    model: PathBuf,
    input: PathBuf,
    output: Option<PathBuf>,
    mask_out: Option<PathBuf>,
    mask_model_out: Option<PathBuf>,
    resolution: (usize, usize),
    dtype_f32: bool,
    chunk: i32,
    bench: Option<usize>,
    json: bool,
    mem_limit: Option<usize>,
    cache_limit: Option<usize>,
    tail_bands: usize,
    fast: bool,
    stream_interval: Option<usize>,
    stage2_blocks: Option<usize>,
    q8: bool,
}

fn usage() -> ! {
    let code = if std::env::args().any(|a| a == "-h" || a == "--help") { 0 } else { 2 };
    eprintln!(
        "birefnet — BiRefNet portrait matting on Apple MLX\n\n\
         USAGE:\n  birefnet --model <DIR> --input <IMAGE> [OPTIONS]\n\n\
         OPTIONS:\n\
         \x20 --output <FILE>    write RGBA PNG cutout (transparent background, alpha = matte, image resolution)\n\
         \x20 --mask <FILE>      write grayscale matte PNG (image resolution)\n\
         \x20 --mask-model <FILE> write raw model resolution grayscale matte PNG\n\
         \x20 --size <N|WxH>     inference resolution (default 1024, or e.g. 1024x576)\n\
         \x20 --fast             fast mode: hybrid shallow multi-scale + 16 Stage-2 blocks (>99.9% IoU)\n\
         \x20 --stage2-blocks <N> Swin Stage 2 blocks (default 18, e.g. 11 or 13 for extra speedup)\n\
         \x20 --turbo            turbo mode: hybrid shallow multi-scale + 11 Stage-2 blocks (~423ms on 1024, max speedup)\n\
         \x20 --balanced         balanced mode: hybrid shallow multi-scale + 13 Stage-2 blocks (~455ms on 1024, >99.83% IoU)\n\
         \x20 --stream <N>       stream mode: temporal feature caching (keyframe every N frames)\n\
         \x20 --q8               quantize Swin Stage 2/3 linear weights to 8-bit (W8A16)\n\
         \x20 --dtype <f16|f32>  compute dtype (default f16)\n\
         \x20 --chunk <N>        attention windows per chunk (default 0=auto/off, e.g. 64 for low memory)\n\
         \x20 --mem-limit <MB>   soft MLX memory limit\n\
         \x20 --cache-limit <MB> MLX buffer cache limit\n\
         \x20 --tail-bands <N>   decoder tail row bands (default 4, 1=off)\n\
         \x20 --bench <N>        run N times, report timings\n\
         \x20 --json             machine readable output\n\
         \x20 -h, --help         show this help"
    );
    std::process::exit(code);
}

fn parse_num<T: std::str::FromStr>(flag: &str, s: &str) -> T {
    s.parse::<T>().unwrap_or_else(|_| {
        eprintln!("invalid value for {flag}: `{s}`");
        std::process::exit(2);
    })
}

fn parse() -> Args {
    let mut a = Args {
        model: PathBuf::new(),
        input: PathBuf::new(),
        output: None,
        mask_out: None,
        mask_model_out: None,
        resolution: (1024, 1024),
        dtype_f32: false,
        chunk: 0,
        bench: None,
        json: false,
        mem_limit: None,
        cache_limit: None,
        tail_bands: 4,
        fast: false,
        stream_interval: None,
        stage2_blocks: None,
        q8: false,
    };
    let mut it = std::env::args().skip(1);
    while let Some(arg) = it.next() {
        let mut val = |name: &str| -> String {
            it.next().unwrap_or_else(|| {
                eprintln!("missing value for {name}");
                std::process::exit(2)
            })
        };
        match arg.as_str() {
            "--model" => a.model = PathBuf::from(val("--model")),
            "--input" | "-i" => a.input = PathBuf::from(val("--input")),
            "--output" | "-o" => a.output = Some(PathBuf::from(val("--output"))),
            "--mask" => a.mask_out = Some(PathBuf::from(val("--mask"))),
            "--mask-model" | "--mask-native" => a.mask_model_out = Some(PathBuf::from(val("--mask-model"))),
            "--fast" => a.fast = true,
            "--turbo" => {
                a.fast = true;
                a.stage2_blocks = Some(11);
            }
            "--balanced" => {
                a.fast = true;
                a.stage2_blocks = Some(13);
            }
            "--stage2-blocks" => {
                let n: usize = parse_num("--stage2-blocks", &val("--stage2-blocks"));
                if !(1..=18).contains(&n) {
                    eprintln!("--stage2-blocks must be between 1 and 18, got {n}");
                    std::process::exit(2);
                }
                a.stage2_blocks = Some(n);
            }
            "--stream" => a.stream_interval = Some(parse_num("--stream", &val("--stream"))),
            "--q8" => a.q8 = true,
            "--size" => {
                let s = val("--size");
                if let Some((w, h)) = s.split_once('x').or_else(|| s.split_once('X')) {
                    let w = parse_num("--size width", w);
                    let h = parse_num("--size height", h);
                    a.resolution = (w, h);
                } else {
                    let n = parse_num("--size", &s);
                    a.resolution = (n, n);
                }
            }
            "--dtype" => {
                let d = val("--dtype");
                match d.as_str() {
                    "f16" => a.dtype_f32 = false,
                    "f32" => a.dtype_f32 = true,
                    _ => {
                        eprintln!("unsupported --dtype `{d}` (expected `f16` or `f32`)");
                        std::process::exit(2);
                    }
                }
            }
            "--chunk" => a.chunk = parse_num("--chunk", &val("--chunk")),
            "--mem-limit" => {
                a.mem_limit = Some(parse_num("--mem-limit", &val("--mem-limit")))
            }
            "--cache-limit" => {
                a.cache_limit = Some(parse_num("--cache-limit", &val("--cache-limit")))
            }
            "--bench" => a.bench = Some(parse_num("--bench", &val("--bench"))),
            "--tail-bands" => {
                a.tail_bands = parse_num("--tail-bands", &val("--tail-bands"))
            }
            "--json" => a.json = true,
            "-h" | "--help" => {
                usage();
            }
            other => {
                eprintln!("unknown argument: {other}");
                usage();
            }
        }
    }
    if a.model.as_os_str().is_empty() || a.input.as_os_str().is_empty() {
        usage();
    }
    let (rw, rh) = a.resolution;
    if rw < 32 || rw % 32 != 0 || rh < 32 || rh % 32 != 0 {
        eprintln!("--size must be positive multiples of 32 (got {rw}x{rh})");
        std::process::exit(2);
    }
    a
}

fn write_mask(path: &std::path::Path, m: &Mask) -> Result<(), Box<dyn std::error::Error>> {
    let img = image::GrayImage::from_raw(m.width as u32, m.height as u32, m.to_gray8())
        .ok_or("bad mask dimensions")?;
    img.save(path)?;
    Ok(())
}

fn run() -> Result<(), Box<dyn std::error::Error>> {
    let args = parse();
    let (rw, rh) = args.resolution;
    let mut opts = Options {
        attn_chunk: args.chunk,
        tail_bands: args.tail_bands,
        fast: args.fast,
        stage2_blocks: args.stage2_blocks,
        quantize_8bit: args.q8,
        ..Default::default()
    }.with_resolution(rw, rh);
    if args.dtype_f32 {
        opts.dtype = mlx::DType::F32;
    }
    if let Some(mb) = args.mem_limit {
        opts = opts.with_memory_limit_mb(mb);
    }

    let t_load = Instant::now();
    let mut seg = Segmenter::load(&args.model, opts)?;
    if let Some(mb) = args.cache_limit {
        mlx::set_cache_limit(mb * 1024 * 1024);
    }
    let load_ms = t_load.elapsed().as_secs_f64() * 1e3;

    // Decode once; the preprocessing is deterministic.
    let img = image::open(&args.input).map_err(|e| {
        std::io::Error::new(
            std::io::ErrorKind::NotFound,
            format!("cannot open input image {}: {e}", args.input.display()),
        )
    })?;
    let rgb = img.to_rgb8();
    let (w, h) = (rgb.width() as usize, rgb.height() as usize);

    let (model_mask, full_mask, stats, best_ms, runs_count) = if let Some(bench_n) = args.bench {
        let n = bench_n.max(1);
        let mut runs = Vec::with_capacity(n);
        let mut last = None;
        if let Some(interval) = args.stream_interval {
            // Warm up both the keyframe and cached-deep compiled graphs.
            let mut warmup_sess = seg.new_stream_session(interval.max(2));
            seg.segment_stream_rgb(&mut warmup_sess, rgb.as_raw(), w, h)?;
            seg.segment_stream_rgb(&mut warmup_sess, rgb.as_raw(), w, h)?;

            let mut session = seg.new_stream_session(interval);
            for _ in 0..n {
                let r = seg.segment_stream_rgb(&mut session, rgb.as_raw(), w, h)?;
                runs.push(r.2);
                last = Some(r);
            }
        } else {
            // Untimed warm-up before benchmark runs:
            seg.segment_rgb(rgb.as_raw(), w, h)?;
            for _ in 0..n {
                let r = seg.segment_rgb(rgb.as_raw(), w, h)?;
                runs.push(r.2);
                last = Some(r);
            }
        }
        let (mm, fm, _) = last.unwrap();
        let avg_stats = Stats {
            preprocess_ms: runs.iter().map(|s| s.preprocess_ms).sum::<f64>() / n as f64,
            inference_ms: runs.iter().map(|s| s.inference_ms).sum::<f64>() / n as f64,
            postprocess_ms: runs.iter().map(|s| s.postprocess_ms).sum::<f64>() / n as f64,
            peak_memory_mb: runs.iter().map(|s| s.peak_memory_mb).fold(0.0, f64::max),
        };
        let b = runs.iter().map(|s| s.inference_ms).fold(f64::MAX, f64::min);
        (mm, fm, avg_stats, b, n)
    } else {
        // Single-image execution: process exactly once, no warm-up pass.
        let (mm, fm, s) = if let Some(interval) = args.stream_interval {
            let mut session = seg.new_stream_session(interval);
            seg.segment_stream_rgb(&mut session, rgb.as_raw(), w, h)?
        } else {
            seg.segment_rgb(rgb.as_raw(), w, h)?
        };
        let infer = s.inference_ms;
        (mm, fm, s, infer, 1)
    };

    if let Some(out) = &args.output {
        // The cutout relies on the alpha channel.  JPEG has none, so saving
        // there would silently flatten the transparent background onto a
        // solid colour — reject it instead.
        let ext = out
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        if matches!(ext.as_str(), "jpg" | "jpeg") {
            return Err(format!(
                "--output `{}`: JPEG has no alpha channel, so the transparent \
                 background would be lost. Use .png (or .webp / .tiff).",
                out.display()
            )
            .into());
        }
        let rgba = full_mask.composite_rgba(rgb.as_raw());
        let buf = image::RgbaImage::from_raw(w as u32, h as u32, rgba).ok_or("bad dimensions")?;
        buf.save(out)?;
    }
    if let Some(out) = &args.mask_out {
        write_mask(out, &full_mask)?;
    }
    if let Some(out) = &args.mask_model_out {
        write_mask(out, &model_mask)?;
    }

    if args.json {
        let obj = serde_json::json!({
            "input": args.input.display().to_string(),
            "width": w,
            "height": h,
            "model_width": rw,
            "model_height": rh,
            "fast": args.fast,
            "stage2_blocks": args.stage2_blocks,
            "dtype": if args.dtype_f32 { "f32" } else { "f16" },
            "load_ms": (load_ms * 100.0).round() / 100.0,
            "preprocess_ms": (stats.preprocess_ms * 100.0).round() / 100.0,
            "inference_ms": (stats.inference_ms * 100.0).round() / 100.0,
            "postprocess_ms": (stats.postprocess_ms * 100.0).round() / 100.0,
            "peak_memory_mb": (stats.peak_memory_mb * 10.0).round() / 10.0,
            "runs": runs_count,
        });
        println!("{obj}");
    } else {
        println!("model load      : {:8.1} ms", load_ms);
        let mode_desc = if let Some(intv) = args.stream_interval {
            format!("stream (temporal deep cache, keyframe every {intv})")
        } else if let Some(blocks) = args.stage2_blocks {
            format!("pruned fast (stage2={blocks}/18 blocks)")
        } else if args.fast {
            "fast (single-scale backbone)".to_string()
        } else {
            "standard (dual-scale 1.0x + 0.5x)".to_string()
        };
        println!("mode            : {}", mode_desc);
        println!(
            "preprocess      : {:8.1} ms  ({}x{} -> {}x{})",
            stats.preprocess_ms, w, h, rw, rh
        );
        if args.bench.is_some() {
            println!(
                "inference       : {:8.1} ms mean, {:8.1} ms best  ({} run(s), 1 warm-up)",
                stats.inference_ms, best_ms, runs_count
            );
        } else {
            println!(
                "inference       : {:8.1} ms",
                stats.inference_ms
            );
        }
        println!("postprocess     : {:8.1} ms", stats.postprocess_ms);
        println!("peak MLX memory : {:8.1} MB", stats.peak_memory_mb);
        let mean = full_mask.data.iter().sum::<f32>() / full_mask.data.len() as f32;
        println!("mask mean       : {:.4} (foreground fraction at 0.5: {:.4})", mean, {
            let fg = full_mask.data.iter().filter(|v| **v > 0.5).count();
            fg as f32 / full_mask.data.len() as f32
        });
    }
    Ok(())
}

fn main() {
    mlx::init_metal_tuning_env();
    if let Err(e) = run() {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}

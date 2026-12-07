//! End-to-end check of the engine without a GUI: load the model, read a still
//! image source, capture a PNG and record + save a short H.264 movie.
//!
//! Skipped unless `BIREFNET_MODEL_DIR` points at a model directory:
//!
//! ```sh
//! BIREFNET_MODEL_DIR=~/data/model/BiRefNet-portrait \
//! BIREFNET_TEST_IMAGE=~/data/code/aicode/Birefnet/golden/IMG_5629.jpg \
//!   cargo test --offline --test engine_file_source -- --nocapture
//! ```

#![cfg(target_os = "macos")]

use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use birefnet_ui::engine::{Cmd, Engine, InputKind, Mode, Preset, Settings, Shared};
use birefnet_ui::macos::encoder::VideoWriter;

fn wait_for_readable(path: &std::path::Path, timeout: Duration) -> Option<image::DynamicImage> {
    let deadline = Instant::now() + timeout;
    loop {
        if let Ok(img) = image::open(path) {
            return Some(img);
        }
        if Instant::now() > deadline {
            return None;
        }
        std::thread::sleep(Duration::from_millis(100));
    }
}

fn wait_until(shared: &Arc<Mutex<Shared>>, timeout: Duration, mut f: impl FnMut(&Shared) -> bool) -> bool {
    let deadline = Instant::now() + timeout;
    loop {
        if f(&shared.lock().unwrap()) {
            return true;
        }
        if Instant::now() > deadline {
            return false;
        }
        std::thread::sleep(Duration::from_millis(50));
    }
}

#[test]
fn engine_captures_still_and_movie() {
    let Ok(model_dir) = std::env::var("BIREFNET_MODEL_DIR") else {
        eprintln!("skipping: set BIREFNET_MODEL_DIR to run this test");
        return;
    };
    let image: PathBuf = std::env::var("BIREFNET_TEST_IMAGE")
        .map(PathBuf::from)
        .unwrap_or_else(|_| {
            let p1 = PathBuf::from("golden/IMG_5629.jpg");
            if p1.exists() {
                p1
            } else {
                PathBuf::from("../golden/IMG_5629.jpg")
            }
        });
    let image = image
        .canonicalize()
        .unwrap_or_else(|_| panic!("test image not found: {}", image.display()));

    let out_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("target/engine_test");
    let _ = std::fs::remove_dir_all(&out_dir);
    std::fs::create_dir_all(&out_dir).unwrap();

    let settings = Settings {
        model_dir: model_dir.into(),
        mode: Mode::Video,
        input: InputKind::File,
        file: Some(image),
        preset: Preset::Fast,
        size: 384,
        max_size: 960,
        f16: true,
        q8: false,
    };

    let engine = Engine::start(settings);
    let shared = engine.shared();

    // Model load + first matte.
    assert!(
        wait_until(&shared, Duration::from_secs(300), |s| {
            s.error.is_some() || s.ready
        }),
        "engine never became ready"
    );
    if let Some(e) = shared.lock().unwrap().error.clone() {
        panic!("engine error: {e}");
    }
    assert!(
        wait_until(&shared, Duration::from_secs(120), |s| s.preview_seq >= 1),
        "no preview frames"
    );
    {
        let s = shared.lock().unwrap();
        assert!(s.frame_w > 0 && s.frame_h > 0);
        eprintln!(
            "preview {}x{} · {} fps target",
            s.frame_w, s.frame_h, s.fps
        );
    }

    // Photo.
    engine.send(Cmd::Capture);
    assert!(
        wait_until(&shared, Duration::from_secs(60), |s| s.still.is_some()),
        "no still captured"
    );
    let png = out_dir.join("still.png");
    engine.send(Cmd::SaveStill { path: png.clone() });
    // The file appears as soon as encoding starts, so wait for a stable size.
    assert!(
        wait_until(
            &shared,
            Duration::from_secs(120),
            |s| s.error.is_some() || std::fs::metadata(&png).map(|m| m.len()).unwrap_or(0) > 0
        ),
        "still not written"
    );
    if let Some(e) = shared.lock().unwrap().error.clone() {
        panic!("still error: {e}");
    }
    let read = wait_for_readable(&png, Duration::from_secs(60)).expect("read png");

    // Verify the PNG kept its alpha channel and contains transparent pixels.
    let img = read.to_rgba8();
    let transparent = img.pixels().filter(|p| p[3] < 8).count();
    eprintln!(
        "png {}x{} · {} fully transparent px of {}",
        img.width(),
        img.height(),
        transparent,
        img.pixels().len()
    );
    assert!(transparent > 0, "PNG has no transparent pixels");
    let corner = img.get_pixel(0, 0);
    if corner[3] == 0 {
        assert_eq!(
            [corner[0], corner[1], corner[2]],
            [0, 0, 0],
            "transparent pixels must be written as (0,0,0,0)"
        );
    }

    // Record ~1.5 s then save the movie twice (normal + high quality).
    engine.send(Cmd::ClearStill);
    engine.send(Cmd::StartRecording);
    assert!(
        wait_until(&shared, Duration::from_secs(60), |s| s.rec_count >= 20),
        "not enough recorded frames"
    );
    engine.send(Cmd::StopRecording);
    assert!(wait_until(&shared, Duration::from_secs(20), |s| !s.recording));

    for (name, hq) in [("clip.mov", false), ("clip_hq.mov", true)] {
        let path = out_dir.join(name);
        shared.lock().unwrap().error = None;
        engine.send(Cmd::SaveVideo {
            path: path.clone(),
            hq,
            background: [0, 0, 0],
        });
        assert!(
            wait_until(&shared, Duration::from_secs(300), |s| {
                s.error.is_some() || (!s.busy && path.is_file())
            }),
            "{name} not written"
        );
        if let Some(e) = shared.lock().unwrap().error.clone() {
            panic!("{name} error: {e}");
        }
        let len = std::fs::metadata(&path).unwrap().len();
        eprintln!("{name}: {len} bytes");
        assert!(len > 4_000, "{name} is suspiciously small: {len} bytes");
    }

    let reprocess = shared.lock().unwrap().can_reprocess.clone();
    eprintln!("can_reprocess after normal save: {reprocess:?}");
    assert!(
        reprocess.is_none(),
        "an HQ save must clear the re-process offer"
    );
}

/// A local clip is processed exactly once and then replayed from the cache,
/// instead of re-running inference on every loop.
#[test]
fn engine_replays_processed_video() {
    let Ok(model_dir) = std::env::var("BIREFNET_MODEL_DIR") else {
        eprintln!("skipping: set BIREFNET_MODEL_DIR to run this test");
        return;
    };
    let out_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("target/engine_test_video");
    let _ = std::fs::remove_dir_all(&out_dir);
    std::fs::create_dir_all(&out_dir).unwrap();
    let clip = out_dir.join("source.mov");

    let (cw, ch) = (160usize, 120usize);
    let mut writer = VideoWriter::new(&clip, cw, ch, 30).expect("create clip");
    for i in 0..20i64 {
        let mut bgra = vec![0u8; cw * ch * 4];
        for y in 0..ch {
            for x in 0..cw {
                let o = (y * cw + x) * 4;
                bgra[o] = ((x + i as usize * 4) % 256) as u8;
                bgra[o + 1] = ((y + i as usize * 4) % 256) as u8;
                bgra[o + 2] = 90;
                bgra[o + 3] = 255;
            }
        }
        writer.push_bgra(&bgra, i * 33).unwrap();
    }
    writer.finish().expect("finish clip");

    let settings = Settings {
        model_dir: model_dir.into(),
        mode: Mode::Video,
        input: InputKind::File,
        file: Some(clip),
        preset: Preset::Turbo,
        size: 256,
        max_size: 480,
        f16: true,
        q8: false,
    };
    let engine = Engine::start(settings);
    let shared = engine.shared();

    assert!(
        wait_until(&shared, Duration::from_secs(300), |s| {
            s.error.is_some() || s.ready
        }),
        "engine never became ready"
    );
    if let Some(e) = shared.lock().unwrap().error.clone() {
        panic!("engine error: {e}");
    }

    assert!(
        wait_until(&shared, Duration::from_secs(180), |s| s.error.is_some() || s.replay),
        "clip was never fully processed"
    );
    if let Some(e) = shared.lock().unwrap().error.clone() {
        panic!("engine error: {e}");
    }
    let (frames, fps) = {
        let s = shared.lock().unwrap();
        (s.replay_frames, s.fps)
    };
    eprintln!("replay: {frames} frames at {fps:.1} fps");
    assert_eq!(frames, 20, "every source frame should be cached");
    assert!((fps - 30.0).abs() < 2.0, "unexpected replay fps {fps}");

    // Replay keeps publishing previews without inference.
    let seq = shared.lock().unwrap().preview_seq;
    assert!(
        wait_until(&shared, Duration::from_secs(30), |s| s.preview_seq > seq + 5),
        "replay did not advance"
    );
    let infer = shared.lock().unwrap().infer_ms;
    assert_eq!(infer, 0.0, "replay must not run inference");

    // "重新处理" drops the cache and goes back to live processing.
    engine.send(Cmd::Reprocess);
    assert!(
        wait_until(&shared, Duration::from_secs(20), |s| !s.replay),
        "reprocess did not leave replay mode"
    );
}

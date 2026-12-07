#![cfg(target_os = "macos")]

use birefnet_ui::macos::encoder::VideoWriter;

/// Smoke-test the AVAssetWriter path without a camera: 30 synthetic frames
/// must produce a non-empty `.mov`.
#[test]
fn writes_mov_from_synthetic_frames() {
    let dir = std::env::temp_dir().join("birefnet_ui_encoder_test");
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("test.mov");
    let _ = std::fs::remove_file(&path);

    let (w, h) = (320usize, 240usize);
    let mut writer = VideoWriter::new(&path, w, h, 30).expect("create writer");
    for i in 0..30i64 {
        let mut bgra = vec![0u8; w * h * 4];
        for y in 0..h {
            for x in 0..w {
                let o = (y * w + x) * 4;
                bgra[o] = (i * 8) as u8;
                bgra[o + 1] = (x * 255 / w) as u8;
                bgra[o + 2] = (y * 255 / h) as u8;
                bgra[o + 3] = 255;
            }
        }
        writer
            .push_bgra(&bgra, i * 33)
            .unwrap_or_else(|e| panic!("frame {i}: {e}"));
    }
    let out = writer.finish().expect("finish");
    let len = std::fs::metadata(&out).unwrap().len();
    eprintln!("wrote {} ({} bytes)", out.display(), len);
    assert!(len > 2_000, "movie is suspiciously small: {len} bytes");

    // Overwriting an existing .mov at the same path must also succeed.
    let mut writer2 = VideoWriter::new(&path, w, h, 30).expect("overwrite existing mov");
    writer2.push_bgra(&vec![128u8; w * h * 4], 0).unwrap();
    let out2 = writer2.finish().expect("finish overwrite");
    assert!(std::fs::metadata(&out2).unwrap().len() > 500);
}

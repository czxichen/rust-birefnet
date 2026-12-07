//! Fast unit tests (no model weights required).

use birefnet_mlx::preprocess::{self, IMAGENET_MEAN, IMAGENET_STD};
use birefnet_mlx::util::npy;
use birefnet_mlx::Mask;

#[test]
fn npy_roundtrip() {
    let dir = std::env::temp_dir().join("birefnet_npy_test");
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("t.npy");
    let data: Vec<f32> = (0..24).map(|v| v as f32 * 0.5).collect();
    let p = path.to_str().unwrap();
    npy::write_f32(p, &[2, 3, 4], &data).unwrap();
    let (shape, back) = npy::read_f32(p).unwrap();
    assert_eq!(shape, vec![2, 3, 4]);
    assert_eq!(back, data);
    std::fs::remove_file(p).ok();
}

#[test]
fn normalize_matches_torchvision_formula() {
    // one pixel, rgb = (255, 0, 128)
    let rgb = vec![255u8, 0, 128];
    let out = preprocess::normalize_nhwc(&rgb, 1, 1);
    assert!((out[0] - (1.0 - IMAGENET_MEAN[0]) / IMAGENET_STD[0]).abs() < 1e-6);
    assert!((out[1] - (0.0 - IMAGENET_MEAN[1]) / IMAGENET_STD[1]).abs() < 1e-6);
    assert!((out[2] - (128.0 / 255.0 - IMAGENET_MEAN[2]) / IMAGENET_STD[2]).abs() < 1e-6);
}

#[test]
fn resize_is_identity_when_sizes_match() {
    let src: Vec<u8> = (0..(8 * 8 * 3)).map(|v| (v % 251) as u8).collect();
    let out = preprocess::resize_rgb8_pil(&src, 8, 8, 8, 8);
    assert_eq!(out, src);
}

#[test]
fn resize_downscale_is_bounded_and_antialiased() {
    // A black/white checkerboard must average to ~127 when downscaled a lot.
    let (sw, sh) = (64usize, 64usize);
    let mut src = vec![0u8; sw * sh * 3];
    for y in 0..sh {
        for x in 0..sw {
            let v = if (x + y) % 2 == 0 { 255 } else { 0 };
            for c in 0..3 {
                src[(y * sw + x) * 3 + c] = v;
            }
        }
    }
    let out = preprocess::resize_rgb8_pil(&src, sw, sh, 8, 8);
    let mean = out.iter().map(|&v| v as f32).sum::<f32>() / out.len() as f32;
    assert!((mean - 127.5).abs() < 6.0, "mean={mean}");
}

#[test]
fn resize_matches_reference_pipeline_when_available() {
    let img_path = "golden/photo_src.jpg";
    let golden_path = "golden/input_photo.npy";
    if !std::path::Path::new(img_path).exists() || !std::path::Path::new(golden_path).exists() {
        eprintln!("skipping: reference inputs not present");
        return;
    }
    let img = image::open(img_path).unwrap().to_rgb8();
    let (w, h) = (img.width() as usize, img.height() as usize);
    let resized = preprocess::resize_rgb8_pil(img.as_raw(), w, h, 1024, 1024);
    let norm = preprocess::normalize_nhwc(&resized, 1024, 1024);
    let nchw = preprocess::nhwc_to_nchw(&norm, 1024, 1024);
    let (_, golden) = npy::read_f32(golden_path).unwrap();
    assert_eq!(nchw.len(), golden.len());
    let mut max = 0f32;
    let mut mean = 0f64;
    for (a, b) in nchw.iter().zip(golden.iter()) {
        max = max.max((a - b).abs());
        mean += (a - b).abs() as f64;
    }
    mean /= nchw.len() as f64;
    eprintln!("preprocess vs torchvision (JPEG source): max={max:.4e} mean={mean:.4e}");
    // The resampler itself is bit-exact; the residual comes from the JPEG
    // decoder (zune-jpeg vs libjpeg-turbo), bounded by a few LSBs.
    assert!(mean < 3e-3, "mean abs diff too large: {mean}");
    assert!(max < 8e-2, "max abs diff too large: {max}");
}

#[test]
fn mask_helpers() {
    let m = Mask { width: 2, height: 2, data: vec![0.0, 0.4, 0.6, 1.0] };
    let g = m.to_gray8();
    assert_eq!(g, vec![0, 102, 153, 255]);
    let rgba = m.composite_rgba(&[10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120]);
    // Fully transparent pixels must not retain the background colour.
    assert_eq!(&rgba[0..4], &[0, 0, 0, 0]);
    assert_eq!(&rgba[12..16], &[100, 110, 120, 255]);
    let same = Mask { width: 2, height: 2, data: vec![0.1, 0.9, 0.9, 0.9] };
    assert!((m.iou(&same) - 2.0 / 3.0).abs() < 1e-6);
}

#[test]
fn safetensors_rejects_truncated_and_oob_offsets() {
    let dir = std::env::temp_dir().join("birefnet_st_test");
    std::fs::create_dir_all(&dir).unwrap();

    // 1. Header length exceeds file length
    let p1 = dir.join("trunc.safetensors");
    let mut bad1 = Vec::new();
    bad1.extend_from_slice(&(9999u64).to_le_bytes());
    bad1.extend_from_slice(b"{}");
    std::fs::write(&p1, &bad1).unwrap();
    assert!(birefnet_mlx::safetensors::SafeTensors::open(&p1).is_err());
    std::fs::remove_file(&p1).ok();

    // 2. Valid header JSON, out-of-bounds tensor data_offsets
    let p2 = dir.join("oob.safetensors");
    let hdr = br#"{"x":{"dtype":"F32","shape":[4],"data_offsets":[0,1024]}}"#;
    let mut bad2 = Vec::new();
    bad2.extend_from_slice(&(hdr.len() as u64).to_le_bytes());
    bad2.extend_from_slice(hdr);
    bad2.extend_from_slice(&[0u8; 16]);
    std::fs::write(&p2, &bad2).unwrap();
    assert!(birefnet_mlx::safetensors::SafeTensors::open(&p2).is_err());
    std::fs::remove_file(&p2).ok();
}

#[test]
fn npy_rejects_malformed_header() {
    let dir = std::env::temp_dir().join("birefnet_npy_bad_test");
    std::fs::create_dir_all(&dir).unwrap();
    let p = dir.join("bad.npy");
    let hdr = b"{'descr': '<f4', 'shape': bad}       \n";
    let mut bytes = Vec::new();
    bytes.extend_from_slice(b"\x93NUMPY\x01\x00");
    bytes.extend_from_slice(&(hdr.len() as u16).to_le_bytes());
    bytes.extend_from_slice(hdr);
    std::fs::write(&p, &bytes).unwrap();
    assert!(npy::read_f32(p.to_str().unwrap()).is_err());
    std::fs::remove_file(&p).ok();
}

#[test]
fn segmenter_rejects_invalid_input_size() {
    let err = birefnet_mlx::Segmenter::load(
        "/nonexistent",
        birefnet_mlx::Options::default().with_size(100),
    );
    assert!(matches!(err, Err(birefnet_mlx::Error::Invalid(_))));
}

#[test]
fn preprocess_plan_matches_unplanned_call() {
    let (sw, sh, dw, dh) = (64, 48, 32, 32);
    let src: Vec<u8> = (0..(sw * sh * 3)).map(|v| (v % 255) as u8).collect();
    let unplan = preprocess::preprocess_rgb_f16(&src, sw, sh, dw, dh, 2);

    let plan = preprocess::PreprocessPlan::new(sw, sh, dw, dh);
    let mut tmp = Vec::new();
    let mut planned = vec![half::f16::ZERO; dw * dh * 3];
    preprocess::preprocess_rgb_f16_into(&src, &plan, 2, &mut tmp, &mut planned);

    assert_eq!(unplan, planned);
}

#[test]
fn fused_resize_rgba_and_gray8_match_separate_pipeline() {
    let (sw, sh, dw, dh) = (32, 32, 64, 48);
    let mask: Vec<f32> = (0..(sw * sh)).map(|v| (v as f32) / (sw * sh) as f32).collect();
    let rgb: Vec<u8> = (0..(dw * dh * 3)).map(|v| (v % 250) as u8).collect();

    // 1. Separate pipeline
    let up_mask = preprocess::resize_mask(&mask, sw, sh, dw, dh);
    let m = Mask { width: dw, height: dh, data: up_mask.clone() };
    let expected_rgba = m.composite_rgba(&rgb);
    let expected_gray = m.to_gray8();

    // 2. Fused pipeline with ResizeMaskPlan
    let plan = preprocess::ResizeMaskPlan::new(sw, sh, dw, dh);
    let mut actual_rgba = vec![0u8; dw * dh * 4];
    preprocess::resize_mask_into_rgba(&mask, &plan, &rgb, &mut actual_rgba);
    assert_eq!(expected_rgba, actual_rgba);

    let mut actual_gray = vec![0u8; dw * dh];
    preprocess::resize_mask_into_gray8(&mask, &plan, &mut actual_gray);
    assert_eq!(expected_gray, actual_gray);

    let mut actual_f32 = vec![0f32; dw * dh];
    preprocess::resize_mask_into(&mask, &plan, &mut actual_f32);
    assert_eq!(up_mask, actual_f32);

    let mut actual_bgra = vec![0u8; dw * dh * 4];
    preprocess::resize_mask_into_bgra(&mask, &plan, &rgb, &mut actual_bgra);
    for (rgba_px, bgra_px) in expected_rgba
        .as_chunks::<4>()
        .0
        .iter()
        .zip(actual_bgra.as_chunks::<4>().0.iter())
    {
        assert_eq!([rgba_px[2], rgba_px[1], rgba_px[0], rgba_px[3]], *bgra_px);
    }
}

#[test]
fn preprocess_f16_same_size_fast_path_matches_normalize() {
    let (w, h) = (32, 32);
    let src: Vec<u8> = (0..(w * h * 3)).map(|v| (v % 253) as u8).collect();
    let expected = preprocess::normalize_nhwc(&src, w, h);
    let plan = preprocess::PreprocessPlan::new(w, h, w, h);
    let mut tmp = Vec::new();
    let mut scratch = Vec::new();
    let mut got = vec![half::f16::ZERO; w * h * 3];
    preprocess::preprocess_rgb_f16_with_scratch(&src, &plan, 2, &mut tmp, &mut scratch, &mut got);
    for (a, b) in expected.iter().zip(got.iter()) {
        assert_eq!(half::f16::from_f32(*a), *b);
    }
}

#[test]
fn preset_disable_resets_fast_flag() {
    let t = birefnet_mlx::Options::default().with_turbo(true).with_turbo(false);
    assert!(!t.fast);
    assert_eq!(t.stage2_blocks, None);

    let b = birefnet_mlx::Options::default().with_balanced(true).with_balanced(false);
    assert!(!b.fast);
    assert_eq!(b.stage2_blocks, None);
}

#[test]
fn preprocess_f32_preserves_full_precision() {
    let (sw, sh, dw, dh) = (32, 32, 32, 32);
    let src: Vec<u8> = (0..(sw * sh * 3)).map(|v| (v % 253) as u8).collect();
    let expected = preprocess::normalize_nhwc(&src, dw, dh);
    let plan = preprocess::PreprocessPlan::new(sw, sh, dw, dh);
    let mut tmp = Vec::new();
    let mut scratch = Vec::new();
    let mut got = vec![0f32; dw * dh * 3];
    preprocess::preprocess_rgb_f32_with_scratch(&src, &plan, 2, &mut tmp, &mut scratch, &mut got);
    for (a, b) in expected.iter().zip(got.iter()) {
        assert!((a - b).abs() < 1e-6, "{a} vs {b}");
    }
}

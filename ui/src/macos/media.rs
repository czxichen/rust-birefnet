//! Decode a local video file (or a still image) into RGB frames.

use std::path::Path;

use objc::runtime::Object;
use objc::{class, msg_send, sel, sel_impl};

use super::sys::*;
use crate::engine::RawFrame;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Rotation {
    Deg0,
    Deg90,
    Deg180,
    Deg270,
}

impl Rotation {
    fn from_transform(t: CGAffineTransform) -> Self {
        // Standard AVFoundation preferredTransform matrices:
        // 0°:   ( 1,  0,  0,  1)
        // 90°:  ( 0,  1, -1,  0)
        // 180°: (-1,  0,  0, -1)
        // 270°: ( 0, -1,  1,  0)
        if t.a.abs() < 0.5 && t.d.abs() < 0.5 {
            if t.b > 0.5 && t.c < -0.5 {
                Rotation::Deg90
            } else if t.b < -0.5 && t.c > 0.5 {
                Rotation::Deg270
            } else {
                Rotation::Deg0
            }
        } else if t.a < -0.5 && t.d < -0.5 {
            Rotation::Deg180
        } else {
            Rotation::Deg0
        }
    }
}

fn rotate_rgb(src: Vec<u8>, w: usize, h: usize, rot: Rotation) -> (Vec<u8>, usize, usize) {
    match rot {
        Rotation::Deg0 => (src, w, h),
        Rotation::Deg180 => {
            let mut out = vec![0u8; src.len()];
            let n = w * h;
            for i in 0..n {
                let dst = (n - 1 - i) * 3;
                let s = i * 3;
                out[dst] = src[s];
                out[dst + 1] = src[s + 1];
                out[dst + 2] = src[s + 2];
            }
            (out, w, h)
        }
        Rotation::Deg90 => {
            // (x, y) -> (h - 1 - y, x) in (h, w)
            let nw = h;
            let nh = w;
            let mut out = vec![0u8; src.len()];
            for y in 0..h {
                for x in 0..w {
                    let s = (y * w + x) * 3;
                    let nx = h - 1 - y;
                    let ny = x;
                    let d = (ny * nw + nx) * 3;
                    out[d] = src[s];
                    out[d + 1] = src[s + 1];
                    out[d + 2] = src[s + 2];
                }
            }
            (out, nw, nh)
        }
        Rotation::Deg270 => {
            // (x, y) -> (y, w - 1 - x) in (h, w)
            let nw = h;
            let nh = w;
            let mut out = vec![0u8; src.len()];
            for y in 0..h {
                for x in 0..w {
                    let s = (y * w + x) * 3;
                    let nx = y;
                    let ny = w - 1 - x;
                    let d = (ny * nw + nx) * 3;
                    out[d] = src[s];
                    out[d + 1] = src[s + 1];
                    out[d + 2] = src[s + 2];
                }
            }
            (out, nw, nh)
        }
    }
}

pub struct VideoReader {
    asset: *mut Object,
    reader: *mut Object,
    output: *mut Object,
    rotation: Rotation,
}

impl VideoReader {
    pub fn open(path: &Path) -> Result<Self, String> {
        unsafe {
            autoreleasepool(|| {
                let url = nsurl(path);
                let asset: *mut Object = msg_send![class!(AVURLAsset), alloc];
                let asset: *mut Object =
                    msg_send![asset, initWithURL: url options: std::ptr::null_mut::<Object>()];
                if asset.is_null() {
                    return Err(format!("无法读取视频文件: {}", path.display()));
                }

                let media_type = nsstring(AV_MEDIA_TYPE_VIDEO);
                let tracks: *mut Object = msg_send![asset, tracksWithMediaType: media_type];
                if tracks.is_null() {
                    let _: () = msg_send![asset, release];
                    return Err("视频中没有视频轨道".to_string());
                }
                let count: usize = msg_send![tracks, count];
                if count == 0 {
                    let _: () = msg_send![asset, release];
                    return Err("视频中没有视频轨道".to_string());
                }
                let track: *mut Object = msg_send![tracks, objectAtIndex: 0usize];
                let transform: CGAffineTransform = msg_send![track, preferredTransform];
                let rotation = Rotation::from_transform(transform);

                let mut err: *mut Object = std::ptr::null_mut();
                let reader: *mut Object = msg_send![class!(AVAssetReader), alloc];
                let reader: *mut Object = msg_send![reader, initWithAsset: asset error: &mut err];
                if reader.is_null() {
                    let _: () = msg_send![asset, release];
                    return Err(format!("无法打开视频解码器: {}", error_description(err)));
                }

                let settings = nsdictionary(&[(
                    nsstring(CV_PIXEL_FORMAT_KEY),
                    nsnumber_u32(K_CV_PIXEL_FORMAT_32_BGRA),
                )]);
                let output: *mut Object = msg_send![class!(AVAssetReaderTrackOutput), alloc];
                let output: *mut Object =
                    msg_send![output, initWithTrack: track outputSettings: settings];
                if output.is_null() {
                    let _: () = msg_send![reader, release];
                    let _: () = msg_send![asset, release];
                    return Err("无法创建视频解码输出".to_string());
                }
                let _: () = msg_send![output, setAlwaysCopiesSampleData: false];

                let added: bool = msg_send![reader, canAddOutput: output];
                if !added {
                    let _: () = msg_send![output, release];
                    let _: () = msg_send![reader, release];
                    let _: () = msg_send![asset, release];
                    return Err("视频解码器不接受该输出".to_string());
                }
                let _: () = msg_send![reader, addOutput: output];
                let started: bool = msg_send![reader, startReading];
                if !started {
                    let _: () = msg_send![output, release];
                    let _: () = msg_send![reader, release];
                    let _: () = msg_send![asset, release];
                    return Err("启动视频解码失败".to_string());
                }

                Ok(Self {
                    asset,
                    reader,
                    output,
                    rotation,
                })
            })
        }
    }

    /// Next frame, or `None` at end of stream.
    pub fn next_frame(&mut self) -> Option<RawFrame> {
        unsafe {
            autoreleasepool(|| {
                let sbuf: *mut Object = msg_send![self.output, copyNextSampleBuffer];
                if sbuf.is_null() {
                    return None;
                }
                let pb = CMSampleBufferGetImageBuffer(sbuf);
                let frame = if pb.is_null() {
                    None
                } else {
                    pixel_buffer_to_rgb(pb).map(|(rgb, w, h)| {
                        let (rgb, w, h) = rotate_rgb(rgb, w, h, self.rotation);
                        let pts = CMSampleBufferGetPresentationTimeStamp(sbuf);
                        let pts_ms = if pts.timescale > 0 {
                            pts.value * 1000 / pts.timescale as i64
                        } else {
                            0
                        };
                        RawFrame { rgb, w, h, pts_ms }
                    })
                };
                CFRelease(sbuf as *const std::ffi::c_void);
                frame
            })
        }
    }
}

impl Drop for VideoReader {
    fn drop(&mut self) {
        unsafe {
            let _: () = msg_send![self.output, release];
            let _: () = msg_send![self.reader, release];
            let _: () = msg_send![self.asset, release];
        }
    }
}

unsafe impl Send for VideoReader {}

pub fn load_image(path: &Path) -> Result<(Vec<u8>, usize, usize), String> {
    let img = image::open(path).map_err(|e| format!("无法读取图片 {}: {e}", path.display()))?;
    let rgb = img.to_rgb8();
    let (w, h) = (rgb.width() as usize, rgb.height() as usize);
    Ok((rgb.into_raw(), w, h))
}

/// List a directory of images in lexical order.
pub fn list_images(dir: &Path) -> Result<Vec<std::path::PathBuf>, String> {
    let mut files: Vec<_> = std::fs::read_dir(dir)
        .map_err(|e| format!("无法读取目录 {}: {e}", dir.display()))?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| {
            matches!(
                p.extension().and_then(|e| e.to_str()).map(|s| s.to_ascii_lowercase()).as_deref(),
                Some("png" | "jpg" | "jpeg" | "webp" | "bmp" | "tif" | "tiff")
            )
        })
        .collect();
    files.sort();
    if files.is_empty() {
        return Err(format!("目录中没有图片: {}", dir.display()));
    }
    Ok(files)
}

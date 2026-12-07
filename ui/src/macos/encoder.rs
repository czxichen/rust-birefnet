//! Minimal H.264 / QuickTime writer built on `AVAssetWriter`.
//!
//! Only the pieces needed to turn a sequence of BGRA frames into a `.mov` are
//! implemented; there is no audio track.

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use objc::runtime::{Object, Sel};
use objc::{class, msg_send, sel, sel_impl};

use super::sys::*;

extern "C" {
    #[link_name = "objc_msgSend"]
    fn objc_msg_send_raw();
}

type FnCMTimeArg = unsafe extern "C" fn(*mut Object, Sel, CMTime);
type FnPixelBufferAppend =
    unsafe extern "C" fn(*mut Object, Sel, *mut std::ffi::c_void, CMTime) -> bool;

pub struct VideoWriter {
    path: PathBuf,
    writer: *mut Object,
    input: *mut Object,
    adaptor: *mut Object,
    width: usize,
    height: usize,
    timescale: i32,
    finished: bool,
}

impl VideoWriter {
    pub fn new(
        path: impl Into<PathBuf>,
        width: usize,
        height: usize,
        fps: u32,
    ) -> Result<Self, String> {
        let path = path.into();
        if width == 0 || height == 0 || !width.is_multiple_of(2) || !height.is_multiple_of(2) {
            return Err(format!(
                "video dimensions must be positive and even, got {width}x{height}"
            ));
        }
        let timescale = (fps.max(1) * 600) as i32;
        // `AVAssetWriter` fails immediately if the target URL already exists on disk
        // (e.g. overwriting via the save dialog or re-running HQ export).
        if path.exists() {
            let _ = std::fs::remove_file(&path);
        }

        unsafe {
            autoreleasepool(|| {
                let url = nsurl(&path);
                let file_type = nsstring(AV_FILE_TYPE_QUICKTIME_MOVIE);
                let mut err: *mut Object = std::ptr::null_mut();

                let writer: *mut Object = msg_send![class!(AVAssetWriter), alloc];
                let writer: *mut Object =
                    msg_send![writer, initWithURL: url fileType: file_type error: &mut err];
                if writer.is_null() {
                    return Err(format!("AVAssetWriter init failed: {}", error_description(err)));
                }

                let settings = nsdictionary(&[
                    (nsstring(AV_VIDEO_CODEC_KEY), nsstring(AV_VIDEO_CODEC_H264)),
                    (nsstring(AV_VIDEO_WIDTH_KEY), nsnumber_i32(width as i32)),
                    (nsstring(AV_VIDEO_HEIGHT_KEY), nsnumber_i32(height as i32)),
                ]);
                let media_type = nsstring(AV_MEDIA_TYPE_VIDEO);

                let input: *mut Object = msg_send![class!(AVAssetWriterInput), alloc];
                let input: *mut Object =
                    msg_send![input, initWithMediaType: media_type outputSettings: settings];
                if input.is_null() {
                    let _: () = msg_send![writer, release];
                    return Err("AVAssetWriterInput init failed".to_string());
                }
                let _: () = msg_send![input, setExpectsMediaDataInRealTime: false];

                let pb_attrs = nsdictionary(&[
                    (
                        nsstring(CV_PIXEL_FORMAT_KEY),
                        nsnumber_u32(K_CV_PIXEL_FORMAT_32_BGRA),
                    ),
                    (nsstring("Width"), nsnumber_i32(width as i32)),
                    (nsstring("Height"), nsnumber_i32(height as i32)),
                ]);
                let adaptor: *mut Object =
                    msg_send![class!(AVAssetWriterInputPixelBufferAdaptor), alloc];
                let adaptor: *mut Object = msg_send![
                    adaptor,
                    initWithAssetWriterInput: input
                    sourcePixelBufferAttributes: pb_attrs
                ];

                let can_add: bool = msg_send![writer, canAddInput: input];
                if !can_add {
                    let _: () = msg_send![adaptor, release];
                    let _: () = msg_send![input, release];
                    let _: () = msg_send![writer, release];
                    return Err("AVAssetWriter rejected the video input".to_string());
                }
                let _: () = msg_send![writer, addInput: input];

                let started: bool = msg_send![writer, startWriting];
                if !started {
                    let e: *mut Object = msg_send![writer, error];
                    let msg = error_description(e);
                    let _: () = msg_send![adaptor, release];
                    let _: () = msg_send![input, release];
                    let _: () = msg_send![writer, release];
                    return Err(format!("AVAssetWriter startWriting failed: {msg}"));
                }
                let t = CMTimeMake(0, timescale);
                let start: FnCMTimeArg =
                    std::mem::transmute(objc_msg_send_raw as *const () as usize);
                start(writer, sel!(startSessionAtSourceTime:), t);

                Ok(Self {
                    path,
                    writer,
                    input,
                    adaptor,
                    width,
                    height,
                    timescale,
                    finished: false,
                })
            })
        }
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Append one tightly packed BGRA frame.
    pub fn push_bgra(&mut self, bgra: &[u8], pts_ms: i64) -> Result<(), String> {
        if bgra.len() != self.width * self.height * 4 {
            return Err(format!(
                "frame is {} bytes, expected {}x{}x4",
                bgra.len(),
                self.width,
                self.height
            ));
        }
        unsafe {
            autoreleasepool(|| {
                // The property's getter is `isReadyForMoreMediaData`; macOS 26+
                // raises an ObjC exception instead of returning NO when
                // appending before the input is ready.
                let deadline = Instant::now() + Duration::from_secs(15);
                loop {
                    let ready: bool = msg_send![self.input, isReadyForMoreMediaData];
                    if ready {
                        break;
                    }
                    if Instant::now() > deadline {
                        return Err("timed out waiting for the encoder".to_string());
                    }
                    std::thread::sleep(Duration::from_millis(2));
                }

                let mut pb: *mut std::ffi::c_void = std::ptr::null_mut();
                let pool: *mut std::ffi::c_void = msg_send![self.adaptor, pixelBufferPool];
                let mut status = if !pool.is_null() {
                    CVPixelBufferPoolCreatePixelBuffer(std::ptr::null(), pool, &mut pb)
                } else {
                    -1
                };
                if status != 0 || pb.is_null() {
                    status = CVPixelBufferCreate(
                        std::ptr::null(),
                        self.width,
                        self.height,
                        K_CV_PIXEL_FORMAT_32_BGRA,
                        std::ptr::null(),
                        &mut pb,
                    );
                }
                if status != 0 || pb.is_null() {
                    return Err(format!("CVPixelBufferCreate failed ({status})"));
                }
                if CVPixelBufferLockBaseAddress(pb, 0) != 0 {
                    CFRelease(pb as *const std::ffi::c_void);
                    return Err("CVPixelBufferLockBaseAddress failed".to_string());
                }
                let stride = CVPixelBufferGetBytesPerRow(pb);
                let row_bytes = self.width * 4;
                if stride < row_bytes {
                    CVPixelBufferUnlockBaseAddress(pb, 0);
                    CFRelease(pb as *const std::ffi::c_void);
                    return Err(format!(
                        "CVPixelBuffer stride ({stride}) smaller than row bytes ({row_bytes})"
                    ));
                }
                let base = CVPixelBufferGetBaseAddress(pb);
                if stride == row_bytes {
                    std::ptr::copy_nonoverlapping(bgra.as_ptr(), base, row_bytes * self.height);
                } else {
                    for y in 0..self.height {
                        std::ptr::copy_nonoverlapping(
                            bgra.as_ptr().add(y * row_bytes),
                            base.add(y * stride),
                            row_bytes,
                        );
                    }
                }
                CVPixelBufferUnlockBaseAddress(pb, 0);

                let time = CMTimeMake(pts_ms * self.timescale as i64 / 1000, self.timescale);
                let append: FnPixelBufferAppend =
                    std::mem::transmute(objc_msg_send_raw as *const () as usize);
                let ok = append(
                    self.adaptor,
                    sel!(appendPixelBuffer:withPresentationTime:),
                    pb,
                    time,
                );
                CFRelease(pb as *const std::ffi::c_void);
                if !ok {
                    let e: *mut Object = msg_send![self.writer, error];
                    return Err(format!("appendPixelBuffer failed: {}", error_description(e)));
                }
                Ok(())
            })
        }
    }

    /// Finalise the file.  Blocks until AVFoundation reports completion.
    pub fn finish(mut self) -> Result<PathBuf, String> {
        unsafe {
            let ok = autoreleasepool(|| {
                let _: () = msg_send![self.input, markAsFinished];
                let (tx, rx) = std::sync::mpsc::channel::<()>();
                let cb = block::ConcreteBlock::new(move || {
                    let _ = tx.send(());
                })
                .copy();
                let _: () = msg_send![
                    self.writer,
                    finishWritingWithCompletionHandler: &*cb as *const _ as *mut std::ffi::c_void
                ];
                let _ = rx.recv_timeout(Duration::from_secs(60));
                let status: i64 = msg_send![self.writer, status];
                if status == 2 {
                    Ok(())
                } else {
                    let e: *mut Object = msg_send![self.writer, error];
                    Err(format!(
                        "AVAssetWriter status {status}: {}",
                        error_description(e)
                    ))
                }
            });
            self.finished = true;
            ok?;
            Ok(std::mem::take(&mut self.path))
        }
    }
}

impl Drop for VideoWriter {
    fn drop(&mut self) {
        if self.adaptor.is_null() {
            return;
        }
        unsafe {
            if !self.finished {
                let _: () = msg_send![self.writer, cancelWriting];
            }
            let _: () = msg_send![self.adaptor, release];
            let _: () = msg_send![self.input, release];
            let _: () = msg_send![self.writer, release];
        }
    }
}

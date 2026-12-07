//! Thin Objective-C / CoreMedia / CoreVideo FFI helpers.
//!
//! Only the handful of AVFoundation entry points the app needs are declared
//! here.  Everything is macOS-only.

use std::ffi::CString;
use std::os::raw::c_void;

use objc::runtime::Object;
use objc::{class, msg_send, sel, sel_impl};

pub use objc::rc::autoreleasepool;

/// `CGAffineTransform` returned by `AVAssetTrack.preferredTransform`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct CGAffineTransform {
    pub a: f64,
    pub b: f64,
    pub c: f64,
    pub d: f64,
    pub tx: f64,
    pub ty: f64,
}

unsafe impl objc::Encode for CGAffineTransform {
    fn encode() -> objc::Encoding {
        unsafe { objc::Encoding::from_str("{CGAffineTransform=dddddd}") }
    }
}

/// `CMTime` has a stable layout; it is passed and returned by value.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct CMTime {
    pub value: i64,
    pub timescale: i32,
    pub flags: u32,
    pub epoch: i64,
}

pub const K_CV_PIXEL_FORMAT_32_BGRA: u32 = 0x4247_5241; // 'BGRA'
const K_CV_PIXEL_BUFFER_LOCK_READ_ONLY: u64 = 1;

/// AVFoundation string constants, spelled out so we do not depend on every
/// framework symbol being exported as a Rust `static`.
pub const AV_MEDIA_TYPE_VIDEO: &str = "vide";
pub const AV_FILE_TYPE_QUICKTIME_MOVIE: &str = "com.apple.quicktime-movie";
pub const AV_VIDEO_CODEC_H264: &str = "avc1";
pub const AV_VIDEO_CODEC_KEY: &str = "AVVideoCodecKey";
pub const AV_VIDEO_WIDTH_KEY: &str = "AVVideoWidthKey";
pub const AV_VIDEO_HEIGHT_KEY: &str = "AVVideoHeightKey";
pub const CV_PIXEL_FORMAT_KEY: &str = "PixelFormatType";

extern "C" {
    pub fn dispatch_queue_create(label: *const std::os::raw::c_char, attr: *const c_void) -> *mut c_void;
    pub fn dispatch_sync_f(
        queue: *mut c_void,
        context: *mut c_void,
        work: extern "C" fn(*mut c_void),
    );
    pub fn dispatch_release(object: *mut c_void);

    pub fn CMTimeMake(value: i64, timescale: i32) -> CMTime;

    pub fn CMSampleBufferGetImageBuffer(sbuf: *mut Object) -> *mut c_void;
    pub fn CMSampleBufferGetPresentationTimeStamp(sbuf: *mut Object) -> CMTime;

    pub fn CVPixelBufferLockBaseAddress(pb: *mut c_void, flags: u64) -> i32;
    pub fn CVPixelBufferUnlockBaseAddress(pb: *mut c_void, flags: u64) -> i32;
    pub fn CVPixelBufferGetBaseAddress(pb: *mut c_void) -> *mut u8;
    pub fn CVPixelBufferGetBytesPerRow(pb: *mut c_void) -> usize;
    fn CVPixelBufferGetWidth(pb: *mut c_void) -> usize;
    fn CVPixelBufferGetHeight(pb: *mut c_void) -> usize;
    fn CVPixelBufferGetPixelFormatType(pb: *mut c_void) -> u32;
    pub fn CVPixelBufferCreate(
        allocator: *const c_void,
        width: usize,
        height: usize,
        pixel_format: u32,
        attributes: *const c_void,
        out: *mut *mut c_void,
    ) -> i32;
    pub fn CVPixelBufferPoolCreatePixelBuffer(
        allocator: *const c_void,
        pool: *mut c_void,
        out: *mut *mut c_void,
    ) -> i32;

    pub fn CFRelease(cf: *const c_void);
}

/// `NSString` from a Rust string (autoreleased).
///
/// # Safety
/// Only valid on a thread with an active autorelease pool.
pub unsafe fn nsstring(s: &str) -> *mut Object {
    let c = CString::new(s).expect("interior NUL in string");
    msg_send![class!(NSString), stringWithUTF8String: c.as_ptr()]
}

/// `NSNumber` wrapping an `i32`.
///
/// # Safety
/// Only valid on a thread with an active autorelease pool.
pub unsafe fn nsnumber_i32(v: i32) -> *mut Object {
    msg_send![class!(NSNumber), numberWithInt: v]
}

/// `NSNumber` wrapping a `u32`.
///
/// # Safety
/// Only valid on a thread with an active autorelease pool.
pub unsafe fn nsnumber_u32(v: u32) -> *mut Object {
    msg_send![class!(NSNumber), numberWithUnsignedInt: v]
}

/// `NSURL` for a local filesystem path (autoreleased).
///
/// # Safety
/// Only valid on a thread with an active autorelease pool.
pub unsafe fn nsurl(path: &std::path::Path) -> *mut Object {
    let s = nsstring(&path.to_string_lossy());
    msg_send![class!(NSURL), fileURLWithPath: s]
}

/// Build an `NSDictionary` from `(key, value)` pairs (both already ObjC ids).
///
/// # Safety
/// Every key/value must be a valid, non-null ObjC object id and both stay
/// alive for the duration of the call.
pub unsafe fn nsdictionary(pairs: &[(*mut Object, *mut Object)]) -> *mut Object {
    let dict: *mut Object = msg_send![class!(NSMutableDictionary), dictionary];
    for (k, v) in pairs {
        let _: () = msg_send![dict, setObject: *v forKey: *k];
    }
    dict
}

/// Last Objective-C error message, if any (`NSError.localizedDescription`).
///
/// # Safety
/// `err` must be null or a valid `NSError` instance.
pub unsafe fn error_description(err: *mut Object) -> String {
    if err.is_null() {
        return String::new();
    }
    let desc: *mut Object = msg_send![err, localizedDescription];
    if desc.is_null() {
        return String::new();
    }
    let utf8: *const std::os::raw::c_char = msg_send![desc, UTF8String];
    if utf8.is_null() {
        return String::new();
    }
    std::ffi::CStr::from_ptr(utf8).to_string_lossy().into_owned()
}

/// Copy a BGRA `CVPixelBuffer` into a tightly packed RGB byte buffer.
///
/// Returns `None` when the buffer uses a pixel format we cannot read.
///
/// # Safety
/// `pb` must be a valid `CVPixelBufferRef`.
pub unsafe fn pixel_buffer_to_rgb(pb: *mut c_void) -> Option<(Vec<u8>, usize, usize)> {
    if CVPixelBufferGetPixelFormatType(pb) != K_CV_PIXEL_FORMAT_32_BGRA {
        return None;
    }
    if CVPixelBufferLockBaseAddress(pb, K_CV_PIXEL_BUFFER_LOCK_READ_ONLY) != 0 {
        return None;
    }
    let w = CVPixelBufferGetWidth(pb);
    let h = CVPixelBufferGetHeight(pb);
    let stride = CVPixelBufferGetBytesPerRow(pb);
    let base = CVPixelBufferGetBaseAddress(pb);
    if base.is_null() || w == 0 || h == 0 {
        CVPixelBufferUnlockBaseAddress(pb, K_CV_PIXEL_BUFFER_LOCK_READ_ONLY);
        return None;
    }
    let mut rgb = vec![0u8; w * h * 3];
    for y in 0..h {
        let row = base.add(y * stride);
        let out = &mut rgb[y * w * 3..(y + 1) * w * 3];
        for x in 0..w {
            let p = row.add(x * 4);
            out[x * 3] = *p.add(2); // R
            out[x * 3 + 1] = *p.add(1); // G
            out[x * 3 + 2] = *p; // B
        }
    }
    CVPixelBufferUnlockBaseAddress(pb, K_CV_PIXEL_BUFFER_LOCK_READ_ONLY);
    Some((rgb, w, h))
}

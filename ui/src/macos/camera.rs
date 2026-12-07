//! Live camera capture through `AVCaptureSession` + `AVCaptureVideoDataOutput`.

use std::ffi::c_void;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::SyncSender;
use std::sync::Arc;
use std::time::Duration;

use objc::declare::ClassDecl;
use objc::runtime::{Class, Object, Sel};
use objc::{class, msg_send, sel, sel_impl};

use super::sys::*;
use crate::engine::{RawFrame, SourceMsg};

struct Sink {
    tx: SyncSender<SourceMsg>,
    queued: Arc<AtomicUsize>,
}

struct SlotGuard<'a>(&'a AtomicUsize);

impl Drop for SlotGuard<'_> {
    fn drop(&mut self) {
        self.0.store(0, Ordering::Release);
    }
}

extern "C" fn did_output(
    this: &mut Object,
    _: Sel,
    _output: *mut Object,
    sample_buffer: *mut Object,
    _connection: *mut Object,
) {
    unsafe {
        let sink = *this.get_ivar::<usize>("sink") as *mut Sink;
        if sink.is_null() || sample_buffer.is_null() {
            return;
        }
        // Reserve the single slot BEFORE converting/sending so the consumer
        // cannot decrement `queued` before `fetch_add(1)` runs (which would
        // leave `queued == 1` forever and freeze the camera).
        if (*sink)
            .queued
            .compare_exchange(0, 1, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            return;
        }
        let guard = SlotGuard(&(*sink).queued);
        let pb = CMSampleBufferGetImageBuffer(sample_buffer);
        if pb.is_null() {
            return;
        }
        let Some((rgb, w, h)) = pixel_buffer_to_rgb(pb) else {
            return;
        };
        let pts = CMSampleBufferGetPresentationTimeStamp(sample_buffer);
        let pts_ms = if pts.timescale > 0 {
            pts.value * 1000 / pts.timescale as i64
        } else {
            0
        };
        if (*sink)
            .tx
            .try_send(SourceMsg::Frame(RawFrame { rgb, w, h, pts_ms }))
            .is_ok()
        {
            std::mem::forget(guard);
        }
    }
}

extern "C" fn noop_barrier(_ctx: *mut c_void) {}

pub struct Camera {
    session: *mut Object,
    output: *mut Object,
    input: *mut Object,
    delegate: *mut Object,
    queue: *mut c_void,
    sink: *mut Sink,
}

// The camera is created, used and dropped on the capture thread.
unsafe impl Send for Camera {}

impl Camera {
    pub fn start(tx: SyncSender<SourceMsg>, queued: Arc<AtomicUsize>) -> Result<Self, String> {
        unsafe {
            autoreleasepool(|| {
                let media_type = nsstring(AV_MEDIA_TYPE_VIDEO);

                let status: i64 = msg_send![
                    class!(AVCaptureDevice),
                    authorizationStatusForMediaType: media_type
                ];
                // 0=notDetermined 1=restricted 2=denied 3=authorized
                if status == 0 && !request_access(media_type) {
                    return Err(
                        "相机权限被拒绝。请在「系统设置 → 隐私与安全性 → 相机」中允许本应用访问相机。"
                            .to_string(),
                    );
                }
                if status == 2 || status == 1 {
                    return Err(
                        "相机权限被拒绝。请在「系统设置 → 隐私与安全性 → 相机」中允许本应用访问相机。"
                            .to_string(),
                    );
                }

                let device: *mut Object =
                    msg_send![class!(AVCaptureDevice), defaultDeviceWithMediaType: media_type];
                if device.is_null() {
                    return Err("没有找到可用的摄像头（请连接外接摄像头）。".to_string());
                }

                let mut err: *mut Object = std::ptr::null_mut();
                let input: *mut Object = msg_send![class!(AVCaptureDeviceInput), alloc];
                let input: *mut Object = msg_send![input, initWithDevice: device error: &mut err];
                if input.is_null() {
                    return Err(format!("无法打开摄像头: {}", error_description(err)));
                }

                let session: *mut Object = msg_send![class!(AVCaptureSession), alloc];
                let session: *mut Object = msg_send![session, init];

                let can_add_input: bool = msg_send![session, canAddInput: input];
                if !can_add_input {
                    let _: () = msg_send![input, release];
                    let _: () = msg_send![session, release];
                    return Err("摄像头输入不被 AVCaptureSession 接受".to_string());
                }
                let _: () = msg_send![session, addInput: input];

                let output: *mut Object = msg_send![class!(AVCaptureVideoDataOutput), alloc];
                let output: *mut Object = msg_send![output, init];
                let settings = nsdictionary(&[(
                    nsstring(CV_PIXEL_FORMAT_KEY),
                    nsnumber_u32(K_CV_PIXEL_FORMAT_32_BGRA),
                )]);
                let _: () = msg_send![output, setVideoSettings: settings];
                let _: () = msg_send![output, setAlwaysDiscardsLateVideoFrames: true];

                let sink = Box::into_raw(Box::new(Sink { tx, queued }));

                static DELEGATE_CLS: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
                let cls_ptr = *DELEGATE_CLS.get_or_init(|| {
                    let class_name = "BirefnetCaptureDelegate";
                    let cls = match ClassDecl::new(class_name, class!(NSObject)) {
                        Some(mut decl) => {
                            decl.add_ivar::<usize>("sink");
                            decl.add_method(
                                sel!(captureOutput:didOutputSampleBuffer:fromConnection:),
                                did_output
                                    as extern "C" fn(
                                        &mut Object,
                                        Sel,
                                        *mut Object,
                                        *mut Object,
                                        *mut Object,
                                    ),
                            );
                            decl.register()
                        }
                        None => Class::get(class_name).expect("capture delegate class"),
                    };
                    cls as *const Class as usize
                });
                let cls = &*(cls_ptr as *const Class);
                let delegate: *mut Object = msg_send![cls, new];
                (*delegate).set_ivar("sink", sink as usize);

                let queue = dispatch_queue_create(
                    c"birefnet.camera.capture".as_ptr(),
                    std::ptr::null(),
                );
                let _: () = msg_send![
                    output,
                    setSampleBufferDelegate: delegate
                    queue: queue
                ];

                let can_add_output: bool = msg_send![session, canAddOutput: output];
                if !can_add_output {
                    let _: () = msg_send![
                        output,
                        setSampleBufferDelegate: std::ptr::null_mut::<Object>()
                        queue: std::ptr::null_mut::<c_void>()
                    ];
                    let _: () = msg_send![output, release];
                    let _: () = msg_send![delegate, release];
                    let _: () = msg_send![input, release];
                    let _: () = msg_send![session, release];
                    dispatch_release(queue);
                    drop(Box::from_raw(sink));
                    return Err("摄像头输出不被 AVCaptureSession 接受".to_string());
                }
                let _: () = msg_send![session, addOutput: output];

                let _: () = msg_send![session, startRunning];

                Ok(Self {
                    session,
                    output,
                    input,
                    delegate,
                    queue,
                    sink,
                })
            })
        }
    }
}

unsafe fn request_access(media_type: *mut Object) -> bool {
    let (tx, rx) = std::sync::mpsc::channel::<bool>();
    let cb = block::ConcreteBlock::new(move |granted: bool| {
        let _ = tx.send(granted);
    })
    .copy();
    let _: () = msg_send![
        class!(AVCaptureDevice),
        requestAccessForMediaType: media_type
        completionHandler: &*cb as *const _ as *mut c_void
    ];
    rx.recv_timeout(Duration::from_secs(120)).unwrap_or(false)
}

impl Drop for Camera {
    fn drop(&mut self) {
        unsafe {
            let _: () = msg_send![self.session, stopRunning];
            let _: () = msg_send![
                self.output,
                setSampleBufferDelegate: std::ptr::null_mut::<Object>()
                queue: std::ptr::null_mut::<c_void>()
            ];
            // Wait for any in-flight `did_output` callback on the serial capture
            // queue to finish before freeing `self.sink` (prevents UAF).
            if !self.queue.is_null() {
                dispatch_sync_f(self.queue, std::ptr::null_mut(), noop_barrier);
                dispatch_release(self.queue);
            }
            let _: () = msg_send![self.output, release];
            let _: () = msg_send![self.input, release];
            let _: () = msg_send![self.delegate, release];
            let _: () = msg_send![self.session, release];
            if !self.sink.is_null() {
                drop(Box::from_raw(self.sink));
            }
        }
    }
}

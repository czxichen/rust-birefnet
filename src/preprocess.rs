//! Image preprocessing that matches the model's reference pipeline
//! (`torchvision.transforms.Resize((S,S))` -> `ToTensor` -> `Normalize`).
//!
//! `transforms.Resize` on a PIL image uses Pillow's *antialiased* bilinear
//! resampler (a triangle filter whose support is widened by the downscale
//! factor).  We reproduce that filter here so the Rust port sees the same
//! pixels as the PyTorch reference instead of a naive 2x2 bilinear sample.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex, OnceLock};

pub const IMAGENET_MEAN: [f32; 3] = [0.485, 0.456, 0.406];
pub const IMAGENET_STD: [f32; 3] = [0.229, 0.224, 0.225];

/// Precomputed `u8 -> half::f16` normalization LUT per RGB channel (768 bytes).
/// Avoids millions of per-pixel float divisions and software f32->f16 casts.
fn norm_f16_lut() -> &'static [[half::f16; 256]; 3] {
    static LUT: OnceLock<[[half::f16; 256]; 3]> = OnceLock::new();
    LUT.get_or_init(|| {
        let mut table = [[half::f16::ZERO; 256]; 3];
        for (c, chan_table) in table.iter_mut().enumerate() {
            for (v, slot) in chan_table.iter_mut().enumerate() {
                let f = v as f32 / 255.0;
                *slot = half::f16::from_f32((f - IMAGENET_MEAN[c]) / IMAGENET_STD[c]);
            }
        }
        table
    })
}

/// Precomputed `u8 -> f32` normalization LUT per RGB channel (3 KB).
/// Ensures full 32-bit mantissa precision when `Options::dtype == DType::F32`.
fn norm_f32_lut() -> &'static [[f32; 256]; 3] {
    static LUT: OnceLock<[[f32; 256]; 3]> = OnceLock::new();
    LUT.get_or_init(|| {
        let mut table = [[0.0f32; 256]; 3];
        for (c, chan_table) in table.iter_mut().enumerate() {
            for (v, slot) in chan_table.iter_mut().enumerate() {
                let f = v as f32 / 255.0;
                *slot = (f - IMAGENET_MEAN[c]) / IMAGENET_STD[c];
            }
        }
        table
    })
}

// ---------------------------------------------------------------------------
// Persistent lightweight thread pool (eliminates per-frame OS thread churn)
// ---------------------------------------------------------------------------

struct Job {
    /// Type-erased `&(dyn Fn(usize) + Sync)` valid until all workers report done.
    func: *const (),
    call: unsafe fn(*const (), usize),
    n_tasks: usize,
    next_task: AtomicUsize,
    aborted: AtomicBool,
    panic: Mutex<Option<Box<dyn std::any::Any + Send>>>,
}

unsafe impl Send for Job {}
unsafe impl Sync for Job {}

struct PoolState {
    epoch: u64,
    job: *const Job,
    done_workers: usize,
}

unsafe impl Send for PoolState {}

struct ThreadPool {
    state: Mutex<PoolState>,
    cv_work: Condvar,
    cv_done: Condvar,
    /// Serialises callers so at most one parallel_for runs on the pool at a time.
    call_lock: Mutex<()>,
    num_threads: usize,
    num_workers: usize,
}

unsafe impl Sync for ThreadPool {}

impl ThreadPool {
    fn global() -> &'static Self {
        static POOL: OnceLock<&'static ThreadPool> = OnceLock::new();
        POOL.get_or_init(|| {
            let n = std::thread::available_parallelism()
                .map(|v| v.get())
                .unwrap_or(4)
                .clamp(1, 8);
            let pool: &'static mut ThreadPool = Box::leak(Box::new(ThreadPool {
                state: Mutex::new(PoolState {
                    epoch: 0,
                    job: std::ptr::null(),
                    done_workers: 0,
                }),
                cv_work: Condvar::new(),
                cv_done: Condvar::new(),
                call_lock: Mutex::new(()),
                num_threads: n,
                num_workers: 0,
            }));
            // Spawn n - 1 background workers; the calling thread acts as worker 0.
            // Count only actually spawned threads so a spawn failure cannot deadlock.
            let mut spawned = 0usize;
            let pool_ref: &'static ThreadPool = pool;
            let mut handles_started = 0usize;
            for idx in 1..n {
                let p: &'static ThreadPool = pool_ref;
                if std::thread::Builder::new()
                    .name(format!("birefnet-pre-{idx}"))
                    .spawn(move || p.worker_loop())
                    .is_ok()
                {
                    spawned += 1;
                }
                handles_started += 1;
            }
            let _ = handles_started;
            // Safety: workers are blocked on `epoch == 0` until `parallel_for` runs
            // after `get_or_init` completes, and we only mutate `num_workers` here
            // before publishing `&'static ThreadPool`.
            let pool_ptr = pool_ref as *const ThreadPool as *mut ThreadPool;
            unsafe {
                (*pool_ptr).num_workers = spawned;
                (*pool_ptr).num_threads = spawned + 1;
            }
            pool_ref
        })
    }

    fn worker_loop(&self) {
        let mut last_epoch = 0u64;
        loop {
            let job_ptr = {
                let mut st = self.state.lock().unwrap();
                while st.epoch == last_epoch {
                    st = self.cv_work.wait(st).unwrap();
                }
                last_epoch = st.epoch;
                st.job
            };
            if !job_ptr.is_null() {
                unsafe {
                    self.run_tasks(&*job_ptr);
                }
            }
            let mut st = self.state.lock().unwrap();
            st.done_workers += 1;
            if st.done_workers == self.num_workers {
                self.cv_done.notify_one();
            }
        }
    }

    unsafe fn run_tasks(&self, job: &Job) {
        loop {
            if job.aborted.load(Ordering::Acquire) {
                break;
            }
            let idx = job.next_task.fetch_add(1, Ordering::Relaxed);
            if idx >= job.n_tasks {
                break;
            }
            if let Err(payload) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                (job.call)(job.func, idx);
            })) {
                job.aborted.store(true, Ordering::Release);
                let mut slot = job.panic.lock().unwrap_or_else(|e| e.into_inner());
                if slot.is_none() {
                    *slot = Some(payload);
                }
                break;
            }
        }
    }

    fn parallel_for<F: Fn(usize) + Sync>(&self, n_tasks: usize, max_threads: usize, f: &F) {
        if n_tasks <= 1 || max_threads <= 1 || self.num_workers == 0 {
            for i in 0..n_tasks {
                f(i);
            }
            return;
        }
        let _call_guard = self.call_lock.lock().unwrap_or_else(|e| e.into_inner());

        unsafe fn trampoline<F: Fn(usize) + Sync>(ptr: *const (), idx: usize) {
            let f = &*(ptr as *const F);
            f(idx);
        }

        let job = Job {
            func: (f as *const F) as *const (),
            call: trampoline::<F>,
            n_tasks,
            next_task: AtomicUsize::new(0),
            aborted: AtomicBool::new(false),
            panic: Mutex::new(None),
        };
        let job_ptr: *const Job = &job;

        {
            let mut st = self.state.lock().unwrap();
            st.job = job_ptr;
            st.done_workers = 0;
            st.epoch = st.epoch.wrapping_add(1);
            self.cv_work.notify_all();
        }

        // Calling thread participates in executing tasks.
        unsafe {
            self.run_tasks(&job);
        }

        // Wait until EVERY background worker has exited `run_tasks` before
        // `job` and `f` can be dropped.
        {
            let mut st = self.state.lock().unwrap();
            while st.done_workers < self.num_workers {
                st = self.cv_done.wait(st).unwrap();
            }
            st.job = std::ptr::null();
        }

        if let Some(payload) = job.panic.into_inner().unwrap_or_else(|e| e.into_inner()) {
            std::panic::resume_unwind(payload);
        }
    }
}

/// Wrapper for sending disjoint slice pointers into parallel tasks.
#[derive(Clone, Copy)]
struct SyncMutPtr<T>(*mut T);
unsafe impl<T: Send> Sync for SyncMutPtr<T> {}
unsafe impl<T: Send> Send for SyncMutPtr<T> {}

impl<T> SyncMutPtr<T> {
    #[inline]
    #[allow(clippy::mut_from_ref)]
    unsafe fn slice_mut(&self, offset: usize, len: usize) -> &mut [T] {
        std::slice::from_raw_parts_mut(self.0.add(offset), len)
    }
}

/// Pillow's fixed-point precision for 8-bit resampling (`Resample.c`).
/// Max sum of positive Q22 taps * 255 + 2^21 is ~1.073e9 < i32::MAX, so `i32`
/// accumulators are exact while halving L1 footprint and doubling NEON width.
const PRECISION_BITS: i32 = 22;
const ROUND_TERM: i32 = 1 << (PRECISION_BITS - 1);

/// Pillow's bilinear (triangle) filter, support 1.0.
fn bilinear_filter(x: f64) -> f64 {
    let x = x.abs();
    if x < 1.0 {
        1.0 - x
    } else {
        0.0
    }
}

/// One axis of Pillow's `precompute_coeffs` + `normalize_coeffs_8bpc`:
/// returns `(first_tap, taps_as_int32_coefficients)` per output index.
fn pillow_plan(in_size: usize, out_size: usize) -> Vec<(usize, Vec<i32>)> {
    let scale = in_size as f64 / out_size as f64;
    let filterscale = scale.max(1.0);
    let support = filterscale; // bilinear support == 1.0
    let mut plan = Vec::with_capacity(out_size);
    for xx in 0..out_size {
        let center = (xx as f64 + 0.5) * scale;
        let ss = 1.0 / filterscale;
        // Pillow rounds these with C truncation towards zero.
        let mut xmin = (center - support + 0.5) as i64;
        if xmin < 0 {
            xmin = 0;
        }
        let mut xmax = (center + support + 0.5) as i64;
        if xmax > in_size as i64 {
            xmax = in_size as i64;
        }
        let n = (xmax - xmin).max(0) as usize;
        let mut k = Vec::with_capacity(n);
        let mut ww = 0.0;
        for x in 0..n {
            let w = bilinear_filter((x as f64 + xmin as f64 - center + 0.5) * ss);
            k.push(w);
            ww += w;
        }
        if ww != 0.0 {
            for slot in &mut k {
                *slot /= ww;
            }
        }
        // normalize_coeffs_8bpc: round half away from zero onto Q22.
        let mut coeffs: Vec<i32> = Vec::with_capacity(n);
        for &v in &k {
            let scaled = v * (1i64 << PRECISION_BITS) as f64;
            let c = if scaled < 0.0 {
                (scaled - 0.5) as i64
            } else {
                (scaled + 0.5) as i64
            };
            coeffs.push(c as i32);
        }
        plan.push((xmin as usize, coeffs));
    }
    plan
}

#[inline]
fn clip8(acc: i32) -> u8 {
    let v = acc >> PRECISION_BITS;
    v.clamp(0, 255) as u8
}

/// Bit-exact reimplementation of Pillow's antialiased bilinear 8-bit
/// resampler (`ImagingResampleHorizontal_8bpc` / `_Vertical_8bpc`), which is
/// what `torchvision.transforms.Resize` calls for PIL inputs.
///
/// Returns interleaved RGB8.
pub fn resize_rgb8_pil(src: &[u8], sw: usize, sh: usize, dw: usize, dh: usize) -> Vec<u8> {
    assert_eq!(src.len(), sw * sh * 3);
    if sw == dw && sh == dh {
        return src.to_vec();
    }
    let hplan = pillow_plan(sw, dw);
    let vplan = pillow_plan(sh, dh);
    // horizontal pass, 8-bit intermediate (Pillow round-trips through uint8)
    let mut tmp = vec![0u8; sh * dw * 3];
    for y in 0..sh {
        let row = &src[y * sw * 3..(y + 1) * sw * 3];
        for (x, (xmin, coeffs)) in hplan.iter().enumerate() {
            let mut acc = [ROUND_TERM; 3];
            for (i, &c) in coeffs.iter().enumerate() {
                let p = &row[(*xmin + i) * 3..(*xmin + i) * 3 + 3];
                acc[0] += p[0] as i32 * c;
                acc[1] += p[1] as i32 * c;
                acc[2] += p[2] as i32 * c;
            }
            let o = (y * dw + x) * 3;
            tmp[o] = clip8(acc[0]);
            tmp[o + 1] = clip8(acc[1]);
            tmp[o + 2] = clip8(acc[2]);
        }
    }
    // vertical pass
    let mut out = vec![0u8; dw * dh * 3];
    for (y, (ymin, coeffs)) in vplan.iter().enumerate() {
        for x in 0..dw {
            let mut acc = [ROUND_TERM; 3];
            for (i, &c) in coeffs.iter().enumerate() {
                let p = ((*ymin + i) * dw + x) * 3;
                acc[0] += tmp[p] as i32 * c;
                acc[1] += tmp[p + 1] as i32 * c;
                acc[2] += tmp[p + 2] as i32 * c;
            }
            let o = (y * dw + x) * 3;
            out[o] = clip8(acc[0]);
            out[o + 1] = clip8(acc[1]);
            out[o + 2] = clip8(acc[2]);
        }
    }
    out
}

/// Precomputed filtering plan for resizing and normalizing RGB images.
///
/// Can be reused across consecutive frames with the same dimensions to avoid
/// recomputing filter coefficients and memory allocations.
#[derive(Clone, Debug)]
pub struct PreprocessPlan {
    pub sw: usize,
    pub sh: usize,
    pub dw: usize,
    pub dh: usize,
    hplan: Vec<(usize, Vec<i32>)>,
    vplan: Vec<(usize, Vec<i32>)>,
}

impl PreprocessPlan {
    pub fn new(sw: usize, sh: usize, dw: usize, dh: usize) -> Self {
        let hplan = pillow_plan(sw, dw);
        let vplan = pillow_plan(sh, dh);
        Self { sw, sh, dw, dh, hplan, vplan }
    }
}

/// Precomputed sampling plan for single-channel mask bilinear resize.
#[derive(Clone, Debug)]
pub struct ResizeMaskPlan {
    pub sw: usize,
    pub sh: usize,
    pub dw: usize,
    pub dh: usize,
    x_lut: Vec<(u32, u32, f32)>,
    ys: Vec<f32>,
}

impl ResizeMaskPlan {
    pub fn new(sw: usize, sh: usize, dw: usize, dh: usize) -> Self {
        let x_lut: Vec<(u32, u32, f32)> = (0..dw)
            .map(|x| {
                let fx = ((x as f32 + 0.5) * sw as f32 / dw as f32 - 0.5).max(0.0);
                let x0 = fx.floor() as usize;
                let x1 = (x0 + 1).min(sw - 1);
                let wx = fx - x0 as f32;
                (x0 as u32, x1 as u32, wx)
            })
            .collect();
        let ys: Vec<f32> = (0..dh)
            .map(|y| ((y as f32 + 0.5) * sh as f32 / dh as f32 - 0.5).max(0.0))
            .collect();
        Self { sw, sh, dw, dh, x_lut, ys }
    }
}

fn resize_horizontal_into(
    src: &[u8],
    plan: &PreprocessPlan,
    threads: usize,
    tmp_slice: &mut [u8],
) {
    let (sw, sh, dw) = (plan.sw, plan.sh, plan.dw);
    let pool = ThreadPool::global();
    let nth = threads.max(1).min(sh.max(1));
    let per = sh.div_ceil(nth);
    let n_chunks = sh.div_ceil(per);
    let tmp_ptr = SyncMutPtr(tmp_slice.as_mut_ptr());
    let hplan = &plan.hplan;
    pool.parallel_for(n_chunks, nth, &|ci| {
        let y_start = ci * per;
        let y_end = (y_start + per).min(sh);
        for y in y_start..y_end {
            let row = &src[y * sw * 3..(y + 1) * sw * 3];
            let out_row = unsafe { tmp_ptr.slice_mut(y * dw * 3, dw * 3) };
            for (x, (xmin, coeffs)) in hplan.iter().enumerate() {
                let mut acc = [ROUND_TERM; 3];
                let base = *xmin * 3;
                for (i, &c) in coeffs.iter().enumerate() {
                    let p = &row[base + i * 3..base + i * 3 + 3];
                    acc[0] += p[0] as i32 * c;
                    acc[1] += p[1] as i32 * c;
                    acc[2] += p[2] as i32 * c;
                }
                let o = x * 3;
                out_row[o] = clip8(acc[0]);
                out_row[o + 1] = clip8(acc[1]);
                out_row[o + 2] = clip8(acc[2]);
            }
        }
    });
}

fn direct_norm_rows<T: Copy + Send + Sync>(
    src: &[u8],
    sw: usize,
    sh: usize,
    threads: usize,
    lut: &[[T; 256]; 3],
    out: &mut [T],
) {
    let row_len = sw * 3;
    let pool = ThreadPool::global();
    let nth = threads.max(1).min(sh.max(1));
    let per = sh.div_ceil(nth);
    let n_chunks = sh.div_ceil(per);
    let out_ptr = SyncMutPtr(out.as_mut_ptr());
    pool.parallel_for(n_chunks, nth, &|ci| {
        let y_start = ci * per;
        let y_end = (y_start + per).min(sh);
        for y in y_start..y_end {
            let src_row = &src[y * row_len..(y + 1) * row_len];
            let out_row = unsafe { out_ptr.slice_mut(y * row_len, row_len) };
            for (out_px, src_px) in out_row.chunks_exact_mut(3).zip(src_row.chunks_exact(3)) {
                out_px[0] = lut[0][src_px[0] as usize];
                out_px[1] = lut[1][src_px[1] as usize];
                out_px[2] = lut[2][src_px[2] as usize];
            }
        }
    });
}

/// Fused `Resize` + `ToTensor` + `Normalize` + fp16 cast using caller-owned
/// `tmp` (`sh*dw*3`) and `row_acc_scratch` (`n_chunks*dw*3`), guaranteeing
/// zero heap allocations per frame.
pub fn preprocess_rgb_f16_with_scratch(
    src: &[u8],
    plan: &PreprocessPlan,
    threads: usize,
    tmp: &mut Vec<u8>,
    row_acc_scratch: &mut Vec<i32>,
    out: &mut [half::f16],
) {
    let (sw, sh, dw, dh) = (plan.sw, plan.sh, plan.dw, plan.dh);
    assert_eq!(src.len(), sw * sh * 3);
    assert_eq!(out.len(), dw * dh * 3);
    if sw == dw && sh == dh {
        direct_norm_rows(src, sw, sh, threads, norm_f16_lut(), out);
        return;
    }
    let tmp_len = sh * dw * 3;
    if tmp.len() < tmp_len {
        tmp.resize(tmp_len, 0);
    }
    let tmp_slice = &mut tmp[..tmp_len];
    resize_horizontal_into(src, plan, threads, tmp_slice);

    let pool = ThreadPool::global();
    let nth = threads.max(1).min(dh.max(1));
    let per = dh.div_ceil(nth);
    let n_chunks = dh.div_ceil(per);
    let row_bytes = dw * 3;
    let scratch_len = n_chunks * row_bytes;
    if row_acc_scratch.len() < scratch_len {
        row_acc_scratch.resize(scratch_len, 0);
    }
    let scratch_ptr = SyncMutPtr(row_acc_scratch.as_mut_ptr());
    let out_ptr = SyncMutPtr(out.as_mut_ptr());
    let vplan = &plan.vplan;
    let tmp_ro: &[u8] = tmp_slice;
    let lut = norm_f16_lut();
    pool.parallel_for(n_chunks, nth, &|ci| {
        let y_start = ci * per;
        let y_end = (y_start + per).min(dh);
        let row_acc = unsafe { scratch_ptr.slice_mut(ci * row_bytes, row_bytes) };
        for (y, (ymin, coeffs)) in vplan.iter().enumerate().take(y_end).skip(y_start) {
            row_acc.fill(ROUND_TERM);
            for (i, &c) in coeffs.iter().enumerate() {
                let src_row = &tmp_ro[(*ymin + i) * row_bytes..(*ymin + i + 1) * row_bytes];
                for (a, &px) in row_acc.iter_mut().zip(src_row.iter()) {
                    *a += px as i32 * c;
                }
            }
            let out_row = unsafe { out_ptr.slice_mut(y * row_bytes, row_bytes) };
            for (out_px, acc_px) in out_row.chunks_exact_mut(3).zip(row_acc.chunks_exact(3)) {
                out_px[0] = lut[0][clip8(acc_px[0]) as usize];
                out_px[1] = lut[1][clip8(acc_px[1]) as usize];
                out_px[2] = lut[2][clip8(acc_px[2]) as usize];
            }
        }
    });
}

/// Fused `Resize` + `ToTensor` + `Normalize` directly into `f32` (no fp16
/// quantization loss when running in `DType::F32` mode).
pub fn preprocess_rgb_f32_with_scratch(
    src: &[u8],
    plan: &PreprocessPlan,
    threads: usize,
    tmp: &mut Vec<u8>,
    row_acc_scratch: &mut Vec<i32>,
    out: &mut [f32],
) {
    let (sw, sh, dw, dh) = (plan.sw, plan.sh, plan.dw, plan.dh);
    assert_eq!(src.len(), sw * sh * 3);
    assert_eq!(out.len(), dw * dh * 3);
    if sw == dw && sh == dh {
        direct_norm_rows(src, sw, sh, threads, norm_f32_lut(), out);
        return;
    }
    let tmp_len = sh * dw * 3;
    if tmp.len() < tmp_len {
        tmp.resize(tmp_len, 0);
    }
    let tmp_slice = &mut tmp[..tmp_len];
    resize_horizontal_into(src, plan, threads, tmp_slice);

    let pool = ThreadPool::global();
    let nth = threads.max(1).min(dh.max(1));
    let per = dh.div_ceil(nth);
    let n_chunks = dh.div_ceil(per);
    let row_bytes = dw * 3;
    let scratch_len = n_chunks * row_bytes;
    if row_acc_scratch.len() < scratch_len {
        row_acc_scratch.resize(scratch_len, 0);
    }
    let scratch_ptr = SyncMutPtr(row_acc_scratch.as_mut_ptr());
    let out_ptr = SyncMutPtr(out.as_mut_ptr());
    let vplan = &plan.vplan;
    let tmp_ro: &[u8] = tmp_slice;
    let lut = norm_f32_lut();
    pool.parallel_for(n_chunks, nth, &|ci| {
        let y_start = ci * per;
        let y_end = (y_start + per).min(dh);
        let row_acc = unsafe { scratch_ptr.slice_mut(ci * row_bytes, row_bytes) };
        for (y, (ymin, coeffs)) in vplan.iter().enumerate().take(y_end).skip(y_start) {
            row_acc.fill(ROUND_TERM);
            for (i, &c) in coeffs.iter().enumerate() {
                let src_row = &tmp_ro[(*ymin + i) * row_bytes..(*ymin + i + 1) * row_bytes];
                for (a, &px) in row_acc.iter_mut().zip(src_row.iter()) {
                    *a += px as i32 * c;
                }
            }
            let out_row = unsafe { out_ptr.slice_mut(y * row_bytes, row_bytes) };
            for (out_px, acc_px) in out_row.chunks_exact_mut(3).zip(row_acc.chunks_exact(3)) {
                out_px[0] = lut[0][clip8(acc_px[0]) as usize];
                out_px[1] = lut[1][clip8(acc_px[1]) as usize];
                out_px[2] = lut[2][clip8(acc_px[2]) as usize];
            }
        }
    });
}

/// Fused `Resize` + `ToTensor` + `Normalize` + fp16 cast, into pre-allocated buffers.
pub fn preprocess_rgb_f16_into(
    src: &[u8],
    plan: &PreprocessPlan,
    threads: usize,
    tmp: &mut Vec<u8>,
    out: &mut [half::f16],
) {
    let mut scratch = Vec::new();
    preprocess_rgb_f16_with_scratch(src, plan, threads, tmp, &mut scratch, out);
}

/// Fused `Resize` + `ToTensor` + `Normalize` + fp16 cast, parallelised over
/// rows.
pub fn preprocess_rgb_f16(
    src: &[u8],
    sw: usize,
    sh: usize,
    dw: usize,
    dh: usize,
    threads: usize,
) -> Vec<half::f16> {
    let plan = PreprocessPlan::new(sw, sh, dw, dh);
    let mut tmp = Vec::new();
    let mut out = vec![half::f16::ZERO; dw * dh * 3];
    preprocess_rgb_f16_into(src, &plan, threads, &mut tmp, &mut out);
    out
}

/// `ToTensor` + `Normalize` for interleaved RGB8, producing NHWC `f32` (the
/// layout the network uses internally).
pub fn normalize_nhwc(rgb: &[u8], w: usize, h: usize) -> Vec<f32> {
    assert_eq!(rgb.len(), w * h * 3);
    let mut out = vec![0f32; w * h * 3];
    for i in 0..w * h {
        for c in 0..3 {
            let v = rgb[i * 3 + c] as f32 / 255.0;
            out[i * 3 + c] = (v - IMAGENET_MEAN[c]) / IMAGENET_STD[c];
        }
    }
    out
}

/// NHWC normalized -> NCHW (for reference comparisons).
pub fn nhwc_to_nchw(x: &[f32], h: usize, w: usize) -> Vec<f32> {
    let mut out = vec![0f32; 3 * h * w];
    for y in 0..h {
        for x_ in 0..w {
            for c in 0..3 {
                out[(c * h + y) * w + x_] = x[(y * w + x_) * 3 + c];
            }
        }
    }
    out
}

/// Bilinear resize of a single-channel f32 mask into a pre-allocated buffer.
pub fn resize_mask_into(src: &[f32], plan: &ResizeMaskPlan, out: &mut [f32]) {
    assert_eq!(src.len(), plan.sw * plan.sh);
    assert_eq!(out.len(), plan.dw * plan.dh);
    if plan.sw == plan.dw && plan.sh == plan.dh {
        out.copy_from_slice(src);
        return;
    }
    let (sw, sh, dw, dh) = (plan.sw, plan.sh, plan.dw, plan.dh);
    let pool = ThreadPool::global();
    let nth = pool.num_threads.min(dh.max(1));
    let per = dh.div_ceil(nth);
    let n_chunks = dh.div_ceil(per);
    let out_ptr = SyncMutPtr(out.as_mut_ptr());
    let x_lut = &plan.x_lut;
    let ys = &plan.ys;
    pool.parallel_for(n_chunks, nth, &|ci| {
        let y_start = ci * per;
        let y_end = (y_start + per).min(dh);
        for (oy, &fy) in ys.iter().enumerate().take(y_end).skip(y_start) {
            let out_row = unsafe { out_ptr.slice_mut(oy * dw, dw) };
            let y0 = fy.floor() as usize;
            let y1 = (y0 + 1).min(sh - 1);
            let wy = fy - y0 as f32;
            let row0 = &src[y0 * sw..(y0 + 1) * sw];
            let row1 = &src[y1 * sw..(y1 + 1) * sw];
            let one_minus_wy = 1.0 - wy;
            for (ox, &(x0, x1, wx)) in x_lut.iter().enumerate() {
                let (x0, x1) = (x0 as usize, x1 as usize);
                let top = row0[x0] * (1.0 - wx) + row0[x1] * wx;
                let bot = row1[x0] * (1.0 - wx) + row1[x1] * wx;
                out_row[ox] = top * one_minus_wy + bot * wy;
            }
        }
    });
}

fn resize_mask_into_4ch<const BGRA: bool>(
    src_mask: &[f32],
    plan: &ResizeMaskPlan,
    src_rgb: &[u8],
    out_4ch: &mut [u8],
) {
    let (sw, sh, dw, dh) = (plan.sw, plan.sh, plan.dw, plan.dh);
    assert_eq!(src_mask.len(), sw * sh);
    assert_eq!(src_rgb.len(), dw * dh * 3);
    assert_eq!(out_4ch.len(), dw * dh * 4);
    let pool = ThreadPool::global();
    let nth = pool.num_threads.min(dh.max(1));
    let per = dh.div_ceil(nth);
    let n_chunks = dh.div_ceil(per);
    let out_ptr = SyncMutPtr(out_4ch.as_mut_ptr());
    let x_lut = &plan.x_lut;
    let ys = &plan.ys;
    pool.parallel_for(n_chunks, nth, &|ci| {
        let y_start = ci * per;
        let y_end = (y_start + per).min(dh);
        for oy in y_start..y_end {
            let out_row = unsafe { out_ptr.slice_mut(oy * dw * 4, dw * 4) };
            let rgb_row = &src_rgb[oy * dw * 3..(oy + 1) * dw * 3];
            let fy = ys[oy];
            let y0 = fy.floor() as usize;
            let y1 = (y0 + 1).min(sh - 1);
            let wy = fy - y0 as f32;
            let row0 = &src_mask[y0 * sw..(y0 + 1) * sw];
            let row1 = &src_mask[y1 * sw..(y1 + 1) * sw];
            let one_minus_wy = 1.0 - wy;
            for (ox, &(x0, x1, wx)) in x_lut.iter().enumerate() {
                let (x0, x1) = (x0 as usize, x1 as usize);
                let top = row0[x0] * (1.0 - wx) + row0[x1] * wx;
                let bot = row1[x0] * (1.0 - wx) + row1[x1] * wx;
                let alpha_f = (top * one_minus_wy + bot * wy).clamp(0.0, 1.0);
                let alpha_u8 = (alpha_f * 255.0 + 0.5) as u8;
                let o = ox * 4;
                let i = ox * 3;
                // Branchless canonical (0,0,0,0) for fully transparent pixels:
                // avoids silhouette branch mispredictions on 1080p/4K frames.
                let keep = if alpha_u8 != 0 { 0xFFu8 } else { 0u8 };
                if BGRA {
                    out_row[o] = rgb_row[i + 2] & keep;
                    out_row[o + 1] = rgb_row[i + 1] & keep;
                    out_row[o + 2] = rgb_row[i] & keep;
                } else {
                    out_row[o] = rgb_row[i] & keep;
                    out_row[o + 1] = rgb_row[i + 1] & keep;
                    out_row[o + 2] = rgb_row[i + 2] & keep;
                }
                out_row[o + 3] = alpha_u8;
            }
        }
    });
}

/// Bilinear resize of mask directly fused into an RGBA composite with the
/// mask in the alpha channel, without allocating intermediate full-res f32 buffers.
pub fn resize_mask_into_rgba(
    src_mask: &[f32],
    plan: &ResizeMaskPlan,
    src_rgb: &[u8],
    out_rgba: &mut [u8],
) {
    resize_mask_into_4ch::<false>(src_mask, plan, src_rgb, out_rgba);
}

/// Bilinear resize of mask directly fused into a BGRA composite (macOS / GPUI
/// native byte order) with the mask in the alpha channel.
pub fn resize_mask_into_bgra(
    src_mask: &[f32],
    plan: &ResizeMaskPlan,
    src_rgb: &[u8],
    out_bgra: &mut [u8],
) {
    resize_mask_into_4ch::<true>(src_mask, plan, src_rgb, out_bgra);
}

/// Bilinear resize of mask directly into an 8-bit grayscale image (Luma = alpha).
pub fn resize_mask_into_gray8(
    src_mask: &[f32],
    plan: &ResizeMaskPlan,
    out_gray: &mut [u8],
) {
    let (sw, sh, dw, dh) = (plan.sw, plan.sh, plan.dw, plan.dh);
    assert_eq!(src_mask.len(), sw * sh);
    assert_eq!(out_gray.len(), dw * dh);
    let pool = ThreadPool::global();
    let nth = pool.num_threads.min(dh.max(1));
    let per = dh.div_ceil(nth);
    let n_chunks = dh.div_ceil(per);
    let out_ptr = SyncMutPtr(out_gray.as_mut_ptr());
    let x_lut = &plan.x_lut;
    let ys = &plan.ys;
    pool.parallel_for(n_chunks, nth, &|ci| {
        let y_start = ci * per;
        let y_end = (y_start + per).min(dh);
        for (oy, &fy) in ys.iter().enumerate().take(y_end).skip(y_start) {
            let out_row = unsafe { out_ptr.slice_mut(oy * dw, dw) };
            let y0 = fy.floor() as usize;
            let y1 = (y0 + 1).min(sh - 1);
            let wy = fy - y0 as f32;
            let row0 = &src_mask[y0 * sw..(y0 + 1) * sw];
            let row1 = &src_mask[y1 * sw..(y1 + 1) * sw];
            let one_minus_wy = 1.0 - wy;
            for (ox, &(x0, x1, wx)) in x_lut.iter().enumerate() {
                let (x0, x1) = (x0 as usize, x1 as usize);
                let top = row0[x0] * (1.0 - wx) + row0[x1] * wx;
                let bot = row1[x0] * (1.0 - wx) + row1[x1] * wx;
                let alpha_f = (top * one_minus_wy + bot * wy).clamp(0.0, 1.0);
                out_row[ox] = (alpha_f * 255.0 + 0.5) as u8;
            }
        }
    });
}

/// Bilinear resize of a single-channel f32 mask (used to bring the model's
/// mask back to the source resolution).
pub fn resize_mask(src: &[f32], sw: usize, sh: usize, dw: usize, dh: usize) -> Vec<f32> {
    if sw == dw && sh == dh {
        return src.to_vec();
    }
    let plan = ResizeMaskPlan::new(sw, sh, dw, dh);
    let mut out = vec![0f32; dw * dh];
    resize_mask_into(src, &plan, &mut out);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[should_panic(expected = "pool panic test")]
    fn thread_pool_propagates_worker_panic() {
        ThreadPool::global().parallel_for(8, 4, &|i| {
            if i == 3 {
                panic!("pool panic test");
            }
        });
    }
}

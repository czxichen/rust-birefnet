//! Thin, safe wrapper over the `mlx-c` subset declared in [`raw`].
//!
//! Design notes
//! * Every `Array` owns exactly one `mlx_array` handle (a heap pointer to a
//!   refcounted `mlx::core::array`).  `Clone` performs an explicit retain so
//!   Rust ownership stays sound; `Drop` releases.
//! * All ops are eager at the *API* level but lazy at the *MLX* level: the
//!   graph is only scheduled when [`Array::eval`] is called (or implicitly by
//!   MLX when the memory limit is hit).  The model therefore builds one big
//!   graph per forward pass, which is what gives MLX its speed.
//! * Ops take `&Stream` explicitly.  The stream is thread affine in MLX: use
//!   the [`Stream`] from the same thread that created the model.

pub mod raw;

use std::cell::RefCell;
use std::ffi::CString;
use std::os::raw::{c_char, c_void};

use raw::*;

// ---------------------------------------------------------------------------
// error plumbing
// ---------------------------------------------------------------------------

thread_local! {
    static LAST_ERROR: RefCell<Option<String>> = const { RefCell::new(None) };
}

extern "C" fn error_handler(msg: *const c_char, _data: *mut c_void) {
    if msg.is_null() {
        return;
    }
    let s = unsafe { std::ffi::CStr::from_ptr(msg) }
        .to_string_lossy()
        .into_owned();
    LAST_ERROR.with(|e| *e.borrow_mut() = Some(s));
}

/// Take the last MLX error message (used when a call returns non-zero).
fn last_error() -> String {
    LAST_ERROR
        .with(|e| e.borrow_mut().take())
        .unwrap_or_else(|| "unknown MLX error".to_string())
}

/// Configure default Metal command-buffer tuning environment variables before
/// spawning worker threads or initializing MLX.
///
/// # Safety / Threading
/// Must be called early during single-threaded process startup because
/// `std::env::set_var` is not thread-safe on POSIX when other threads are
/// concurrently calling `getenv`/`setenv`.
pub fn init_metal_tuning_env() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| unsafe {
        for (k, v) in [
            ("MLX_MAX_OPS_PER_BUFFER", "8"),
            ("MLX_MAX_MB_PER_BUFFER", "1"),
        ] {
            if std::env::var_os(k).is_none() {
                std::env::set_var(k, v);
            }
        }
    });
}

/// Install the panic-free error handler strictly before the first `libmlx` FFI
/// call initializes MLX's Metal device singleton or background scheduler threads.
/// Idempotent.
pub fn install_error_handler() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| unsafe {
        mlx_set_error_handler(Some(error_handler), std::ptr::null_mut(), None);
    });
}

thread_local! {
    static DEF_STREAM: RefCell<Option<Stream>> = const { RefCell::new(None) };
}

/// A per-thread stream matching the process default device (used for host
/// copies, where the MLX C API has no stream parameter).
fn with_default_stream<R>(f: impl FnOnce(mlx_stream) -> R) -> R {
    DEF_STREAM.with(|c| {
        let mut b = c.borrow_mut();
        if b.is_none() {
            *b = Some(Stream::default_fastest());
        }
        f(b.as_ref().unwrap().raw())
    })
}

#[inline]
fn check(code: i32) {
    if code != 0 {
        panic!("MLX error: {}", last_error());
    }
}

#[inline]
fn check_res(code: i32) -> Result<(), String> {
    if code != 0 {
        Err(last_error())
    } else {
        Ok(())
    }
}

/// Whether the Metal backend can be used on this machine.
pub fn metal_available() -> bool {
    install_error_handler();
    let mut avail = false;
    check(unsafe { mlx_metal_is_available(&mut avail) });
    avail
}

// ---------------------------------------------------------------------------
// device / stream
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeviceKind {
    Cpu,
    Gpu,
}

pub struct Stream {
    raw: mlx_stream,
    kind: DeviceKind,
}

impl Stream {
    pub fn new(kind: DeviceKind) -> Self {
        install_error_handler();
        let t = match kind {
            DeviceKind::Cpu => MLX_CPU,
            DeviceKind::Gpu => MLX_GPU,
        };
        unsafe {
            let dev = mlx_device_new_type(t, 0);
            // `thread_unsafe` here means "not bound to the creating thread",
            // which lets a Segmenter be *moved* to a worker thread.  It must
            // still not be used from two threads concurrently.
            let s = mlx_stream_new_thread_unsafe(dev);
            mlx_device_free(dev);
            Stream { raw: s, kind }
        }
    }

    pub fn device_kind(&self) -> DeviceKind {
        self.kind
    }

    /// The fastest stream available: GPU when Metal works, CPU otherwise.
    pub fn default_fastest() -> Self {
        install_error_handler();
        let kind = if metal_available() {
            DeviceKind::Gpu
        } else {
            DeviceKind::Cpu
        };
        let t = match kind {
            DeviceKind::Cpu => MLX_CPU,
            DeviceKind::Gpu => MLX_GPU,
        };
        unsafe {
            let dev = mlx_device_new_type(t, 0);
            check(mlx_set_default_device(dev));
            mlx_device_free(dev);
        }
        Self::new(kind)
    }

    pub(crate) fn raw(&self) -> mlx_stream {
        self.raw
    }
}

impl Drop for Stream {
    fn drop(&mut self) {
        unsafe {
            mlx_stream_free(self.raw);
        }
    }
}

// SAFETY: the stream is created with MLX's "not thread affine" constructor and
// is only ever used through `&self` from one thread at a time (Segmenter is
// `Send` but not `Sync`).
unsafe impl Send for Stream {}

// ---------------------------------------------------------------------------
// dtype
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DType {
    Bool,
    I32,
    I64,
    F16,
    F32,
    BF16,
    Other(mlx_dtype),
}

impl DType {
    pub(crate) fn to_raw_pub(self) -> mlx_dtype {
        self.to_raw()
    }

    fn to_raw(self) -> mlx_dtype {
        match self {
            DType::Bool => MLX_BOOL,
            DType::I32 => MLX_INT32,
            DType::I64 => MLX_INT64,
            DType::F16 => MLX_FLOAT16,
            DType::F32 => MLX_FLOAT32,
            DType::BF16 => MLX_BFLOAT16,
            DType::Other(v) => v,
        }
    }
    fn from_raw(v: mlx_dtype) -> Self {
        match v {
            MLX_BOOL => DType::Bool,
            MLX_INT32 => DType::I32,
            MLX_INT64 => DType::I64,
            MLX_FLOAT16 => DType::F16,
            MLX_FLOAT32 => DType::F32,
            MLX_BFLOAT16 => DType::BF16,
            other => DType::Other(other),
        }
    }
}

// ---------------------------------------------------------------------------
// Array
// ---------------------------------------------------------------------------

pub struct Array {
    raw: mlx_array,
}

impl Array {
    pub fn empty() -> Self {
        install_error_handler();
        Array {
            raw: unsafe { mlx_array_new() },
        }
    }

    pub fn from_f32(data: &[f32], shape: &[i32]) -> Self {
        install_error_handler();
        assert_eq!(
            data.len(),
            shape.iter().product::<i32>() as usize,
            "shape/data mismatch: {:?} vs {}",
            shape,
            data.len()
        );
        let raw = unsafe {
            mlx_array_new_data(
                data.as_ptr() as *const c_void,
                shape.as_ptr(),
                shape.len() as i32,
                MLX_FLOAT32,
            )
        };
        assert!(!raw.ctx.is_null(), "MLX array allocation failed: {}", last_error());
        Array { raw }
    }

    pub fn from_f16(data: &[half::f16], shape: &[i32]) -> Self {
        install_error_handler();
        assert_eq!(
            data.len(),
            shape.iter().product::<i32>() as usize,
            "shape/data mismatch: {:?} vs {}",
            shape,
            data.len()
        );
        let raw = unsafe {
            mlx_array_new_data(
                data.as_ptr() as *const c_void,
                shape.as_ptr(),
                shape.len() as i32,
                MLX_FLOAT16,
            )
        };
        assert!(!raw.ctx.is_null(), "MLX array allocation failed: {}", last_error());
        Array { raw }
    }

    pub fn from_i32(data: &[i32], shape: &[i32]) -> Self {
        install_error_handler();
        assert_eq!(
            data.len(),
            shape.iter().product::<i32>() as usize,
            "shape/data mismatch: {:?} vs {}",
            shape,
            data.len()
        );
        let raw = unsafe {
            mlx_array_new_data(
                data.as_ptr() as *const c_void,
                shape.as_ptr(),
                shape.len() as i32,
                MLX_INT32,
            )
        };
        assert!(!raw.ctx.is_null(), "MLX array allocation failed: {}", last_error());
        Array { raw }
    }

    pub fn from_bf16(data: &[half::bf16], shape: &[i32]) -> Self {
        install_error_handler();
        assert_eq!(
            data.len(),
            shape.iter().product::<i32>() as usize,
            "shape/data mismatch: {:?} vs {}",
            shape,
            data.len()
        );
        let raw = unsafe {
            mlx_array_new_data(
                data.as_ptr() as *const c_void,
                shape.as_ptr(),
                shape.len() as i32,
                MLX_BFLOAT16,
            )
        };
        assert!(!raw.ctx.is_null(), "MLX array allocation failed: {}", last_error());
        Array { raw }
    }

    pub fn scalar_f32(v: f32) -> Self {
        install_error_handler();
        let raw = unsafe { mlx_array_new_float32(v) };
        assert!(!raw.ctx.is_null(), "MLX scalar allocation failed: {}", last_error());
        Array { raw }
    }

    pub fn scalar_i32(v: i32) -> Self {
        install_error_handler();
        let raw = unsafe { mlx_array_new_int(v) };
        assert!(!raw.ctx.is_null(), "MLX scalar allocation failed: {}", last_error());
        Array { raw }
    }

    pub fn zeros(shape: &[i32], dtype: DType, s: &Stream) -> Self {
        let val = Self::scalar_f32(0.0);
        let mut out = Self::empty();
        check(unsafe {
            mlx_full(
                &mut out.raw,
                shape.as_ptr(),
                shape.len(),
                val.raw,
                dtype.to_raw(),
                s.raw(),
            )
        });
        out
    }

    pub fn shape(&self) -> Vec<i32> {
        unsafe {
            let ndim = mlx_array_ndim(self.raw);
            let p = mlx_array_shape(self.raw);
            (0..ndim).map(|i| *p.add(i)).collect()
        }
    }

    pub fn dtype(&self) -> DType {
        DType::from_raw(unsafe { mlx_array_dtype(self.raw) })
    }

    pub fn size(&self) -> usize {
        unsafe { mlx_array_size(self.raw) }
    }

    /// Materialise the graph producing this array.
    pub fn eval(&self) {
        check(unsafe { mlx_array_eval(self.raw) });
    }

    /// Fallible variant of [`Array::eval`], returning the MLX error message on failure.
    pub fn try_eval(&self) -> Result<(), String> {
        check_res(unsafe { mlx_array_eval(self.raw) })
    }

    /// Copy out to `f32`.  Accepts any floating dtype; always returns a
    /// row-major contiguous host buffer of the logical shape.
    /// Host copy that performs the dtype cast on `s` (the stream the graph was
    /// built on) instead of the thread-local default stream.  MLX tracks the
    /// cross-stream dependency, so this avoids relying on the default stream
    /// happening to be synchronised with the producing stream.
    pub fn to_f32_vec_on(&self, s: &Stream) -> Vec<f32> {
        let a = if self.dtype() == DType::F32 {
            self.clone()
        } else {
            astype(self, DType::F32, s)
        };
        a.eval();
        let n = a.size();
        let mut v = vec![0f32; n];
        unsafe {
            let p = mlx_array_data_float32(a.raw);
            std::ptr::copy_nonoverlapping(p, v.as_mut_ptr(), n);
        }
        v
    }

    /// Fallible host copy into a pre-allocated `f32` slice without allocating.
    pub fn try_copy_to_f32_slice_on(&self, s: &Stream, out: &mut [f32]) -> Result<(), String> {
        let a = if self.dtype() == DType::F32 {
            self.clone()
        } else {
            let mut casted = Array::empty();
            check_res(unsafe { mlx_astype(&mut casted.raw, self.raw, MLX_FLOAT32, s.raw()) })?;
            casted
        };
        a.try_eval()?;
        let n = a.size();
        if out.len() != n {
            return Err(format!(
                "buffer size mismatch: expected {n}, got {}",
                out.len()
            ));
        }
        unsafe {
            let p = mlx_array_data_float32(a.raw);
            std::ptr::copy_nonoverlapping(p, out.as_mut_ptr(), n);
        }
        Ok(())
    }

    pub fn to_f32_vec(&self) -> Vec<f32> {
        let tmp;
        let a = if self.dtype() == DType::F32 {
            self
        } else {
            // Reading a non-f32 buffer as f32 is undefined; cast first.
            tmp = unsafe {
                let mut out = Array::empty();
                with_default_stream(|st| { let code = mlx_astype(&mut out.raw, self.raw, MLX_FLOAT32, st); check(code); });
                out
            };
            &tmp
        };
        a.eval();
        let n = a.size();
        let mut v = vec![0f32; n];
        unsafe {
            let p = mlx_array_data_float32(a.raw);
            std::ptr::copy_nonoverlapping(p, v.as_mut_ptr(), n);
        }
        v
    }

    /// Build an array from a list of arrays, as an MLX vector (internal).
    pub(crate) fn vector_of(arrays: &[&Array]) -> mlx_vector_array {
        let raws: Vec<mlx_array> = arrays.iter().map(|a| a.raw).collect();
        unsafe { mlx_vector_array_new_data(raws.as_ptr(), raws.len()) }
    }
}

impl Clone for Array {
    fn clone(&self) -> Self {
        let mut out = unsafe { mlx_array_new() };
        check(unsafe { mlx_array_set(&mut out, self.raw) });
        Array { raw: out }
    }
}

impl Drop for Array {
    fn drop(&mut self) {
        unsafe {
            mlx_array_free(self.raw);
        }
    }
}

impl std::fmt::Debug for Array {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Array{:?} {:?}", self.shape(), self.dtype())
    }
}

// ---------------------------------------------------------------------------
// ops
// ---------------------------------------------------------------------------

macro_rules! binop {
    ($name:ident, $f:ident) => {
        pub fn $name(a: &Array, b: &Array, s: &Stream) -> Array {
            let mut out = Array::empty();
            check(unsafe { $f(&mut out.raw, a.raw, b.raw, s.raw()) });
            out
        }
    };
}

macro_rules! unop {
    ($name:ident, $f:ident) => {
        pub fn $name(a: &Array, s: &Stream) -> Array {
            let mut out = Array::empty();
            check(unsafe { $f(&mut out.raw, a.raw, s.raw()) });
            out
        }
    };
}

binop!(add, mlx_add);
binop!(sub, mlx_subtract);
binop!(mul, mlx_multiply);
binop!(maximum, mlx_maximum);
binop!(minimum, mlx_minimum);
binop!(matmul, mlx_matmul);

pub fn addmm(c: &Array, a: &Array, b: &Array, alpha: f32, beta: f32, s: &Stream) -> Array {
    let mut out = Array::empty();
    check(unsafe { mlx_addmm(&mut out.raw, c.raw, a.raw, b.raw, alpha, beta, s.raw()) });
    out
}

unop!(erf, mlx_erf);
unop!(sigmoid, mlx_sigmoid);
unop!(floor, mlx_floor);
pub fn contiguous(a: &Array, s: &Stream) -> Array {
    let mut out = Array::empty();
    check(unsafe { mlx_contiguous(&mut out.raw, a.raw, false, s.raw()) });
    out
}

/// A 0-d-equivalent scalar **in the same dtype as `a`**.  MLX promotes f16
/// tensors to f32 when combined with an f32 scalar, which would silently turn
/// the whole fp16 pipeline into fp32; keeping the scalar dtype equal avoids
/// that (and the extra memory traffic).
pub fn scalar_like(a: &Array, v: f32) -> Array {
    match a.dtype() {
        DType::F16 => Array::from_f16(&[half::f16::from_f32(v)], &[1]),
        DType::BF16 => Array::from_bf16(&[half::bf16::from_f32(v)], &[1]),
        DType::I32 => Array::from_i32(&[v as i32], &[1]),
        _ => Array::from_f32(&[v], &[1]),
    }
}

pub fn add_scalar(a: &Array, v: f32, s: &Stream) -> Array {
    let b = scalar_like(a, v);
    add(a, &b, s)
}

pub fn mul_scalar(a: &Array, v: f32, s: &Stream) -> Array {
    let b = scalar_like(a, v);
    mul(a, &b, s)
}

pub fn maximum_scalar(a: &Array, v: f32, s: &Stream) -> Array {
    let b = scalar_like(a, v);
    maximum(a, &b, s)
}

pub fn relu(a: &Array, s: &Stream) -> Array {
    maximum_scalar(a, 0.0, s)
}

/// Exact (erf-based) GELU, matching `torch.nn.GELU()`.
pub fn gelu(a: &Array, s: &Stream) -> Array {
    // 0.5 * x * (1 + erf(x / sqrt(2)))
    let x = a;
    let half_x = mul_scalar(x, 0.5, s);
    let t = mul_scalar(x, std::f32::consts::FRAC_1_SQRT_2, s);
    let e = erf(&t, s);
    let one_plus = add_scalar(&e, 1.0, s);
    mul(&half_x, &one_plus, s)
}

pub fn greater(a: &Array, b: &Array, s: &Stream) -> Array {
    let mut out = Array::empty();
    check(unsafe { mlx_greater(&mut out.raw, a.raw, b.raw, s.raw()) });
    out
}

pub fn logical_and(a: &Array, b: &Array, s: &Stream) -> Array {
    let mut out = Array::empty();
    check(unsafe { mlx_logical_and(&mut out.raw, a.raw, b.raw, s.raw()) });
    out
}

pub fn not_equal(a: &Array, b: &Array, s: &Stream) -> Array {
    let mut out = Array::empty();
    check(unsafe { mlx_not_equal(&mut out.raw, a.raw, b.raw, s.raw()) });
    out
}

pub fn less(a: &Array, b: &Array, s: &Stream) -> Array {
    let mut out = Array::empty();
    check(unsafe { mlx_less(&mut out.raw, a.raw, b.raw, s.raw()) });
    out
}

pub fn less_equal(a: &Array, b: &Array, s: &Stream) -> Array {
    let mut out = Array::empty();
    check(unsafe { mlx_less_equal(&mut out.raw, a.raw, b.raw, s.raw()) });
    out
}

pub fn greater_equal(a: &Array, b: &Array, s: &Stream) -> Array {
    let mut out = Array::empty();
    check(unsafe { mlx_greater_equal(&mut out.raw, a.raw, b.raw, s.raw()) });
    out
}

pub fn reshape(a: &Array, shape: &[i32], s: &Stream) -> Array {
    let mut out = Array::empty();
    check(unsafe { mlx_reshape(&mut out.raw, a.raw, shape.as_ptr(), shape.len(), s.raw()) });
    out
}

pub fn transpose_axes(a: &Array, axes: &[i32], s: &Stream) -> Array {
    let mut out = Array::empty();
    check(unsafe {
        mlx_transpose_axes(&mut out.raw, a.raw, axes.as_ptr(), axes.len(), s.raw())
    });
    out
}

pub fn transpose(a: &Array, s: &Stream) -> Array {
    let mut out = Array::empty();
    check(unsafe { mlx_transpose(&mut out.raw, a.raw, s.raw()) });
    out
}

/// `numpy.roll`/`torch.roll` semantics along multiple axes.
pub fn roll_axes(a: &Array, shifts: &[i32], axes: &[i32], s: &Stream) -> Array {
    let mut out = Array::empty();
    check(unsafe {
        mlx_roll_axes(
            &mut out.raw,
            a.raw,
            shifts.as_ptr(),
            shifts.len(),
            axes.as_ptr(),
            axes.len(),
            s.raw(),
        )
    });
    out
}

pub fn concatenate(arrays: &[&Array], axis: i32, s: &Stream) -> Array {
    let v = Array::vector_of(arrays);
    let mut out = Array::empty();
    unsafe {
        let code = mlx_concatenate_axis(&mut out.raw, v, axis, s.raw());
        mlx_vector_array_free(v);
        check(code);
    }
    out
}

/// `a[start:stop:stride]` on every axis (`stop` exclusive).
pub fn slice(a: &Array, start: &[i32], stop: &[i32], strides: &[i32], s: &Stream) -> Array {
    assert_eq!(start.len(), stop.len());
    assert_eq!(start.len(), strides.len());
    let mut out = Array::empty();
    check(unsafe {
        mlx_slice(
            &mut out.raw,
            a.raw,
            start.as_ptr(),
            start.len(),
            stop.as_ptr(),
            stop.len(),
            strides.as_ptr(),
            strides.len(),
            s.raw(),
        )
    });
    out
}

pub fn slice_axis(a: &Array, axis: i32, start: i32, stop: i32, s: &Stream) -> Array {
    let sp = a.shape();
    let nd = sp.len() as i32;
    let ax = if axis < 0 { nd + axis } else { axis };
    assert!(ax >= 0 && ax < nd, "axis {axis} out of range for ndim {nd}");
    let mut st = vec![0; nd as usize];
    let mut sp_out = sp;
    let stride = vec![1; nd as usize];
    st[ax as usize] = start;
    sp_out[ax as usize] = stop;
    slice(a, &st, &sp_out, &stride, s)
}

pub fn pad2d_nhwc(
    a: &Array,
    top: i32,
    bottom: i32,
    left: i32,
    right: i32,
    pad_value: &Array,
    s: &Stream,
) -> Array {
    // NHWC: pad axis 1 (H) and axis 2 (W).
    let mut out = Array::empty();
    check(unsafe {
        mlx_pad(
            &mut out.raw,
            a.raw,
            [1, 2].as_ptr(),
            2,
            [top, left].as_ptr(),
            2,
            [bottom, right].as_ptr(),
            2,
            pad_value.raw,
            c"constant".as_ptr(),
            s.raw(),
        )
    });
    out
}

pub fn take_axis(a: &Array, indices: &Array, axis: i32, s: &Stream) -> Array {
    let mut out = Array::empty();
    check(unsafe { mlx_take_axis(&mut out.raw, a.raw, indices.raw, axis, s.raw()) });
    out
}

pub fn expand_dims(a: &Array, axis: i32, s: &Stream) -> Array {
    let mut out = Array::empty();
    check(unsafe { mlx_expand_dims(&mut out.raw, a.raw, axis, s.raw()) });
    out
}

pub fn squeeze_axis(a: &Array, axis: i32, s: &Stream) -> Array {
    let mut out = Array::empty();
    check(unsafe { mlx_squeeze_axis(&mut out.raw, a.raw, axis, s.raw()) });
    out
}

pub fn astype(a: &Array, dt: DType, s: &Stream) -> Array {
    let mut out = Array::empty();
    check(unsafe { mlx_astype(&mut out.raw, a.raw, dt.to_raw(), s.raw()) });
    out
}

pub fn mean_axis(a: &Array, axis: i32, keepdims: bool, s: &Stream) -> Array {
    let mut out = Array::empty();
    check(unsafe { mlx_mean_axis(&mut out.raw, a.raw, axis, keepdims, s.raw()) });
    out
}

/// Optional integer for MLX's `optional<int>` parameters.
pub fn opt_int(v: Option<i32>) -> raw::mlx_optional_int {
    match v {
        Some(x) => raw::mlx_optional_int { value: x, has_value: true },
        None => raw::mlx_optional_int { value: 0, has_value: false },
    }
}

/// Quantize a weight matrix `(out, in)` into MLX's affine quantized form.
/// Returns `(packed_weights, scales, biases)`.
pub fn quantize(w: &Array, group_size: i32, bits: i32, s: &Stream) -> (Array, Array, Array) {
    unsafe {
        let mut vec = mlx_vector_array {
            ctx: std::ptr::null_mut(),
        };
        let null = mlx_array { ctx: std::ptr::null_mut() };
        check(mlx_quantize(
            &mut vec,
            w.raw,
            opt_int(Some(group_size)),
            opt_int(Some(bits)),
            c"affine".as_ptr(),
            null,
            s.raw(),
        ));
        let mut wq = mlx_array_new();
        let mut scales = mlx_array_new();
        let mut biases = mlx_array_new();
        check(mlx_vector_array_get(&mut wq, vec, 0));
        check(mlx_vector_array_get(&mut scales, vec, 1));
        check(mlx_vector_array_get(&mut biases, vec, 2));
        mlx_vector_array_free(vec);
        (Array { raw: wq }, Array { raw: scales }, Array { raw: biases })
    }
}

/// `x @ dequant(w)`, with MLX's fused quantized GEMM.
#[allow(clippy::too_many_arguments)]
pub fn quantized_matmul(
    x: &Array,
    wq: &Array,
    scales: &Array,
    biases: &Array,
    transpose: bool,
    group_size: i32,
    bits: i32,
    s: &Stream,
) -> Array {
    let mut out = Array::empty();
    unsafe {
        check(mlx_quantized_matmul(
            &mut out.raw,
            x.raw,
            wq.raw,
            scales.raw,
            biases.raw,
            transpose,
            opt_int(Some(group_size)),
            opt_int(Some(bits)),
            c"affine".as_ptr(),
            s.raw(),
        ));
    }
    out
}

pub fn conv2d_nhwc(
    x: &Array,
    w: &Array,
    stride: i32,
    padding: i32,
    dilation: i32,
    groups: i32,
    s: &Stream,
) -> Array {
    let mut out = Array::empty();
    check(unsafe {
        mlx_conv2d(
            &mut out.raw,
            x.raw,
            w.raw,
            stride,
            stride,
            padding,
            padding,
            dilation,
            dilation,
            groups,
            s.raw(),
        )
    });
    out
}

pub fn layer_norm(x: &Array, w: &Array, b: &Array, eps: f32, s: &Stream) -> Array {
    let mut out = Array::empty();
    check(unsafe { mlx_fast_layer_norm(&mut out.raw, x.raw, w.raw, b.raw, eps, s.raw()) });
    out
}

pub fn sdpa(
    q: &Array,
    k: &Array,
    v: &Array,
    scale: f32,
    mask: Option<&Array>,
    s: &Stream,
) -> Array {
    let mut out = Array::empty();
    let null = mlx_array { ctx: std::ptr::null_mut() };
    check(unsafe {
        mlx_fast_scaled_dot_product_attention(
            &mut out.raw,
            q.raw,
            k.raw,
            v.raw,
            scale,
            c"array".as_ptr(),
            mask.map(|m| m.raw).unwrap_or(null),
            null,
            false,
            s.raw(),
        )
    });
    out
}

// ---------------------------------------------------------------------------
// memory accounting
// ---------------------------------------------------------------------------

pub fn set_memory_limit(bytes: usize) {
    install_error_handler();
    let mut old = 0usize;
    check(unsafe { mlx_set_memory_limit(&mut old, bytes) });
}

pub fn set_cache_limit(bytes: usize) {
    install_error_handler();
    let mut old = 0usize;
    check(unsafe { mlx_set_cache_limit(&mut old, bytes) });
}

pub fn clear_cache() {
    install_error_handler();
    unsafe {
        mlx_clear_cache();
    }
}

pub fn peak_memory() -> usize {
    let mut v = 0usize;
    unsafe {
        mlx_get_peak_memory(&mut v);
    }
    v
}

pub fn reset_peak_memory() {
    unsafe {
        mlx_reset_peak_memory();
    }
}

// ---------------------------------------------------------------------------
// custom Metal kernels (JIT compiled by MLX at runtime)
// ---------------------------------------------------------------------------

/// A `mx.fast.metal_kernel`-style custom kernel.
///
/// The source fragment is compiled by MLX on first use.  Inputs are bound by
/// name (`const device T* name [[buffer(n)]]`); if the source mentions
/// `name_shape`, `name_strides` or `name_ndim`, MLX injects those too.  The
/// kernel function must be named `name` and is called with one thread per
/// element of `grid`.
pub struct MetalKernel {
    raw: mlx_fast_metal_kernel,
    name: String,
}

/// One entry of a custom kernel's `template<...>` list.
pub enum TmplArg<'a> {
    DType(&'a str, DType),
    Int(&'a str, i32),
    Bool(&'a str, bool),
}

pub struct KernelDesc<'a> {
    pub name: &'a str,
    pub inputs: &'a [&'a str],
    pub outputs: &'a [&'a str],
    pub source: &'a str,
    pub header: &'a str,
}

impl MetalKernel {
    pub fn new(desc: KernelDesc<'_>) -> Self {
        install_error_handler();
        let name = CString::new(desc.name).unwrap();
        let header = CString::new(desc.header).unwrap();
        let source = CString::new(desc.source).unwrap();
        let ins: Vec<mlx_string> = desc
            .inputs
            .iter()
            .map(|n| unsafe { mlx_string_new_data(CString::new(*n).unwrap().as_ptr()) })
            .collect();
        let outs: Vec<mlx_string> = desc
            .outputs
            .iter()
            .map(|n| unsafe { mlx_string_new_data(CString::new(*n).unwrap().as_ptr()) })
            .collect();
        let vin = unsafe { mlx_vector_string_new_data(ins.as_ptr(), ins.len()) };
        let vout = unsafe { mlx_vector_string_new_data(outs.as_ptr(), outs.len()) };
        let raw = unsafe {
            mlx_fast_metal_kernel_new(
                name.as_ptr(),
                vin,
                vout,
                source.as_ptr(),
                header.as_ptr(),
                true,
                false,
            )
        };
        unsafe {
            mlx_vector_string_free(vin);
            mlx_vector_string_free(vout);
            for s in ins.iter().chain(outs.iter()) {
                mlx_string_free(*s);
            }
        }
        assert!(
            !raw.ctx.is_null(),
            "MLX metal kernel `{}` creation failed: {}",
            desc.name,
            last_error()
        );
        MetalKernel {
            raw,
            name: desc.name.to_string(),
        }
    }

    /// Launch the kernel.  `template_dtype` binds the `T` template parameter.
    #[allow(clippy::too_many_arguments)]
    pub fn apply(
        &self,
        inputs: &[&Array],
        out_shape: &[i32],
        out_dtype: DType,
        grid: (i32, i32, i32),
        threadgroup: (i32, i32, i32),
        template_dtype: Option<(&str, DType)>,
        s: &Stream,
    ) -> Array {
        let tmpl: Vec<TmplArg> = match template_dtype {
            Some((n, dt)) => vec![TmplArg::DType(n, dt)],
            None => vec![],
        };
        self.apply_tmpl(inputs, out_shape, out_dtype, grid, threadgroup, &tmpl, s)
    }

    /// Launch with a full template argument list (dtype and/or ints).
    #[allow(clippy::too_many_arguments)]
    pub fn apply_tmpl(
        &self,
        inputs: &[&Array],
        out_shape: &[i32],
        out_dtype: DType,
        grid: (i32, i32, i32),
        threadgroup: (i32, i32, i32),
        tmpl: &[TmplArg],
        s: &Stream,
    ) -> Array {
        self.apply_tmpl_multi(inputs, &[(out_shape, out_dtype)], grid, threadgroup, tmpl, s)
            .pop()
            .unwrap()
    }

    /// Multi-output variant of [`MetalKernel::apply_tmpl`].
    pub fn apply_tmpl_multi(
        &self,
        inputs: &[&Array],
        outputs: &[(&[i32], DType)],
        grid: (i32, i32, i32),
        threadgroup: (i32, i32, i32),
        tmpl: &[TmplArg],
        s: &Stream,
    ) -> Vec<Array> {
        unsafe {
            let cfg = mlx_fast_metal_kernel_config_new();
            for &(sh, dt) in outputs {
                check(mlx_fast_metal_kernel_config_add_output_arg(
                    cfg,
                    sh.as_ptr(),
                    sh.len(),
                    dt.to_raw_pub(),
                ));
            }
            check(mlx_fast_metal_kernel_config_set_grid(
                cfg, grid.0, grid.1, grid.2,
            ));
            check(mlx_fast_metal_kernel_config_set_thread_group(
                cfg,
                threadgroup.0,
                threadgroup.1,
                threadgroup.2,
            ));
            for arg in tmpl {
                match arg {
                    TmplArg::DType(name, dt) => {
                        let c = CString::new(*name).unwrap();
                        check(mlx_fast_metal_kernel_config_add_template_arg_dtype(
                            cfg,
                            c.as_ptr(),
                            dt.to_raw_pub(),
                        ));
                    }
                    TmplArg::Int(name, v) => {
                        let c = CString::new(*name).unwrap();
                        check(mlx_fast_metal_kernel_config_add_template_arg_int(
                            cfg,
                            c.as_ptr(),
                            *v,
                        ));
                    }
                    TmplArg::Bool(name, v) => {
                        let c = CString::new(*name).unwrap();
                        check(mlx_fast_metal_kernel_config_add_template_arg_bool(
                            cfg,
                            c.as_ptr(),
                            *v,
                        ));
                    }
                }
            }
            let vin = Array::vector_of(inputs);
            let mut vout = mlx_vector_array {
                ctx: std::ptr::null_mut(),
            };
            let code = mlx_fast_metal_kernel_apply(&mut vout, self.raw, vin, cfg, s.raw());
            mlx_vector_array_free(vin);
            if code != 0 {
                let msg = last_error();
                mlx_fast_metal_kernel_config_free(cfg);
                panic!("MLX metal kernel `{}` failed: {msg}", self.name);
            }
            let mut res = Vec::with_capacity(outputs.len());
            for idx in 0..outputs.len() {
                let mut out = mlx_array_new();
                check(mlx_vector_array_get(&mut out, vout, idx));
                res.push(Array { raw: out });
            }
            mlx_vector_array_free(vout);
            mlx_fast_metal_kernel_config_free(cfg);
            res
        }
    }
}

impl Drop for MetalKernel {
    fn drop(&mut self) {
        unsafe {
            mlx_fast_metal_kernel_free(self.raw);
        }
    }
}

// SAFETY: `mlx_fast_metal_kernel` wraps an immutable kernel descriptor whose
// Metal pipeline cache in MLX is internally mutex-synchronized; each `apply`
// builds an independent `mlx_fast_metal_kernel_config`.
unsafe impl Send for MetalKernel {}
unsafe impl Sync for MetalKernel {}

// ---------------------------------------------------------------------------
// mlx_compile wrapper
// ---------------------------------------------------------------------------

pub struct CompiledFn {
    raw: mlx_closure,
}

impl CompiledFn {
    pub fn new<F>(f: F, shapeless: bool) -> Self
    where
        F: Fn(&[Array]) -> Vec<Array> + 'static,
    {
        install_error_handler();
        struct Payload<F> {
            f: F,
        }
        extern "C" fn trampoline<F: Fn(&[Array]) -> Vec<Array>>(
            res: *mut mlx_vector_array,
            input: mlx_vector_array,
            payload: *mut c_void,
        ) -> std::os::raw::c_int {
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let p = unsafe { &*(payload as *const Payload<F>) };
                let n = unsafe { mlx_vector_array_size(input) };
                let mut ins = Vec::with_capacity(n);
                for i in 0..n {
                    let mut a = unsafe { mlx_array_new() };
                    let code = unsafe { mlx_vector_array_get(&mut a, input, i) };
                    if code != 0 {
                        return code;
                    }
                    ins.push(Array { raw: a });
                }
                let outs = (p.f)(&ins);
                let refs: Vec<&Array> = outs.iter().collect();
                unsafe {
                    *res = Array::vector_of(&refs);
                }
                0
            }));
            match result {
                Ok(code) => code,
                Err(panic_payload) => {
                    let msg = if let Some(s) = panic_payload.downcast_ref::<&str>() {
                        (*s).to_string()
                    } else if let Some(s) = panic_payload.downcast_ref::<String>() {
                        s.clone()
                    } else {
                        "panic inside mlx_compile closure".to_string()
                    };
                    LAST_ERROR.with(|e| *e.borrow_mut() = Some(msg));
                    -1
                }
            }
        }
        extern "C" fn dtor<F>(payload: *mut c_void) {
            unsafe {
                drop(Box::from_raw(payload as *mut Payload<F>));
            }
        }
        let boxed = Box::into_raw(Box::new(Payload { f })) as *mut c_void;
        let raw_cls = unsafe {
            mlx_closure_new_func_payload(trampoline::<F>, boxed, Some(dtor::<F>))
        };
        let mut compiled = mlx_closure {
            ctx: std::ptr::null_mut(),
        };
        let code = unsafe { mlx_compile(&mut compiled, raw_cls, shapeless) };
        unsafe {
            mlx_closure_free(raw_cls);
        }
        check(code);
        CompiledFn { raw: compiled }
    }

    pub fn call(&self, inputs: &[&Array]) -> Vec<Array> {
        self.try_call(inputs)
            .unwrap_or_else(|e| panic!("MLX error: {e}"))
    }

    pub fn try_call(&self, inputs: &[&Array]) -> Result<Vec<Array>, String> {
        let vin = Array::vector_of(inputs);
        let mut vout = mlx_vector_array {
            ctx: std::ptr::null_mut(),
        };
        let code = unsafe { mlx_closure_apply(&mut vout, self.raw, vin) };
        unsafe {
            mlx_vector_array_free(vin);
        }
        check_res(code)?;
        let n = unsafe { mlx_vector_array_size(vout) };
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            let mut a = unsafe { mlx_array_new() };
            let get_code = unsafe { mlx_vector_array_get(&mut a, vout, i) };
            if get_code != 0 {
                unsafe {
                    mlx_array_free(a);
                    mlx_vector_array_free(vout);
                }
                return Err(last_error());
            }
            out.push(Array { raw: a });
        }
        unsafe {
            mlx_vector_array_free(vout);
        }
        Ok(out)
    }
}

impl Drop for CompiledFn {
    fn drop(&mut self) {
        unsafe {
            mlx_closure_free(self.raw);
        }
    }
}

unsafe impl Send for CompiledFn {}

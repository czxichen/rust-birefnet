//! Raw bindings to the subset of `mlx-c` used by this crate.
//!
//! Only the C ABI is used (no C++/tch/onnx).  Every function returns an
//! `int` status code; a non-zero code means MLX raised, and the message was
//! captured by the handler installed in [`crate::mlx::install_error_handler`].

#![allow(non_camel_case_types)]

use std::os::raw::{c_char, c_int, c_void};

#[repr(C)]
#[derive(Copy, Clone)]
pub struct mlx_array {
    pub ctx: *mut c_void,
}
#[repr(C)]
#[derive(Copy, Clone)]
pub struct mlx_stream {
    pub ctx: *mut c_void,
}
#[repr(C)]
#[derive(Copy, Clone)]
pub struct mlx_device {
    pub ctx: *mut c_void,
}
#[repr(C)]
#[derive(Copy, Clone)]
pub struct mlx_vector_array {
    pub ctx: *mut c_void,
}
#[repr(C)]
#[derive(Copy, Clone)]
pub struct mlx_string {
    pub ctx: *mut c_void,
}
#[repr(C)]
#[derive(Copy, Clone)]
pub struct mlx_optional_int {
    pub value: c_int,
    pub has_value: bool,
}
#[repr(C)]
#[derive(Copy, Clone)]
pub struct mlx_vector_string {
    pub ctx: *mut c_void,
}
#[repr(C)]
#[derive(Copy, Clone)]
pub struct mlx_fast_metal_kernel {
    pub ctx: *mut c_void,
}
#[repr(C)]
#[derive(Copy, Clone)]
pub struct mlx_fast_metal_kernel_config {
    pub ctx: *mut c_void,
}
#[repr(C)]
#[derive(Copy, Clone)]
pub struct mlx_closure {
    pub ctx: *mut c_void,
}

pub type mlx_dtype = c_int;
pub const MLX_BOOL: mlx_dtype = 0;
pub const MLX_INT32: mlx_dtype = 7;
pub const MLX_INT64: mlx_dtype = 8;
pub const MLX_FLOAT16: mlx_dtype = 9;
pub const MLX_FLOAT32: mlx_dtype = 10;
pub const MLX_BFLOAT16: mlx_dtype = 12;

pub type mlx_device_type = c_int;
pub const MLX_CPU: mlx_device_type = 0;
pub const MLX_GPU: mlx_device_type = 1;

extern "C" {
    // ---- error handling ----
    pub fn mlx_set_error_handler(
        handler: Option<extern "C" fn(*const c_char, *mut c_void)>,
        data: *mut c_void,
        dtor: Option<extern "C" fn(*mut c_void)>,
    );

    // ---- device / stream ----
    pub fn mlx_device_new_type(dtype: mlx_device_type, index: c_int) -> mlx_device;
    pub fn mlx_device_free(dev: mlx_device) -> c_int;
    pub fn mlx_set_default_device(dev: mlx_device) -> c_int;
    pub fn mlx_array_new_float32(val: f32) -> mlx_array;
    pub fn mlx_array_new_int(val: c_int) -> mlx_array;
    pub fn mlx_stream_new_thread_unsafe(dev: mlx_device) -> mlx_stream;
    pub fn mlx_stream_free(stream: mlx_stream) -> c_int;

    // ---- metal ----
    pub fn mlx_metal_is_available(avail: *mut bool) -> c_int;

    // ---- memory ----
    pub fn mlx_set_memory_limit(res: *mut usize, limit: usize) -> c_int;
    pub fn mlx_set_cache_limit(res: *mut usize, limit: usize) -> c_int;
    pub fn mlx_clear_cache() -> c_int;
    pub fn mlx_get_peak_memory(res: *mut usize) -> c_int;
    pub fn mlx_reset_peak_memory() -> c_int;

    // ---- array lifecycle ----
    pub fn mlx_array_new() -> mlx_array;
    pub fn mlx_array_new_data(
        data: *const c_void,
        shape: *const c_int,
        dim: c_int,
        dtype: mlx_dtype,
    ) -> mlx_array;
    pub fn mlx_array_free(arr: mlx_array) -> c_int;
    pub fn mlx_array_set(arr: *mut mlx_array, src: mlx_array) -> c_int;
    pub fn mlx_array_ndim(arr: mlx_array) -> usize;
    pub fn mlx_array_shape(arr: mlx_array) -> *const c_int;
    pub fn mlx_array_dtype(arr: mlx_array) -> mlx_dtype;
    pub fn mlx_array_size(arr: mlx_array) -> usize;
    pub fn mlx_array_data_float32(arr: mlx_array) -> *const f32;
    pub fn mlx_array_eval(arr: mlx_array) -> c_int;

    // ---- vector of arrays ----
    pub fn mlx_vector_array_new_data(data: *const mlx_array, size: usize) -> mlx_vector_array;
    pub fn mlx_vector_array_free(vec: mlx_vector_array) -> c_int;
    pub fn mlx_vector_array_size(vec: mlx_vector_array) -> usize;
    pub fn mlx_vector_array_get(res: *mut mlx_array, vec: mlx_vector_array, idx: usize) -> c_int;

    // ---- ops: elementwise ----
    pub fn mlx_add(res: *mut mlx_array, a: mlx_array, b: mlx_array, s: mlx_stream) -> c_int;
    pub fn mlx_subtract(res: *mut mlx_array, a: mlx_array, b: mlx_array, s: mlx_stream) -> c_int;
    pub fn mlx_multiply(res: *mut mlx_array, a: mlx_array, b: mlx_array, s: mlx_stream) -> c_int;
    pub fn mlx_maximum(res: *mut mlx_array, a: mlx_array, b: mlx_array, s: mlx_stream) -> c_int;
    pub fn mlx_minimum(res: *mut mlx_array, a: mlx_array, b: mlx_array, s: mlx_stream) -> c_int;
    pub fn mlx_greater(res: *mut mlx_array, a: mlx_array, b: mlx_array, s: mlx_stream) -> c_int;
    pub fn mlx_logical_and(res: *mut mlx_array, a: mlx_array, b: mlx_array, s: mlx_stream) -> c_int;
    pub fn mlx_not_equal(res: *mut mlx_array, a: mlx_array, b: mlx_array, s: mlx_stream) -> c_int;
    pub fn mlx_less(res: *mut mlx_array, a: mlx_array, b: mlx_array, s: mlx_stream) -> c_int;
    pub fn mlx_less_equal(res: *mut mlx_array, a: mlx_array, b: mlx_array, s: mlx_stream) -> c_int;
    pub fn mlx_greater_equal(res: *mut mlx_array, a: mlx_array, b: mlx_array, s: mlx_stream) -> c_int;
    pub fn mlx_erf(res: *mut mlx_array, a: mlx_array, s: mlx_stream) -> c_int;
    pub fn mlx_sigmoid(res: *mut mlx_array, a: mlx_array, s: mlx_stream) -> c_int;
    pub fn mlx_floor(res: *mut mlx_array, a: mlx_array, s: mlx_stream) -> c_int;

    // ---- ops: quantization ----
    pub fn mlx_quantize(
        res: *mut mlx_vector_array,
        w: mlx_array,
        group_size: mlx_optional_int,
        bits: mlx_optional_int,
        mode: *const c_char,
        global_scale: mlx_array,
        s: mlx_stream,
    ) -> c_int;
    pub fn mlx_quantized_matmul(
        res: *mut mlx_array,
        x: mlx_array,
        w: mlx_array,
        scales: mlx_array,
        biases: mlx_array,
        transpose: bool,
        group_size: mlx_optional_int,
        bits: mlx_optional_int,
        mode: *const c_char,
        s: mlx_stream,
    ) -> c_int;

    // ---- ops: linear algebra / conv ----
    pub fn mlx_addmm(
        res: *mut mlx_array,
        c: mlx_array,
        a: mlx_array,
        b: mlx_array,
        alpha: f32,
        beta: f32,
        s: mlx_stream,
    ) -> c_int;
    pub fn mlx_matmul(res: *mut mlx_array, a: mlx_array, b: mlx_array, s: mlx_stream) -> c_int;
    pub fn mlx_conv2d(
        res: *mut mlx_array,
        input: mlx_array,
        weight: mlx_array,
        stride_0: c_int,
        stride_1: c_int,
        padding_0: c_int,
        padding_1: c_int,
        dilation_0: c_int,
        dilation_1: c_int,
        groups: c_int,
        s: mlx_stream,
    ) -> c_int;

    // ---- ops: shape ----
    pub fn mlx_reshape(
        res: *mut mlx_array,
        a: mlx_array,
        shape: *const c_int,
        shape_num: usize,
        s: mlx_stream,
    ) -> c_int;
    pub fn mlx_transpose(res: *mut mlx_array, a: mlx_array, s: mlx_stream) -> c_int;
    pub fn mlx_transpose_axes(
        res: *mut mlx_array,
        a: mlx_array,
        axes: *const c_int,
        axes_num: usize,
        s: mlx_stream,
    ) -> c_int;
    pub fn mlx_concatenate_axis(
        res: *mut mlx_array,
        arrays: mlx_vector_array,
        axis: c_int,
        s: mlx_stream,
    ) -> c_int;
    pub fn mlx_roll_axes(
        res: *mut mlx_array,
        a: mlx_array,
        shift: *const c_int,
        shift_num: usize,
        axes: *const c_int,
        axes_num: usize,
        s: mlx_stream,
    ) -> c_int;
    pub fn mlx_slice(
        res: *mut mlx_array,
        a: mlx_array,
        start: *const c_int,
        start_num: usize,
        stop: *const c_int,
        stop_num: usize,
        strides: *const c_int,
        strides_num: usize,
        s: mlx_stream,
    ) -> c_int;
    pub fn mlx_pad(
        res: *mut mlx_array,
        a: mlx_array,
        axes: *const c_int,
        axes_num: usize,
        low: *const c_int,
        low_num: usize,
        high: *const c_int,
        high_num: usize,
        pad_value: mlx_array,
        mode: *const c_char,
        s: mlx_stream,
    ) -> c_int;
    pub fn mlx_take_axis(
        res: *mut mlx_array,
        a: mlx_array,
        indices: mlx_array,
        axis: c_int,
        s: mlx_stream,
    ) -> c_int;
    pub fn mlx_expand_dims(res: *mut mlx_array, a: mlx_array, axis: c_int, s: mlx_stream) -> c_int;
    pub fn mlx_squeeze_axis(res: *mut mlx_array, a: mlx_array, axis: c_int, s: mlx_stream) -> c_int;
    pub fn mlx_astype(res: *mut mlx_array, a: mlx_array, dtype: mlx_dtype, s: mlx_stream) -> c_int;
    pub fn mlx_contiguous(res: *mut mlx_array, a: mlx_array, allow_cm: bool, s: mlx_stream)
        -> c_int;
    pub fn mlx_full(
        res: *mut mlx_array,
        shape: *const c_int,
        shape_num: usize,
        vals: mlx_array,
        dtype: mlx_dtype,
        s: mlx_stream,
    ) -> c_int;

    // ---- ops: reductions ----
    pub fn mlx_mean_axis(
        res: *mut mlx_array,
        a: mlx_array,
        axis: c_int,
        keepdims: bool,
        s: mlx_stream,
    ) -> c_int;

    // ---- fast kernels ----
    pub fn mlx_fast_layer_norm(
        res: *mut mlx_array,
        x: mlx_array,
        weight: mlx_array,
        bias: mlx_array,
        eps: f32,
        s: mlx_stream,
    ) -> c_int;
    pub fn mlx_fast_scaled_dot_product_attention(
        res: *mut mlx_array,
        q: mlx_array,
        k: mlx_array,
        v: mlx_array,
        scale: f32,
        mask_mode: *const c_char,
        mask: mlx_array,
        sinks: mlx_array,
        force_fused: bool,
        s: mlx_stream,
    ) -> c_int;

    // ---- vector<string> / custom Metal kernels ----
    pub fn mlx_vector_string_new_data(data: *const mlx_string, size: usize) -> mlx_vector_string;
    pub fn mlx_vector_string_free(vec: mlx_vector_string) -> c_int;
    pub fn mlx_fast_metal_kernel_new(
        name: *const c_char,
        input_names: mlx_vector_string,
        output_names: mlx_vector_string,
        source: *const c_char,
        header: *const c_char,
        ensure_row_contiguous: bool,
        atomic_outputs: bool,
    ) -> mlx_fast_metal_kernel;
    pub fn mlx_fast_metal_kernel_free(k: mlx_fast_metal_kernel);
    pub fn mlx_fast_metal_kernel_apply(
        outputs: *mut mlx_vector_array,
        k: mlx_fast_metal_kernel,
        inputs: mlx_vector_array,
        config: mlx_fast_metal_kernel_config,
        s: mlx_stream,
    ) -> c_int;
    pub fn mlx_fast_metal_kernel_config_new() -> mlx_fast_metal_kernel_config;
    pub fn mlx_fast_metal_kernel_config_free(c: mlx_fast_metal_kernel_config);
    pub fn mlx_fast_metal_kernel_config_add_output_arg(
        c: mlx_fast_metal_kernel_config,
        shape: *const c_int,
        size: usize,
        dtype: mlx_dtype,
    ) -> c_int;
    pub fn mlx_fast_metal_kernel_config_set_grid(
        c: mlx_fast_metal_kernel_config,
        g1: c_int,
        g2: c_int,
        g3: c_int,
    ) -> c_int;
    pub fn mlx_fast_metal_kernel_config_set_thread_group(
        c: mlx_fast_metal_kernel_config,
        t1: c_int,
        t2: c_int,
        t3: c_int,
    ) -> c_int;
    pub fn mlx_fast_metal_kernel_config_add_template_arg_dtype(
        c: mlx_fast_metal_kernel_config,
        name: *const c_char,
        dtype: mlx_dtype,
    ) -> c_int;
    pub fn mlx_fast_metal_kernel_config_add_template_arg_int(
        c: mlx_fast_metal_kernel_config,
        name: *const c_char,
        value: c_int,
    ) -> c_int;
    pub fn mlx_fast_metal_kernel_config_add_template_arg_bool(
        c: mlx_fast_metal_kernel_config,
        name: *const c_char,
        value: bool,
    ) -> c_int;

    // ---- string ----
    pub fn mlx_string_new_data(s: *const c_char) -> mlx_string;
    pub fn mlx_string_free(s: mlx_string) -> c_int;

    // ---- closures & compile ----
    pub fn mlx_closure_new_func_payload(
        fun: extern "C" fn(*mut mlx_vector_array, mlx_vector_array, *mut c_void) -> c_int,
        payload: *mut c_void,
        dtor: Option<extern "C" fn(*mut c_void)>,
    ) -> mlx_closure;
    pub fn mlx_closure_free(cls: mlx_closure) -> c_int;
    pub fn mlx_closure_apply(
        res: *mut mlx_vector_array,
        cls: mlx_closure,
        input: mlx_vector_array,
    ) -> c_int;
    pub fn mlx_compile(res: *mut mlx_closure, fun: mlx_closure, shapeless: bool) -> c_int;
}

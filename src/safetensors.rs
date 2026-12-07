//! Minimal, zero-copy reader for the `safetensors` format.
//!
//! The 884 MB checkpoint is memory mapped; individual tensors are exposed as
//! borrowed slices so they can be folded (BatchNorm) and converted to fp16
//! without ever materialising a full fp32 copy of the model.

use std::borrow::Cow;
use std::collections::HashMap;

use memmap2::Mmap;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Dtype {
    F32,
    F16,
    BF16,
    I64,
    I32,
    Other,
}

impl Dtype {
    fn parse(s: &str) -> Self {
        match s {
            "F32" => Dtype::F32,
            "F16" => Dtype::F16,
            "BF16" => Dtype::BF16,
            "I64" => Dtype::I64,
            "I32" => Dtype::I32,
            _ => Dtype::Other,
        }
    }
}

#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub dtype: Dtype,
    pub shape: Vec<usize>,
    pub start: usize,
    pub end: usize,
}

pub struct SafeTensors {
    mmap: Mmap,
    tensors: HashMap<String, TensorInfo>,
    data_start: usize,
}

impl SafeTensors {
    pub fn open(path: impl AsRef<std::path::Path>) -> std::io::Result<Self> {
        let file = std::fs::File::open(path)?;
        let mmap = unsafe { Mmap::map(&file)? };
        if mmap.len() < 8 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "file too small to be safetensors",
            ));
        }
        let header_len = u64::from_le_bytes(mmap[0..8].try_into().unwrap()) as usize;
        let data_start = 8usize.checked_add(header_len).ok_or_else(|| {
            std::io::Error::new(std::io::ErrorKind::InvalidData, "safetensors header length overflow")
        })?;
        if data_start > mmap.len() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "safetensors header truncated",
            ));
        }
        let header: serde_json::Value = serde_json::from_slice(&mmap[8..data_start])
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
        let mut tensors = HashMap::new();
        if let Some(obj) = header.as_object() {
            for (name, v) in obj {
                if name == "__metadata__" {
                    continue;
                }
                let dtype = Dtype::parse(v["dtype"].as_str().unwrap_or(""));
                let shape: Vec<usize> = v["shape"]
                    .as_array()
                    .ok_or_else(|| {
                        std::io::Error::new(
                            std::io::ErrorKind::InvalidData,
                            format!("missing shape for tensor {name}"),
                        )
                    })?
                    .iter()
                    .map(|x| x.as_u64().map(|u| u as usize))
                    .collect::<Option<Vec<_>>>()
                    .ok_or_else(|| {
                        std::io::Error::new(
                            std::io::ErrorKind::InvalidData,
                            format!("invalid shape for tensor {name}"),
                        )
                    })?;
                let offs = v["data_offsets"].as_array().ok_or_else(|| {
                    std::io::Error::new(
                        std::io::ErrorKind::InvalidData,
                        format!("missing data_offsets for tensor {name}"),
                    )
                })?;
                if offs.len() != 2 {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::InvalidData,
                        format!("invalid data_offsets length for tensor {name}"),
                    ));
                }
                let start = offs[0].as_u64().ok_or_else(|| {
                    std::io::Error::new(std::io::ErrorKind::InvalidData, "invalid start offset")
                })? as usize;
                let end = offs[1].as_u64().ok_or_else(|| {
                    std::io::Error::new(std::io::ErrorKind::InvalidData, "invalid end offset")
                })? as usize;
                let abs_end = data_start.checked_add(end).ok_or_else(|| {
                    std::io::Error::new(std::io::ErrorKind::InvalidData, "tensor offset overflow")
                })?;
                if start > end || abs_end > mmap.len() {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::InvalidData,
                        format!("tensor {name} offsets [{start}, {end}) out of bounds"),
                    ));
                }
                tensors.insert(
                    name.clone(),
                    TensorInfo {
                        dtype,
                        shape,
                        start,
                        end,
                    },
                );
            }
        }
        Ok(Self {
            mmap,
            tensors,
            data_start,
        })
    }

    pub fn has(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    pub fn shape(&self, name: &str) -> Option<&[usize]> {
        self.tensors.get(name).map(|t| t.shape.as_slice())
    }

    fn bytes(&self, name: &str) -> &[u8] {
        let t = self
            .tensors
            .get(name)
            .unwrap_or_else(|| panic!("missing tensor: {name}"));
        &self.mmap[self.data_start + t.start..self.data_start + t.end]
    }

    /// Borrow a tensor as `f32` (F32 only).
    ///
    /// The `safetensors` spec only guarantees that the *data section* starts
    /// at a multiple of 8 bytes when the writer pads the header; a
    /// third-party file may leave the payload 4- or even 2-byte aligned, and
    /// an `i64` tensor can follow an odd-length `f16` tensor.  Building a
    /// `&[T]` from a misaligned pointer is UB (and traps on some ARM64
    /// configurations), so misaligned tensors are copied instead.
    fn f32(&self, name: &str) -> Vec<f32> {
        let t = self.tensors.get(name).expect("missing tensor");
        assert_eq!(t.dtype, Dtype::F32, "{name} is not F32");
        let b = self.bytes(name);
        assert_eq!(b.len() % 4, 0);
        if is_aligned::<f32>(b) {
            unsafe { std::slice::from_raw_parts(b.as_ptr() as *const f32, b.len() / 4).to_vec() }
        } else {
            b.chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect()
        }
    }

    fn f16(&self, name: &str) -> Vec<half::f16> {
        let t = self.tensors.get(name).expect("missing tensor");
        assert_eq!(t.dtype, Dtype::F16, "{name} is not F16");
        let b = self.bytes(name);
        assert_eq!(b.len() % 2, 0, "{name} byte length not divisible by 2");
        if is_aligned::<half::f16>(b) {
            unsafe {
                std::slice::from_raw_parts(b.as_ptr() as *const half::f16, b.len() / 2).to_vec()
            }
        } else {
            b.chunks_exact(2)
                .map(|c| half::f16::from_bits(u16::from_le_bytes([c[0], c[1]])))
                .collect()
        }
    }

    /// `i64` tensor as an owned `Vec` (always safe, aligned or not).
    pub fn i64(&self, name: &str) -> Vec<i64> {
        let t = self.tensors.get(name).expect("missing tensor");
        assert_eq!(t.dtype, Dtype::I64, "{name} is not I64");
        let b = self.bytes(name);
        assert_eq!(b.len() % 8, 0, "{name} byte length not divisible by 8");
        if is_aligned::<i64>(b) {
            unsafe { std::slice::from_raw_parts(b.as_ptr() as *const i64, b.len() / 8).to_vec() }
        } else {
            b.chunks_exact(8)
                .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
                .collect()
        }
    }

    /// Read a tensor as f32 without copying when already aligned F32 in the mmap.
    pub fn to_f32_cow(&self, name: &str) -> Cow<'_, [f32]> {
        let t = self.tensors.get(name).expect("missing tensor");
        if t.dtype == Dtype::F32 {
            let b = self.bytes(name);
            assert_eq!(b.len() % 4, 0);
            if is_aligned::<f32>(b) {
                return Cow::Borrowed(unsafe {
                    std::slice::from_raw_parts(b.as_ptr() as *const f32, b.len() / 4)
                });
            }
        }
        Cow::Owned(self.to_f32(name))
    }

    /// Read a tensor as f32 regardless of storage type.
    pub fn to_f32(&self, name: &str) -> Vec<f32> {
        let t = self.tensors.get(name).expect("missing tensor");
        match t.dtype {
            Dtype::F32 => self.f32(name),
            Dtype::F16 => self.f16(name).iter().map(|v| v.to_f32()).collect(),
            Dtype::BF16 => {
                let b = self.bytes(name);
                b.chunks_exact(2)
                    .map(|c| half::bf16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32())
                    .collect()
            }
            other => panic!("unsupported dtype for {name}: {other:?}"),
        }
    }
}

#[inline]
fn is_aligned<T>(bytes: &[u8]) -> bool {
    (bytes.as_ptr() as usize).is_multiple_of(std::mem::align_of::<T>())
}

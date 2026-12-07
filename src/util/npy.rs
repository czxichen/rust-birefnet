//! Minimal `.npy` reader/writer (v1.0/v2.0, little-endian) used by the
//! numerical-parity tests and the debug dump hook.  No external dependency.

use std::fs::File;
use std::io::{BufWriter, Read, Write};

/// Read a 2-D or smaller `.npy` file of `<f4` data into `(shape, values)`.
pub fn read_f32(path: &str) -> std::io::Result<(Vec<usize>, Vec<f32>)> {
    let mut f = File::open(path)?;
    let mut magic = [0u8; 8];
    f.read_exact(&mut magic)?;
    if &magic[..6] != b"\x93NUMPY" {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "not a npy file",
        ));
    }
    let major = magic[6];
    let hlen: usize = if major == 1 {
        let mut b = [0u8; 2];
        f.read_exact(&mut b)?;
        u16::from_le_bytes(b) as usize
    } else {
        let mut b = [0u8; 4];
        f.read_exact(&mut b)?;
        u32::from_le_bytes(b) as usize
    };
    let mut header = vec![0u8; hlen];
    f.read_exact(&mut header)?;
    let header = String::from_utf8_lossy(&header);
    if !header.contains("<f4") {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("only little-endian f4 supported, header: {header}"),
        ));
    }
    let shape_start = header.find('(').ok_or_else(|| {
        std::io::Error::new(std::io::ErrorKind::InvalidData, "missing shape '(' in npy header")
    })? + 1;
    let shape_end = header[shape_start..].find(')').ok_or_else(|| {
        std::io::Error::new(std::io::ErrorKind::InvalidData, "missing shape ')' in npy header")
    })? + shape_start;
    let mut shape = Vec::new();
    for part in header[shape_start..shape_end].split(',') {
        let p = part.trim();
        if p.is_empty() {
            continue;
        }
        shape.push(p.parse::<usize>().map_err(|_| {
            std::io::Error::new(std::io::ErrorKind::InvalidData, "bad shape")
        })?);
    }
    let n: usize = shape.iter().product();
    let mut raw = vec![0u8; n * 4];
    f.read_exact(&mut raw)?;
    let data = raw
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    Ok((shape, data))
}

/// Write an `<f4` `.npy` file.
pub fn write_f32(path: &str, shape: &[usize], data: &[f32]) -> std::io::Result<()> {
    assert_eq!(shape.iter().product::<usize>(), data.len());
    let shape_str = if shape.len() == 1 {
        format!("({},)", shape[0])
    } else {
        format!(
            "({})",
            shape.iter().map(|v| v.to_string()).collect::<Vec<_>>().join(", ")
        )
    };
    let mut header = format!(
        "{{'descr': '<f4', 'fortran_order': False, 'shape': {}, }}",
        shape_str
    );
    while (10 + header.len() + 1) % 64 != 0 {
        header.push(' ');
    }
    header.push('\n');
    let mut f = BufWriter::new(File::create(path)?);
    f.write_all(b"\x93NUMPY")?;
    f.write_all(&[1u8, 0u8])?;
    f.write_all(&(header.len() as u16).to_le_bytes())?;
    f.write_all(header.as_bytes())?;
    let mut buf = Vec::with_capacity(data.len() * 4);
    for v in data {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    f.write_all(&buf)?;
    f.flush()
}

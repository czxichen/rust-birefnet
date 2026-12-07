use std::path::PathBuf;

fn main() {
    // Root of the prebuilt MLX C/C++ runtime (libmlx.dylib, mlx.metallib,
    // libmlxc.a, headers).  Override with MLX_ROOT for a system-wide install.
    let root: PathBuf = match std::env::var("MLX_ROOT") {
        Ok(p) => PathBuf::from(p),
        Err(_) => {
            let manifest = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap());
            manifest.join(".native").join("install")
        }
    };
    let libdir = root.join("lib");
    println!("cargo:rustc-link-search=native={}", libdir.display());
    // mlx-c is linked statically, MLX itself dynamically (it carries the
    // Metal backend and the prebuilt mlx.metallib next to it).
    println!("cargo:rustc-link-lib=static=mlxc");
    println!("cargo:rustc-link-lib=dylib=mlx");
    println!("cargo:rustc-link-lib=dylib=c++");
    // Dev rpath: absolute install dir.  Distribution rpath: next to the
    // executable, so a bundle can ship libmlx.dylib + mlx.metallib beside it.
    println!("cargo:rustc-link-arg=-Wl,-rpath,{}", libdir.display());
    println!("cargo:rustc-link-arg=-Wl,-rpath,@loader_path/lib");
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-env-changed=MLX_ROOT");
}

use std::path::PathBuf;

fn main() {
    #[cfg(target_os = "macos")]
    {
        for fw in ["AVFoundation", "CoreMedia", "CoreVideo", "CoreFoundation"] {
            println!("cargo:rustc-link-lib=framework={fw}");
        }

        // `birefnet-mlx`'s own build script adds this rpath only for its own
        // targets.  As a path dependency its `rustc-link-arg` does not reach
        // this binary, so add both the development and bundle rpaths here.
        let manifest = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap());
        let dev_lib = manifest
            .parent()
            .unwrap()
            .join(".native")
            .join("install")
            .join("lib");
        println!("cargo:rustc-link-arg=-Wl,-rpath,{}", dev_lib.display());
        println!("cargo:rustc-link-arg=-Wl,-rpath,@loader_path/lib");
        println!("cargo:rustc-link-arg=-Wl,-rpath,@loader_path/../lib");
    }
}

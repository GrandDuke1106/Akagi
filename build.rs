use std::{env, path::PathBuf};

fn main() {
    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR not set"));

    prost_build::Config::new()
        .type_attribute(".", "#[allow(dead_code)]")
        .file_descriptor_set_path(out_dir.join("liqi_desc.bin"))
        .compile_protos(
            &["src/bridge/majsoul/proto/liqi.proto"],
            &["src/bridge/majsoul/proto/"],
        )
        .expect("failed to compile liqi.proto");

    println!("cargo:rerun-if-changed=src/bridge/majsoul/proto/liqi.proto");
    println!("cargo:rerun-if-changed=build.rs");

    // Surface the build target triple to runtime code so it can pick the
    // right bundled python-build-standalone / uv binary out of the Tauri
    // resource dir. Cargo only exposes this via the `TARGET` env var at
    // build time; we forward it as `TARGET_TRIPLE` for the binary.
    let target = env::var("TARGET").expect("TARGET not set by cargo");
    println!("cargo:rustc-env=TARGET_TRIPLE={target}");

    // Propagate `janri-nn`'s C++ libtorch rpath into Akagi binaries and
    // integration tests when `janri-libtorch` is enabled (Cargo ignores
    // `rustc-link-arg` from dependency build scripts). Including `$ORIGIN` and
    // `$ORIGIN/lib` lets portable Linux packages load bundled `.so` files
    // alongside the binary without requiring `LD_LIBRARY_PATH`. Under
    // `--no-default-features` (pure-CPU only), `DEP_JANRI_TORCH_LIB_DIR` is
    // unset and zero rpath flags are emitted.
    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    if target_os != "windows" {
        if let Ok(lib_dir) = env::var("DEP_JANRI_TORCH_LIB_DIR") {
            if !lib_dir.is_empty() {
                println!("cargo:rustc-link-arg=-Wl,-rpath,$ORIGIN:$ORIGIN/lib:{lib_dir}");
            }
        }
    }

    tauri_build::build();
}

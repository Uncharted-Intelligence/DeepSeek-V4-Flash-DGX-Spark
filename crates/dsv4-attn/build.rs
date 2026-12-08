// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Uncharted Intelligence

use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

fn find_cuda_home() -> PathBuf {
    for key in ["CUDA_HOME", "CUDA_PATH", "CUDA_ROOT"] {
        if let Ok(val) = env::var(key) {
            let p = PathBuf::from(val);
            if p.join("bin/nvcc").exists() {
                return p;
            }
        }
    }
    PathBuf::from("/usr/local/cuda")
}

fn find_host_cxx() -> String {
    if let Ok(cxx) = env::var("CXX") {
        if !cxx.is_empty() && Path::new(&cxx).exists() {
            return cxx;
        }
    }
    if Path::new("/usr/bin/g++").exists() {
        return "/usr/bin/g++".to_owned();
    }
    "g++".to_owned()
}

fn main() {
    let sources = [
        "csrc/swa_rope_kv.cu",
        "csrc/compressor_indexer.cu",
        "csrc/sparse_mla.cu",
    ];
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=csrc/attn_common.cuh");
    for s in &sources {
        println!("cargo:rerun-if-changed={s}");
    }
    println!("cargo:rerun-if-env-changed=DSV4_CUDA_ARCH");
    println!("cargo:rerun-if-env-changed=CUDA_HOME");
    println!("cargo:rerun-if-env-changed=CUDA_PATH");
    println!("cargo:rerun-if-env-changed=CUDA_ROOT");
    println!("cargo:rerun-if-env-changed=CXX");

    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    if target_os != "linux" {
        panic!("dsv4-attn must be compiled on Linux with CUDA (DGX Spark), never on {target_os}");
    }

    let cuda_home = find_cuda_home();
    let nvcc = cuda_home.join("bin/nvcc");
    assert!(
        nvcc.exists(),
        "nvcc not found at {} (set CUDA_HOME or build on a Spark with CUDA installed)",
        nvcc.display()
    );

    let cuda_arch = env::var("DSV4_CUDA_ARCH").unwrap_or_else(|_| "sm_121a".to_owned());
    let compute_arch = cuda_arch
        .strip_prefix("sm_")
        .map(|s| format!("compute_{s}"))
        .unwrap_or_else(|| cuda_arch.clone());
    let gencode = format!("arch={compute_arch},code={cuda_arch}");

    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR missing"));
    let host_cxx = find_host_cxx();

    let objs: Vec<PathBuf> = std::thread::scope(|scope| {
        let handles: Vec<_> = sources
            .iter()
            .map(|&src| {
                let stem = Path::new(src)
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .expect("valid stem")
                    .to_owned();
                let obj = out_dir.join(format!("{stem}.o"));
                let nvcc = &nvcc;
                let gencode = &gencode;
                let host_cxx = &host_cxx;
                scope.spawn(move || {
                    let status = Command::new(nvcc)
                        .args([
                            "-O3",
                            "-std=c++17",
                            "-gencode",
                            gencode,
                            "--expt-relaxed-constexpr",
                            "-ccbin",
                            host_cxx,
                            "-Icsrc",
                            "-Xcompiler",
                            "-fPIC",
                            "-c",
                            src,
                            "-o",
                        ])
                        .arg(&obj)
                        .status()
                        .unwrap_or_else(|e| panic!("failed to spawn nvcc for {src}: {e}"));
                    assert!(status.success(), "nvcc failed compiling {src}");
                    obj
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().expect("nvcc compile thread panicked"))
            .collect()
    });

    let lib = out_dir.join("libdsv4_attn_native.a");
    let mut ar = Command::new("ar");
    ar.arg("rcs").arg(&lib);
    for obj in &objs {
        ar.arg(obj);
    }
    let ar_status = ar.status().expect("failed to execute ar");
    assert!(
        ar_status.success(),
        "ar failed archiving libdsv4_attn_native.a"
    );

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=dsv4_attn_native");

    for sub in [
        "lib64",
        "lib",
        "targets/sbsa-linux/lib",
        "targets/x86_64-linux/lib",
    ] {
        let dir = cuda_home.join(sub);
        if dir.exists() {
            println!("cargo:rustc-link-search=native={}", dir.display());
            let stubs = dir.join("stubs");
            if stubs.exists() {
                println!("cargo:rustc-link-search=native={}", stubs.display());
            }
        }
    }
    for sys_dir in [
        "/usr/lib/aarch64-linux-gnu",
        "/usr/lib/x86_64-linux-gnu",
        "/usr/lib64",
    ] {
        if Path::new(sys_dir).exists() {
            println!("cargo:rustc-link-search=native={sys_dir}");
        }
    }

    println!("cargo:rustc-link-lib=dylib=cudart");
    println!("cargo:rustc-link-lib=dylib=stdc++");
}
